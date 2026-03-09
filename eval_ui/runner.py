"""
Pipeline Runner
Orchestrates pipeline execution with instrumentation, yielding StageEvent objects.

The PipelineRunner initializes the FAISS vector database, loads standards text,
creates the appropriate AI client (Bedrock or LMStudio), and runs the existing
process_single_file pipeline for each uploaded document. It wraps the real client
with an InstrumentedClient to capture LLM interactions, and yields StageEvent
objects as an async generator so the API layer can stream them via SSE.

Requirements: 2.1, 6.1, 6.4, 7.1, 7.3, 7.5
"""

import asyncio
import logging
import os
import sys
import traceback
from typing import AsyncGenerator, Dict, List, Optional

import numpy as np

# Ensure the project root is on sys.path so that imports like
# ``from src.core.processors import ...`` resolve correctly when the
# module is loaded from the eval_ui package.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.config_loader import AppConfig
from src.core.file_utils import get_file_metadata, load_document_text
from src.core.processors import process_single_file
from src.core.vector_matching import setup_vector_database

from eval_ui.instrumentation import InstrumentedClient
from eval_ui.models import StageEvent

logger = logging.getLogger(__name__)


def _sanitize_for_json(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class PipelineRunner:
    """Orchestrates pipeline execution with instrumentation.

    The runner is initialised once (typically at application startup) and can
    then be used to process multiple solicitations.  Each call to ``run()``
    returns an async generator that yields ``StageEvent`` objects – one per
    stage transition per document – so the caller can stream them to the
    frontend in real time.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.db, self.section_508_chunks, self.standards_text = self._init_pipeline()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_pipeline(self):
        """Initialise FAISS vector database and load standards text.

        Returns:
            Tuple of (faiss_db, section_508_chunks, standards_text).
        """
        standards_path = self.config.STANDARDS_PATH
        logger.info("Loading standards text from %s", standards_path)
        with open(standards_path, "r", encoding="utf-8") as fh:
            standards_text = fh.read()

        logger.info("Setting up FAISS vector database …")
        db, section_508_chunks = setup_vector_database(standards_path)
        logger.info(
            "FAISS vector database ready (%d chunks)", len(section_508_chunks)
        )
        return db, section_508_chunks, standards_text

    def _create_client(self, settings: Optional[Dict] = None):
        """Create the appropriate AI client based on runtime settings or env vars.

        Priority: runtime settings > USE_OPENAI > USE_LMSTUDIO > BedrockClient (default)

        Returns:
            A ``BedrockClient``, ``LMStudioClient``, or ``OpenAIClient`` instance.
        """
        settings = settings or {}
        provider = settings.get("provider", "")

        # Determine provider from settings or env vars
        if not provider or provider == "auto":
            use_openai = os.getenv("USE_OPENAI", "false").lower() == "true"
            use_lmstudio = os.getenv("USE_LMSTUDIO", "false").lower() == "true"
            if use_openai:
                provider = "openai"
            elif use_lmstudio:
                provider = "lmstudio"
            else:
                provider = "bedrock"

        if provider == "openai":
            from src.core.openai_client import OpenAIClient

            api_key = settings.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")
            model = settings.get("openai_model") or os.getenv("OPENAI_MODEL", "gpt-4o")
            temperature = settings.get("temperature", 0.3)
            max_tokens = settings.get("max_tokens", 4096)
            top_p = settings.get("top_p", 1.0)

            logger.info("Creating OpenAIClient (model=%s, temp=%.2f, max_tokens=%d)",
                        model, temperature, max_tokens)
            return OpenAIClient(
                api_key=api_key,
                model=model,
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                top_p=float(top_p),
            )
        elif provider == "lmstudio":
            from src.core.lmstudio_client import LMStudioClient

            logger.info("Creating LMStudioClient for local inference")
            return LMStudioClient()
        else:
            from src.core.bedrock_client import BedrockClient

            logger.info("Creating BedrockClient for AWS Bedrock inference")
            return BedrockClient(
                region_name=self.config.AWS_REGION,
                timeout=self.config.BEDROCK_TIMEOUT,
                max_retries=self.config.BEDROCK_MAX_RETRIES,
            )

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    async def run(
        self, solicitation_id: str, file_paths: List[str],
        settings: Optional[Dict] = None,
    ) -> AsyncGenerator[StageEvent, None]:
        """Run the pipeline on *file_paths*, yielding ``StageEvent`` objects.

        For each file the method:
        1. Emits a ``document_loading / in_progress`` event.
        2. Extracts text and metadata via ``load_document_text`` /
           ``get_file_metadata``.
        3. Emits a ``document_loading / complete`` event with the result.
        4. Emits a ``pipeline_processing / in_progress`` event.
        5. Calls ``process_single_file`` with an ``InstrumentedClient``.
        6. Emits one ``StageEvent`` per captured LLM interaction.
        7. Emits a ``pipeline_processing / complete`` event with the full
           result dict.

        If any document raises an exception the error is logged, an error
        ``StageEvent`` is emitted, and processing continues with the next
        document (Requirement 6.4).
        """
        real_client = self._create_client(settings=settings)
        instrumented = InstrumentedClient(real_client)
        model_ids = self.config.get_model_ids_config()

        for file_path in file_paths:
            file_name = os.path.basename(file_path)
            try:
                # --- Stage 1: Document Loading ---
                yield StageEvent(
                    stage="document_loading",
                    status="in_progress",
                    file=file_name,
                )

                text = load_document_text(file_path)
                metadata = get_file_metadata(file_path)

                yield StageEvent(
                    stage="document_loading",
                    status="complete",
                    file=file_name,
                    result={
                        "text_length": len(text),
                        "metadata": metadata,
                        "full_text": text,
                    },
                )

                # --- Stages 2-6: Pipeline processing ---
                yield StageEvent(
                    stage="pipeline_processing",
                    status="in_progress",
                    file=file_name,
                )

                # Clear any interactions from a previous document.
                instrumented.clear_interactions()

                # process_single_file is synchronous and potentially long-
                # running, so we run it in a thread to avoid blocking the
                # event loop.
                result = await asyncio.to_thread(
                    process_single_file,
                    file_path,
                    instrumented,
                    self.db,
                    self.section_508_chunks,
                    self.standards_text,
                    model_ids,
                )

                # Emit one event per captured LLM interaction so the UI can
                # display prompt/response pairs for each stage.
                for interaction in instrumented.get_interactions():
                    yield StageEvent(
                        stage=interaction.stage,
                        status="complete",
                        file=file_name,
                        result=interaction.parsed_result,
                        llm_interaction=interaction,
                    )

                # Emit the final aggregated result.
                yield StageEvent(
                    stage="pipeline_processing",
                    status="complete",
                    file=file_name,
                    result=_sanitize_for_json(result),
                )

            except Exception:
                # Per-document error handling (Requirement 6.4): log, emit
                # an error event, and continue with the next document.
                tb = traceback.format_exc()
                logger.error(
                    "Error processing %s: %s", file_path, tb
                )
                yield StageEvent(
                    stage="pipeline_processing",
                    status="error",
                    file=file_name,
                    error=str(tb),
                )
