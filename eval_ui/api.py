"""
Pipeline Evaluation Framework - FastAPI Backend (Eval_API)

Provides the web API for uploading solicitation documents, running them through
the Section 508 Compliance Analysis pipeline, and streaming real-time results
to the Eval_UI frontend.
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

# Ensure the project root is on sys.path so that imports like
# ``from src.core.file_utils import ...`` resolve correctly.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.core.file_utils import load_document_text

from eval_ui.models import (
    FileInfo,
    FileResult,
    RunResponse,
    RunResults,
    StageEvent,
    StageResult,
    UploadResponse,
)

logger = logging.getLogger(__name__)

# Directory containing static frontend assets
STATIC_DIR = Path(__file__).parent / "static"

# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------

# PipelineRunner instance – initialised at startup (Task 8.1).
pipeline_runner = None

# Uploaded solicitations keyed by solicitation_id.
# Each value: {"solicitation_id": str, "files": [FileInfo, ...], "file_paths": [str, ...]}
solicitations: Dict[str, Dict[str, Any]] = {}

# Run state keyed by run_id.
# Each value: {"run_id": str, "solicitation_id": str, "status": str,
#              "events": [StageEvent, ...], "results": RunResults | None}
runs: Dict[str, Dict[str, Any]] = {}

# Runtime AI settings (overrides env vars when set via UI)
def _detect_provider() -> str:
    if os.getenv("USE_OPENAI", "false").lower() == "true":
        return "openai"
    if os.getenv("USE_LMSTUDIO", "false").lower() == "true":
        return "lmstudio"
    return "bedrock"

ai_settings: Dict[str, Any] = {
    "provider": _detect_provider(),
    "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
    "openai_model": os.getenv("OPENAI_MODEL", "gpt-4o"),
    "temperature": 0.3,
    "max_tokens": 4096,
    "top_p": 1.0,
}

# Allowed upload extensions
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Pipeline Evaluation Framework",
    description="Web UI for evaluating the Section 508 Compliance Analysis pipeline",
    version="0.1.0",
)

# CORS middleware – allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Startup event – initialise PipelineRunner (Task 8.1)
# ---------------------------------------------------------------------------


@app.on_event("startup")
async def startup_event():
    """Initialise the PipelineRunner on application startup.

    Loads ``AppConfig`` from the existing ``config_loader.py``, creates a
    ``PipelineRunner`` (which initialises the FAISS vector database), and
    assigns it to the module-level ``pipeline_runner`` variable.

    If initialisation fails the error is logged but the server continues
    running – the health check will report that the pipeline is not ready,
    and run endpoints will return 503.

    Requirements: 7.4, 7.5
    """
    global pipeline_runner

    try:
        from src.config_loader import AppConfig
        from eval_ui.runner import PipelineRunner

        logger.info("Loading AppConfig …")
        config = AppConfig()

        logger.info("Initialising PipelineRunner (FAISS vector DB, standards text) …")
        pipeline_runner = PipelineRunner(config)
        logger.info("PipelineRunner initialised successfully.")
    except Exception:
        logger.exception(
            "Failed to initialise PipelineRunner. The server will start but "
            "pipeline execution will be unavailable until the issue is resolved."
        )
        pipeline_runner = None


# ---------------------------------------------------------------------------
# Settings endpoints
# ---------------------------------------------------------------------------


@app.get("/api/settings")
async def get_settings():
    """Return current AI settings (API key is masked)."""
    masked = dict(ai_settings)
    key = masked.get("openai_api_key", "")
    if key and len(key) > 8:
        masked["openai_api_key"] = key[:4] + "…" + key[-4:]
    elif key:
        masked["openai_api_key"] = "****"
    else:
        masked["openai_api_key"] = ""
    masked["has_api_key"] = bool(ai_settings.get("openai_api_key"))
    return masked


@app.post("/api/settings")
async def update_settings(body: Dict[str, Any]):
    """Update AI settings at runtime.

    Accepts any subset of settings keys. The pipeline runner will pick up
    these values on the next run.
    """
    allowed_keys = {
        "provider", "openai_api_key", "openai_model",
        "temperature", "max_tokens", "top_p",
    }
    for key, value in body.items():
        if key in allowed_keys:
            ai_settings[key] = value

    # Validate temperature / top_p ranges
    if "temperature" in body:
        ai_settings["temperature"] = max(0.0, min(2.0, float(ai_settings["temperature"])))
    if "top_p" in body:
        ai_settings["top_p"] = max(0.0, min(1.0, float(ai_settings["top_p"])))
    if "max_tokens" in body:
        ai_settings["max_tokens"] = max(256, min(16384, int(ai_settings["max_tokens"])))

    return {"status": "ok", "settings": await get_settings()}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health_check():
    """Health check endpoint.

    Returns the server status and whether the pipeline runner is ready to
    accept evaluation runs.  If the pipeline runner failed to initialise
    the endpoint still returns 200 (the server itself is healthy) but
    ``pipeline_ready`` will be ``false``.

    Requirements: 7.4, 7.5
    """
    return {
        "status": "ok",
        "pipeline_ready": pipeline_runner is not None,
    }


# ---------------------------------------------------------------------------
# Task 5.1 – File upload endpoint
# ---------------------------------------------------------------------------


@app.post("/api/upload", response_model=UploadResponse)
async def upload_files(files: List[UploadFile]):
    """Accept multipart file uploads for a new solicitation.

    Validates file extensions (.pdf, .txt only), saves files to a temp
    directory, extracts full document text using ``load_document_text``
    (no truncation), and returns an ``UploadResponse`` with file metadata.

    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Validate extensions up-front
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{ext}' for file '{f.filename}'. "
                    f"Accepted types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                ),
            )

    solicitation_id = str(uuid.uuid4())
    tmp_dir = tempfile.mkdtemp(prefix=f"eval_ui_{solicitation_id}_")

    file_infos: List[FileInfo] = []
    file_paths: List[str] = []

    for f in files:
        filename = f.filename or "unnamed"
        dest = os.path.join(tmp_dir, filename)

        # Save uploaded file to disk
        content = await f.read()
        with open(dest, "wb") as fh:
            fh.write(content)

        size_bytes = len(content)

        # Extract full document text (Requirement 1.3 – no truncation)
        try:
            text = load_document_text(dest)
        except Exception as exc:
            # Requirement 1.4 – descriptive error for unparseable files
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse file '{filename}': {exc}",
            )

        if not text:
            logger.warning("File '%s' produced empty text extraction", filename)

        file_info = FileInfo(name=filename, size_bytes=size_bytes, path=dest)
        file_infos.append(file_info)
        file_paths.append(dest)

    # Store solicitation in memory
    solicitations[solicitation_id] = {
        "solicitation_id": solicitation_id,
        "files": file_infos,
        "file_paths": file_paths,
    }

    return UploadResponse(solicitation_id=solicitation_id, files=file_infos)


# ---------------------------------------------------------------------------
# Task 5.4 – Run management endpoints
# ---------------------------------------------------------------------------


@app.post("/api/run/{solicitation_id}", response_model=RunResponse)
async def start_run(solicitation_id: str):
    """Start a pipeline evaluation run for the given solicitation.

    Creates a background task that processes each uploaded file through the
    pipeline, storing events and results in the in-memory ``runs`` dict.

    Requirements: 2.1, 6.1
    """
    if solicitation_id not in solicitations:
        raise HTTPException(status_code=404, detail="Solicitation not found")

    if pipeline_runner is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline runner not initialised. Server may still be starting up.",
        )

    solicitation = solicitations[solicitation_id]
    run_id = str(uuid.uuid4())
    file_paths = solicitation["file_paths"]

    # Initialise run state
    runs[run_id] = {
        "run_id": run_id,
        "solicitation_id": solicitation_id,
        "status": "running",
        "events": [],
        "results": None,
    }

    # Snapshot current AI settings for this run
    run_settings = dict(ai_settings)

    # Launch background task
    asyncio.create_task(_execute_run(run_id, solicitation_id, file_paths, run_settings))

    return RunResponse(
        run_id=run_id,
        solicitation_id=solicitation_id,
        status="started",
        file_count=len(file_paths),
    )


async def _execute_run(
    run_id: str, solicitation_id: str, file_paths: List[str],
    settings: Optional[Dict[str, Any]] = None,
) -> None:
    """Background coroutine that drives the PipelineRunner and collects events."""
    run_state = runs[run_id]
    file_results: Dict[str, Dict[str, Any]] = {}  # keyed by file name

    try:
        async for event in pipeline_runner.run(solicitation_id, file_paths, settings=settings):
            run_state["events"].append(event)

            # Accumulate per-file results for the final RunResults
            fname = event.file
            if fname not in file_results:
                file_results[fname] = {
                    "stages": [],
                    "final_result": {},
                    "llm_interactions": [],
                }

            if event.status == "complete" and event.result is not None:
                file_results[fname]["stages"].append(
                    StageResult(
                        stage=event.stage,
                        status=event.status,
                        result=event.result,
                        duration_ms=0.0,  # timing captured in LLM interactions
                    )
                )

            if event.llm_interaction is not None:
                file_results[fname]["llm_interactions"].append(
                    event.llm_interaction
                )

            # Capture the final pipeline_processing result
            if (
                event.stage == "pipeline_processing"
                and event.status == "complete"
                and event.result is not None
            ):
                file_results[fname]["final_result"] = event.result

            # Capture errors as well
            if event.status == "error":
                file_results[fname]["final_result"] = {
                    "error": event.error or "Unknown error"
                }

        # Build RunResults
        file_result_list = [
            FileResult(
                file_name=fname,
                stages=data["stages"],
                final_result=data["final_result"],
                llm_interactions=data["llm_interactions"],
            )
            for fname, data in file_results.items()
        ]

        run_state["results"] = RunResults(
            run_id=run_id,
            solicitation_id=solicitation_id,
            status="complete",
            files=file_result_list,
        )
        run_state["status"] = "complete"

    except Exception:
        logger.exception("Run %s failed", run_id)
        run_state["status"] = "error"
        run_state["results"] = RunResults(
            run_id=run_id,
            solicitation_id=solicitation_id,
            status="error",
            files=[
                FileResult(
                    file_name=fname,
                    stages=data["stages"],
                    final_result=data.get("final_result", {}),
                    llm_interactions=data.get("llm_interactions", []),
                )
                for fname, data in file_results.items()
            ],
        )


@app.get("/api/run/{run_id}/stream")
async def stream_run(run_id: str):
    """SSE endpoint that streams StageEvent objects as they are yielded.

    The client connects via ``EventSource`` and receives JSON-encoded
    ``StageEvent`` payloads.  When the run completes, a final ``done``
    event is sent and the stream closes.

    Requirements: 2.5, 6.2
    """
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")

    async def event_generator():
        """Yield SSE events, replaying any already-collected events first."""
        run_state = runs[run_id]
        sent_index = 0

        while True:
            events = run_state["events"]

            # Send any new events that have accumulated
            while sent_index < len(events):
                event = events[sent_index]
                yield {
                    "event": "stage_event",
                    "data": event.model_dump_json(),
                }
                sent_index += 1

            # Check if the run has finished
            if run_state["status"] in ("complete", "error"):
                yield {
                    "event": "done",
                    "data": json.dumps({"status": run_state["status"]}),
                }
                return

            # Brief sleep to avoid busy-waiting
            await asyncio.sleep(0.1)

    return EventSourceResponse(event_generator())


@app.get("/api/run/{run_id}/results")
async def get_results(run_id: str):
    """Return complete RunResults as JSON.

    Requirements: 6.3
    """
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")

    run_state = runs[run_id]

    if run_state["results"] is None:
        raise HTTPException(
            status_code=409,
            detail="Run is still in progress. Results not yet available.",
        )

    return run_state["results"]


@app.get("/api/run/{run_id}/download")
async def download_results(run_id: str):
    """Return RunResults as a downloadable JSON file.

    Requirements: 6.5
    """
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")

    run_state = runs[run_id]

    if run_state["results"] is None:
        raise HTTPException(
            status_code=409,
            detail="Run is still in progress. Results not yet available.",
        )

    results: RunResults = run_state["results"]
    content = results.model_dump_json(indent=2)

    return JSONResponse(
        content=json.loads(content),
        headers={
            "Content-Disposition": f'attachment; filename="run_{run_id}_results.json"',
        },
    )


# ---------------------------------------------------------------------------
# Example data endpoints
# ---------------------------------------------------------------------------

EXAMPLES_DIR = Path(__file__).parent.parent / "data" / "examples"


@app.get("/api/examples")
async def list_examples():
    """Return the list of available pre-computed examples."""
    index_path = EXAMPLES_DIR / "examples_index.json"
    if not index_path.exists():
        return []
    with open(index_path, "r") as f:
        return json.load(f)


@app.get("/api/examples/{key}")
async def get_example(key: str):
    """Return the full pre-computed pipeline results for a given example."""
    # Sanitise key to prevent path traversal
    safe_key = "".join(c for c in key if c.isalnum() or c == "_")
    example_path = EXAMPLES_DIR / f"example_{safe_key}.json"
    if not example_path.exists():
        raise HTTPException(status_code=404, detail=f"Example '{key}' not found")
    with open(example_path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Mount static files last so API routes take precedence
# ---------------------------------------------------------------------------

app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
