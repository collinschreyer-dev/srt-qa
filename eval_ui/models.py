"""
Pipeline Evaluation Framework - Data Models

Pydantic models for API request/response payloads and SSE event streaming.
All models are JSON-serializable for use with Server-Sent Events.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class FileInfo(BaseModel):
    """Information about an uploaded file."""

    name: str
    size_bytes: int
    path: str  # server-side temp path


class UploadResponse(BaseModel):
    """Response returned after uploading solicitation files."""

    solicitation_id: str
    files: List[FileInfo]


class RunResponse(BaseModel):
    """Response returned when a pipeline run is started."""

    run_id: str
    solicitation_id: str
    status: str  # "started"
    file_count: int


class LLMInteraction(BaseModel):
    """Captures a single request-response pair with an AI model."""

    model_config = {"protected_namespaces": ()}

    stage: str  # e.g., "applicability_analysis"
    method: str  # e.g., "assess_508_applicability"
    model_id: str  # model ARN or identifier
    prompt_text: str  # full prompt sent to AI
    raw_response: str  # full raw response from AI
    parsed_result: Dict[str, Any]  # parsed JSON result
    input_text_length: int  # length of document text passed
    latency_ms: float  # response time in milliseconds


class StageEvent(BaseModel):
    """SSE payload representing a pipeline stage update."""

    stage: str  # stage identifier
    status: str  # "in_progress" | "complete" | "error"
    file: str  # file being processed
    result: Optional[Dict[str, Any]] = None  # stage output JSON
    llm_interaction: Optional[LLMInteraction] = None
    error: Optional[str] = None


class StageResult(BaseModel):
    """Result of a single pipeline stage for a single document."""

    stage: str
    status: str
    result: Dict[str, Any]
    duration_ms: float


class FileResult(BaseModel):
    """Complete results for a single file across all pipeline stages."""

    file_name: str
    stages: List[StageResult]
    final_result: Dict[str, Any]  # full analysis result from process_single_file
    llm_interactions: List[LLMInteraction]


class RunResults(BaseModel):
    """Complete results for an entire evaluation run."""

    run_id: str
    solicitation_id: str
    status: str  # "complete" | "partial" | "error"
    files: List[FileResult]
