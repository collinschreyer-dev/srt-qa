"""
Pipeline Instrumentation
Captures LLM interactions and stage results without modifying core pipeline logic.

The InstrumentedClient wraps a real AI client (BedrockClient or LMStudioClient)
and intercepts every LLM call to capture prompts, responses, timing, and stage info.
"""

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from eval_ui.models import LLMInteraction

logger = logging.getLogger(__name__)

# Mapping of public method names to their pipeline stage names.
# Covers both BedrockClient and LMStudioClient method names.
METHOD_STAGE_MAP: Dict[str, str] = {
    # Applicability analysis (BedrockClient uses assess_*, LMStudioClient uses analyze_*)
    "assess_508_applicability": "applicability_analysis",
    "analyze_508_applicability": "applicability_analysis",
    # ICT type analysis
    "analyze_ict_types": "ict_analysis",
    # Compliance analysis (BedrockClient uses analyze_508_compliance, LMStudioClient uses analyze_compliance)
    "analyze_508_compliance": "compliance_analysis",
    "analyze_compliance": "compliance_analysis",
    # Match explanation
    "explain_matched_section": "match_explanation",
    # Match validation
    "validate_match_meaningfulness": "match_validation",
    "validate_match_explanation": "match_validation",
    # Recommendations
    "generate_recommendations": "recommendations",
    # Solicitation summary
    "generate_solicitation_summary_analysis": "solicitation_summary",
}

# Parameters that represent the input document text for each method.
# Used to compute input_text_length. The value is the parameter name (positional index 0).
# For most methods, the first positional arg is the text input.
METHOD_TEXT_PARAM_INDEX: Dict[str, int] = {
    "assess_508_applicability": 0,
    "analyze_508_applicability": 0,
    "analyze_ict_types": 0,
    "analyze_508_compliance": 0,
    "analyze_compliance": 0,
    "explain_matched_section": 0,
    "validate_match_meaningfulness": 0,
    "validate_match_explanation": 0,
    "generate_recommendations": 0,
    "generate_solicitation_summary_analysis": 0,
}


class InstrumentedClient:
    """
    Wraps an AI client (BedrockClient or LMStudioClient) to capture all LLM
    interactions without altering the pipeline's behavior.

    The wrapper intercepts:
    1. _invoke_model: captures the exact prompt text, raw response, model_id, and latency
    2. Public analysis methods: tags each interaction with its pipeline stage name

    Usage:
        real_client = LMStudioClient()
        instrumented = InstrumentedClient(real_client)
        # Use instrumented exactly like real_client
        result = instrumented.assess_508_applicability(text, model_id)
        # Retrieve captured interactions
        interactions = instrumented.get_interactions()
    """

    def __init__(self, real_client: Any, on_interaction: Optional[Callable[[LLMInteraction], None]] = None):
        """
        Initialize the InstrumentedClient.

        Args:
            real_client: The actual AI client (BedrockClient or LMStudioClient).
            on_interaction: Optional callback invoked for each captured LLMInteraction.
        """
        # Use object.__setattr__ to avoid triggering our __getattr__
        object.__setattr__(self, "_real_client", real_client)
        object.__setattr__(self, "_on_interaction", on_interaction)
        object.__setattr__(self, "_interactions", [])
        # State for capturing low-level _invoke_model data
        object.__setattr__(self, "_last_prompt", None)
        object.__setattr__(self, "_last_raw_response", None)
        object.__setattr__(self, "_last_model_id", None)
        object.__setattr__(self, "_last_latency_ms", 0.0)
        object.__setattr__(self, "_current_stage", None)
        object.__setattr__(self, "_current_method", None)

    def _invoke_model(
        self,
        model_id_or_arn: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        is_json_output: bool = True,
    ) -> Dict[str, Any]:
        """
        Intercept the low-level model invocation to capture the exact prompt,
        raw response, model_id, and latency.

        This method is provided for direct _invoke_model calls. When called
        through a wrapped public method, the interception happens via the
        wrapper's inline interceptor instead.
        """
        # Get the real client's current _invoke_model (which may be the original
        # or our interceptor if called from within a wrapped method)
        real_invoke = getattr(self._real_client, '_invoke_model')
        start = time.time()
        result = real_invoke(
            model_id_or_arn=model_id_or_arn,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            is_json_output=is_json_output,
        )
        elapsed_ms = (time.time() - start) * 1000

        # Store captured data for the wrapping public method to use
        self._last_prompt = prompt
        self._last_model_id = model_id_or_arn

        # Capture raw response as string
        if isinstance(result, str):
            self._last_raw_response = result
        elif isinstance(result, dict):
            self._last_raw_response = json.dumps(result)
        elif isinstance(result, list):
            self._last_raw_response = json.dumps(result)
        else:
            self._last_raw_response = str(result)

        self._last_latency_ms = elapsed_ms

        return result

    def _wrap_public_method(self, method_name: str) -> Callable:
        """
        Create a wrapper for a public client method that:
        1. Records the stage name
        2. Calls the real client's method (which internally calls _invoke_model)
        3. After the call, creates an LLMInteraction with captured data
        4. Appends to the interactions list
        5. Returns the original result unchanged
        """
        stage = METHOD_STAGE_MAP[method_name]
        real_method = getattr(self._real_client, method_name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Reset capture state
            self._last_prompt = None
            self._last_raw_response = None
            self._last_model_id = None
            self._last_latency_ms = 0.0
            self._current_stage = stage
            self._current_method = method_name

            # Compute input text length from the first positional argument
            text_param_idx = METHOD_TEXT_PARAM_INDEX.get(method_name, 0)
            input_text_length = 0
            if len(args) > text_param_idx:
                first_arg = args[text_param_idx]
                if isinstance(first_arg, str):
                    input_text_length = len(first_arg)
                elif isinstance(first_arg, (dict, list)):
                    input_text_length = len(json.dumps(first_arg))

            # Save the original _invoke_model and create a non-recursive interceptor.
            # We need to capture the original BEFORE replacing, and the interceptor
            # must call the original directly (not self._real_client._invoke_model,
            # which would be the replaced version).
            original_invoke = self._real_client._invoke_model

            def intercepting_invoke(
                model_id_or_arn: str,
                prompt: str,
                max_tokens: int,
                temperature: float,
                top_p: Optional[float] = None,
                top_k: Optional[int] = None,
                stop_sequences: Optional[List[str]] = None,
                is_json_output: bool = True,
            ) -> Dict[str, Any]:
                """Intercept _invoke_model, calling the saved original directly."""
                start_invoke = time.time()
                result = original_invoke(
                    model_id_or_arn=model_id_or_arn,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    stop_sequences=stop_sequences,
                    is_json_output=is_json_output,
                )
                elapsed_ms = (time.time() - start_invoke) * 1000

                # Store captured data
                self._last_prompt = prompt
                self._last_model_id = model_id_or_arn
                if isinstance(result, str):
                    self._last_raw_response = result
                elif isinstance(result, (dict, list)):
                    self._last_raw_response = json.dumps(result)
                else:
                    self._last_raw_response = str(result)
                self._last_latency_ms = elapsed_ms

                return result

            # Temporarily replace _invoke_model on the real client so that
            # when the real method calls self._invoke_model, it goes through
            # our interceptor.
            self._real_client._invoke_model = intercepting_invoke
            try:
                start = time.time()
                result = real_method(*args, **kwargs)
                total_elapsed_ms = (time.time() - start) * 1000
            finally:
                # Restore the original _invoke_model
                self._real_client._invoke_model = original_invoke

            # Determine the parsed result
            if isinstance(result, dict):
                parsed_result = result
            elif isinstance(result, list):
                parsed_result = {"items": result}
            elif isinstance(result, str):
                parsed_result = {"text_response": result}
            else:
                parsed_result = {"value": str(result)}

            # Use the latency from _invoke_model if available, otherwise use total elapsed
            latency = self._last_latency_ms if self._last_latency_ms > 0 else total_elapsed_ms

            # Build the LLMInteraction
            interaction = LLMInteraction(
                stage=stage,
                method=method_name,
                model_id=self._last_model_id or "",
                prompt_text=self._last_prompt or "",
                raw_response=self._last_raw_response or "",
                parsed_result=parsed_result,
                input_text_length=input_text_length,
                latency_ms=latency,
            )

            self._interactions.append(interaction)

            # Invoke callback if provided
            if self._on_interaction is not None:
                try:
                    self._on_interaction(interaction)
                except Exception as e:
                    logger.warning("on_interaction callback failed: %s", e)

            return result

        # Preserve the original method's name and docstring
        wrapper.__name__ = method_name
        wrapper.__doc__ = real_method.__doc__

        return wrapper

    def get_interactions(self) -> List[LLMInteraction]:
        """Return all captured LLM interactions."""
        return list(self._interactions)

    def clear_interactions(self) -> None:
        """Reset the interactions list (e.g., between documents)."""
        self._interactions.clear()
        self._last_prompt = None
        self._last_raw_response = None
        self._last_model_id = None
        self._last_latency_ms = 0.0
        self._current_stage = None
        self._current_method = None

    def __getattr__(self, name: str) -> Any:
        """
        Delegate attribute access to the real client.

        For public methods that are in METHOD_STAGE_MAP, return an instrumented
        wrapper. For everything else, delegate directly to the real client.
        """
        if name in METHOD_STAGE_MAP:
            # Check that the real client actually has this method
            if hasattr(self._real_client, name):
                return self._wrap_public_method(name)

        # Delegate to the real client for all other attributes
        return getattr(self._real_client, name)
