#!/usr/bin/env python3
"""
OpenAI API client adapter for Section 508 compliance analysis.

Extends LMStudioClient to work with the real OpenAI API. Accepts
configuration either via constructor args (from the UI settings panel)
or falls back to environment variables.

Usage:
    1. Set environment variable: USE_OPENAI=true
    2. Set environment variable: OPENAI_API_KEY=sk-...
    3. Optionally set: OPENAI_MODEL=gpt-4o (default)
"""

import json
import logging
import os
import re
import time
from typing import Optional

from src.core.lmstudio_client import LMStudioClient

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "OpenAI package required. Install with: pip install openai"
    )

logger = logging.getLogger(__name__)


class OpenAIClient(LMStudioClient):
    """
    OpenAI API client that inherits all analysis methods from LMStudioClient.

    The only differences from the parent are:
    - Points to the real OpenAI API
    - Uses a real API key
    - Uses real model names
    - Supports runtime temperature / max_tokens / top_p overrides
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        timeout: int = 120,
        max_retries: int = 3,
    ):
        self.base_url = "https://api.openai.com/v1"
        self.max_retries = max_retries
        self.timeout = timeout

        # Runtime overrides (used in _invoke_model)
        self.default_temperature = temperature
        self.default_max_tokens = max_tokens
        self.default_top_p = top_p

        resolved_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Paste it in the Settings panel or set the environment variable."
            )

        self.model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o")

        self.client = OpenAI(
            api_key=resolved_key,
            base_url=self.base_url,
        )

        logger.info(
            "Initialized OpenAI client (model=%s, temp=%.2f, max_tokens=%d, top_p=%.2f)",
            self.model_name, self.default_temperature, self.default_max_tokens, self.default_top_p,
        )

    def _invoke_model(
        self, model_id_or_arn, prompt, max_tokens, temperature,
        top_p=None, top_k=None, stop_sequences=None,
        is_json_output=True,
    ):
        """
        Override to use the configured OpenAI model and default parameters.

        The pipeline passes Bedrock ARNs or 'local-model' as model_id — we
        ignore that and use self.model_name. Temperature and max_tokens from
        the UI settings are used as defaults but can be overridden per-call.
        """
        # Use UI defaults when the pipeline passes generic values
        effective_temp = temperature if temperature != 0.3 else self.default_temperature
        effective_max = max_tokens if max_tokens != 4096 else self.default_max_tokens
        effective_top_p = top_p if top_p is not None else self.default_top_p

        retries = 0
        base_wait_time = 1.0

        while retries <= self.max_retries:
            try:
                kwargs = {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": effective_max,
                    "temperature": effective_temp,
                    "timeout": self.timeout,
                }

                if effective_top_p is not None:
                    kwargs["top_p"] = effective_top_p
                if stop_sequences:
                    kwargs["stop"] = stop_sequences

                response = self.client.chat.completions.create(**kwargs)
                raw_text = response.choices[0].message.content

                if not raw_text:
                    logger.warning("Empty response from OpenAI")
                    return {"error": "Empty response from OpenAI"}

                logger.debug("OpenAI response: %s...", raw_text[:500])

                if is_json_output:
                    # Try direct parse
                    try:
                        return json.loads(raw_text)
                    except json.JSONDecodeError:
                        pass

                    # Try fenced code block
                    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
                    if m:
                        try:
                            return json.loads(m.group(1))
                        except json.JSONDecodeError:
                            pass

                    # Try bare JSON object
                    m = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', raw_text, re.DOTALL)
                    if m:
                        try:
                            return json.loads(m.group(0))
                        except json.JSONDecodeError:
                            pass

                    logger.warning("Could not parse JSON from OpenAI: %s", raw_text[:200])
                    return {"error": "Failed to parse JSON response", "raw_response": raw_text}
                else:
                    return {"response": raw_text}

            except Exception as e:
                retries += 1
                if retries > self.max_retries:
                    logger.error("Failed after %d retries: %s", self.max_retries, e)
                    return {"error": f"OpenAI API error: {str(e)}"}

                wait_time = base_wait_time * (2 ** (retries - 1))
                logger.warning("Retry %d/%d after %.1fs: %s", retries, self.max_retries, wait_time, e)
                time.sleep(wait_time)

        return {"error": "Max retries exceeded"}
