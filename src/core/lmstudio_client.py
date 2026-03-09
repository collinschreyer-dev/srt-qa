#!/usr/bin/env python3
"""
LM Studio client adapter for Section 508 compliance analysis.

This module provides a drop-in replacement for BedrockClient that works with
LM Studio's local OpenAI-compatible API endpoint.

Usage:
    1. Start LM Studio and load a model
    2. Enable the local server (default: http://localhost:1234)
    3. Set environment variable: USE_LMSTUDIO=true
    4. Optionally set: LMSTUDIO_BASE_URL=http://localhost:1234/v1
"""

import json
import logging
import os
import time
from typing import Dict, Any, List, Optional

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "OpenAI package required for LM Studio. Install with: pip install openai"
    )

logger = logging.getLogger(__name__)


class LMStudioClient:
    """
    LM Studio client that mimics BedrockClient interface.
    Uses OpenAI-compatible API provided by LM Studio.
    """
    
    def __init__(self, base_url: str = None, timeout: int = 120, max_retries: int = 3):
        """
        Initialize LM Studio client.
        
        Args:
            base_url: LM Studio API endpoint (default: http://localhost:1234/v1)
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
        """
        self.base_url = base_url or os.getenv('LMSTUDIO_BASE_URL', 'http://localhost:1234/v1')
        self.max_retries = max_retries
        self.timeout = timeout
        
        # Initialize OpenAI client pointing to LM Studio
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="lm-studio"  # LM Studio doesn't require real API key
        )
        
        logger.info(f"Initialized LM Studio client at {self.base_url}")
        
        # Test connection
        try:
            models = self.client.models.list()
            logger.info(f"Connected to LM Studio. Available models: {[m.id for m in models.data]}")
        except Exception as e:
            logger.warning(f"Could not connect to LM Studio: {e}")
            logger.warning("Make sure LM Studio is running with local server enabled")
    
    def _invoke_model(self,
                      model_id_or_arn: str,
                      prompt: str,
                      max_tokens: int,
                      temperature: float,
                      top_p: Optional[float] = None,
                      top_k: Optional[int] = None,
                      stop_sequences: Optional[List[str]] = None,
                      is_json_output: bool = True) -> Dict[str, Any]:
        """
        Invoke LM Studio model with retry logic.
        
        Note: model_id_or_arn is ignored - LM Studio uses whatever model is loaded.
        """
        retries = 0
        base_wait_time = 1.0
        
        while retries <= self.max_retries:
            try:
                # Prepare request parameters
                kwargs = {
                    "model": "local-model",  # LM Studio uses loaded model
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "timeout": self.timeout
                }
                
                if top_p is not None:
                    kwargs["top_p"] = top_p
                if stop_sequences:
                    kwargs["stop"] = stop_sequences
                
                # Make API call
                response = self.client.chat.completions.create(**kwargs)
                
                # Extract response text
                raw_text_response = response.choices[0].message.content
                
                if not raw_text_response:
                    logger.warning("Empty response from LM Studio")
                    return {"error": "Empty response from LM Studio"}
                
                logger.debug(f"LM Studio response: {raw_text_response[:500]}...")
                
                # Parse JSON if expected
                if is_json_output:
                    try:
                        # Try direct JSON parse
                        result = json.loads(raw_text_response)
                        return result
                    except json.JSONDecodeError:
                        # Try to extract JSON from markdown code blocks
                        import re
                        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', 
                                             raw_text_response, re.DOTALL)
                        if json_match:
                            try:
                                result = json.loads(json_match.group(1))
                                return result
                            except json.JSONDecodeError:
                                pass
                        
                        # Try to find JSON object in text
                        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', 
                                             raw_text_response, re.DOTALL)
                        if json_match:
                            try:
                                result = json.loads(json_match.group(0))
                                return result
                            except json.JSONDecodeError:
                                pass
                        
                        logger.warning(f"Could not parse JSON from response: {raw_text_response[:200]}")
                        return {
                            "error": "Failed to parse JSON response",
                            "raw_response": raw_text_response
                        }
                else:
                    return {"response": raw_text_response}
                    
            except Exception as e:
                retries += 1
                if retries > self.max_retries:
                    logger.error(f"Failed after {self.max_retries} retries: {e}")
                    return {"error": f"LM Studio API error: {str(e)}"}
                
                wait_time = base_wait_time * (2 ** (retries - 1))
                logger.warning(f"Retry {retries}/{self.max_retries} after {wait_time}s: {e}")
                time.sleep(wait_time)
        
        return {"error": "Max retries exceeded"}
    
    def assess_508_applicability(self, text: str, model_id: str,
                                  temperature: float = 0.3, max_tokens: int = 1000,
                                  top_p: Optional[float] = None, 
                                  top_k: Optional[int] = None) -> Dict[str, Any]:
        """Analyze if Section 508 applies to the document."""
        
        prompt = f"""Analyze this government solicitation document to determine if Section 508 accessibility requirements apply.

Section 508 applies when:
- The procurement involves ICT (Information and Communication Technology)
- This includes software, hardware, websites, electronic content, or digital services
- It does NOT apply to purely physical items, construction, or non-ICT services

Document text:
{text[:4000]}

Respond with JSON only:
{{
    "is_508_applicable": true/false,
    "confidence_score": 0-100,
    "has_explicit_508_mention": true/false,
    "is_discussing_508": true/false,
    "is_physical_only": true/false,
    "explanation": "brief explanation",
    "website_source": "DIBBS/NECO/SAM/PIEE/FedConnect/Unknown",
    "is_cots_product": true/false,
    "alternative_accessibility_regs": ["list any alternative regulations mentioned"],
    "false_positives_filtered": ["list any false positives like Kaspersky clauses"]
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_applicability_response()
        
        return response
    
    def analyze_ict_types(self, text: str, model_id: str,
                         temperature: float = 0.3, max_tokens: int = 1000,
                         top_p: Optional[float] = None, 
                         top_k: Optional[int] = None) -> Dict[str, Any]:
        """Analyze ICT types present in the document."""
        
        prompt = f"""Identify the types of ICT (Information and Communication Technology) in this solicitation.

ICT Types:
- ICT Products: Physical technology products
- ICT Services: Technology services
- Electronic Content: Documents, media, web content
- Software: Applications, systems, platforms
- Hardware: Computers, devices, equipment
- Support Documentation & Services: Manuals, help systems

Document text:
{text[:4000]}

Respond with JSON only:
{{
    "ict_types": {{
        "ICT Products": true/false,
        "ICT Services": true/false,
        "Electronic Content": true/false,
        "Software": true/false,
        "Hardware": true/false,
        "Support Documentation & Services": true/false
    }},
    "explanation": "brief explanation of identified ICT types"
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_ict_response()
        
        return response
    
    def analyze_508_compliance(self, text: str, standard_text: str, 
                          model_id: str, temperature: float = 0.3, 
                          max_tokens: int = 1000,
                          top_p: Optional[float] = None, 
                          top_k: Optional[int] = None) -> Dict[str, Any]:
        """Analyze compliance with Section 508 requirements based on prior pipeline step results."""
        
        prompt = f"""You are an expert Section 508 compliance analyst making a FINAL determination.

You are the last step in an automated analysis pipeline. The previous steps have already:
1. Assessed whether Section 508 applies to this solicitation
2. Identified what types of ICT (Information and Communication Technology) are involved
3. Used RAG (Retrieval Augmented Generation) to find sections of the document that match known 508 standards
4. Had an AI explain and validate each match

Below is the complete evidence gathered by the pipeline. Use ALL of this evidence to make your final compliance determination.

**IMPORTANT**: A solicitation is COMPLIANT if it includes appropriate Section 508 / accessibility language for the ICT being procured. This includes references to the Rehabilitation Act, WCAG, accessibility requirements, FAR clauses related to disability/accessibility, or explicit 508 mentions. Do NOT judge the document's own formatting — judge whether the solicitation CONTENT adequately addresses accessibility requirements.

{text}

**SECTION 508 STANDARD (for reference)**:
{standard_text[:3000]}

Based on ALL the evidence above, provide your final compliance determination.

Respond with JSON only:
{{
    "is_compliant": true/false,
    "compliance_explanation": "detailed explanation referencing the specific evidence from the pipeline steps",
    "key_standards": ["list of key standards identified by the pipeline"],
    "compliance_gaps": ["list any gaps or concerns, or empty if compliant"]
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_compliance_response()
        
        return response
    
    def explain_matched_section(self, chunk_text: str, standard_text: str, 
                               model_id: str, temperature: float = 0.3, 
                               max_tokens: int = 400,
                               top_p: Optional[float] = None, 
                               top_k: Optional[int] = None) -> str:
        """Generate explanation for why a chunk matches a standard."""
        
        prompt = f"""Explain why this document text relates to this Section 508 standard.

Document text:
{chunk_text[:500]}

Section 508 standard:
{standard_text[:500]}

Provide a brief, clear explanation of the relationship (2-3 sentences)."""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=False
        )
        
        if "error" in response:
            return "Unable to generate explanation."
        
        return response.get("response", "No explanation available.")
    
    def validate_match_meaningfulness(self, chunk_text: str, matched_standard: str,
                                     similarity_score: float, model_id: str,
                                     temperature: float = 0.3, max_tokens: int = 500,
                                     top_p: Optional[float] = None,
                                     top_k: Optional[int] = None) -> Dict[str, Any]:
        """Validate if a vector match is meaningful for compliance assessment."""
        
        prompt = f"""Evaluate if this document chunk meaningfully relates to Section 508 compliance.

Document chunk:
{chunk_text[:500]}

Matched standard:
{matched_standard[:500]}

Similarity score: {similarity_score}

Respond with JSON only:
{{
    "is_meaningful_match": true/false,
    "reasoning": "brief explanation why this is/isn't meaningful",
    "relevance_category": "requirement/instruction/background/false_positive",
    "confidence": 0.0-1.0
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_validation_response()
        
        return response
    
    def validate_match_explanation(self, match_explanation: str, model_id: str,
                                   temperature: float = 0.1, max_tokens: int = 300,
                                   top_p: Optional[float] = None,
                                   top_k: Optional[int] = None) -> Dict[str, Any]:
        """Validate if a matched explanation logically supports Section 508 applicability."""
        
        prompt = f"""You are reviewing text that was previously identified as potentially indicating a requirement for Section 508 compliance.

Validate whether the provided matched explanation logically supports the conclusion that Section 508 compliance should apply.

Matched Explanation:
\"\"\"{match_explanation}\"\"\"

Respond with JSON only:
{{
  "is_meaningful_match": true/false,
  "reasoning": "Briefly explain why the matched section logically justifies or does not justify applicability of Section 508 compliance."
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_validation_response()
        
        return response

    def generate_recommendations(self, solicitation_summary: Dict[str, Any], 
                                model_id: str, temperature: float = 0.3, 
                                max_tokens: int = 1000,
                                top_p: Optional[float] = None, 
                                top_k: Optional[int] = None) -> List[str]:
        """Generate recommendations based on analysis."""
        
        prompt = f"""Based on this Section 508 analysis, provide actionable recommendations.

Analysis summary:
- 508 Applicable: {solicitation_summary.get('is_508_applicable', False)}
- Compliant: {solicitation_summary.get('is_compliant', False)}
- ICT Types: {solicitation_summary.get('ict_types', {})}

Provide 3-5 specific, actionable recommendations as a JSON array:
["recommendation 1", "recommendation 2", "recommendation 3"]"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_recommendations()
        
        if isinstance(response, list):
            return response
        elif isinstance(response, dict) and "recommendations" in response:
            return response["recommendations"]
        else:
            return self._default_recommendations()
    
    def generate_solicitation_summary_analysis(self, individual_file_analyses: List[Dict[str, Any]],
                                              solicitation_id: str, model_id: str,
                                              temperature: float = 0.3, max_tokens: int = 2000,
                                              top_p: Optional[float] = None,
                                              top_k: Optional[int] = None) -> Dict[str, Any]:
        """Generate AI summary for entire solicitation."""
        
        files_summary = "\n".join([
            f"- {f.get('file_name', 'Unknown')}: 508 Applicable={f.get('is_508_applicable', False)}, "
            f"Compliant={f.get('is_compliant', False)}, Matches={f.get('matches_found', 0)}"
            for f in individual_file_analyses[:20]  # Limit to first 20 files
        ])
        
        prompt = f"""Analyze this government solicitation for Section 508 compliance.

Solicitation ID: {solicitation_id}
Total files: {len(individual_file_analyses)}

File analyses:
{files_summary}

Provide a comprehensive assessment as JSON:
{{
    "solicitation_applicable": true/false,
    "solicitation_compliant": true/false,
    "conflicts_detected": true/false,
    "conflict_resolution_summary": "explanation of any conflicts",
    "procurement_type": "description",
    "primary_ict_types": ["list"],
    "has_cots_products": true/false,
    "explicit_508_coverage": true/false,
    "solicitation_explanation": "overall assessment",
    "key_findings": ["finding 1", "finding 2"],
    "priority_recommendations": ["rec 1", "rec 2"],
    "overall_risk_level": "Low/Medium/High"
}}"""
        
        response = self._invoke_model(
            model_id, prompt, max_tokens, temperature, top_p, top_k, is_json_output=True
        )
        
        if "error" in response:
            return self._default_solicitation_summary_response(solicitation_id)
        
        return response
    
    # Default responses for error handling
    
    def _default_applicability_response(self) -> Dict[str, Any]:
        logger.warning("Returning default applicability response")
        return {
            "is_508_applicable": False,
            "confidence_score": 0,
            "has_explicit_508_mention": False,
            "is_discussing_508": False,
            "is_physical_only": False,
            "explanation": "Analysis failed - manual review required",
            "website_source": "Unknown",
            "is_cots_product": False,
            "alternative_accessibility_regs": [],
            "false_positives_filtered": []
        }
    
    def _default_ict_response(self) -> Dict[str, Any]:
        logger.warning("Returning default ICT response")
        return {
            "ict_types": {
                "ICT Products": False,
                "ICT Services": False,
                "Electronic Content": False,
                "Software": False,
                "Hardware": False,
                "Support Documentation & Services": False
            },
            "explanation": "ICT analysis failed - manual review required"
        }
    
    def _default_compliance_response(self) -> Dict[str, Any]:
        logger.warning("Returning default compliance response")
        return {
            "is_compliant": False,
            "compliance_explanation": "Compliance analysis failed - manual review required",
            "key_standards": [],
            "compliance_gaps": ["Analysis error - manual review needed"]
        }
    
    def _default_validation_response(self) -> Dict[str, Any]:
        logger.warning("Returning default validation response")
        return {
            "is_meaningful_match": False,
            "reasoning": "Validation failed",
            "relevance_category": "unknown",
            "confidence": 0.0
        }
    
    def _default_recommendations(self) -> List[str]:
        logger.warning("Returning default recommendations")
        return ["Analysis failed - manual expert review required for Section 508 compliance assessment"]
    
    def _default_solicitation_summary_response(self, solicitation_id: str) -> Dict[str, Any]:
        logger.warning(f"Returning default solicitation summary for {solicitation_id}")
        return {
            "solicitation_applicable": False,
            "solicitation_compliant": False,
            "conflicts_detected": False,
            "conflict_resolution_summary": "Analysis failed",
            "procurement_type": "Unknown",
            "primary_ict_types": [],
            "has_cots_products": False,
            "explicit_508_coverage": False,
            "solicitation_explanation": "AI analysis failed - manual review required",
            "key_findings": ["Analysis error"],
            "priority_recommendations": ["Manual review required"],
            "overall_risk_level": "Unknown"
        }
