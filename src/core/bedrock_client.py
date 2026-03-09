#!/usr/bin/env python3
"""
Enhanced AWS Bedrock API client for Section 508 compliance analysis.

This module handles all communication with AWS Bedrock models for:
- Assessing Section 508 applicability with enhanced context awareness
- Analyzing ICT types with quality assessment
- Analyzing compliance with standards using multi-factor analysis
- Generating enhanced recommendations with quality considerations
- Providing structured explanations for vector matches

ENHANCED FEATURES:
- Support for enhanced vector matching integration
- Structured explanation generation with quality scoring
- Context-aware prompt engineering
- False positive detection and filtering
- COTS product handling and alternative regulation support
- Quality assessment for explanations and compliance analysis
- Enhanced error handling and retry logic
"""

import regex as re
import json
import time
import random
import logging
import boto3
from botocore.exceptions import ClientError
from typing import Dict, Any, List, Optional, Union

# Global constants
ICT_TYPES = [
    "ICT Products", "ICT Services", "Electronic Content", "Software",
    "Hardware", "Support Documentation & Services"
]
EXEMPTIONS = [
    "National Security Exemption", "Undue Burden Exemption",
    "ICT Functions in Maintenance and Monitoring Spaces Exception",
    "Fundamental Alteration Exception", "Federal Contracts Exception"
]

# Enhanced compliance patterns
ALTERNATIVE_ACCESSIBILITY_REGS = [
    "FAR 852-239-75",
    "BSA Commercial Items Rev 22 Sep 2022",
    "federal accessibility requirements",
    "applicable federal laws.*accessibility",
    "executive orders.*accessibility"
]

FALSE_POSITIVE_PATTERNS = [
    "52.204-19.*Kaspersky",
    "prohibition on contracting.*Kaspersky",
    "hardware.*software.*Kaspersky"
]

WEBSITE_INDICATORS = {
    'DIBBS': ["Standard Form 18", "GSA-FAR 48 CFR 53-215-1a"],
    'NECO': ["Exception to Standard Form 18", "Rev. 10-83"],
    'SAM': ["sam.gov", "System for Award Management"],
    'PIEE': ["piee.eb.mil"],
    'FedConnect': ["fedconnect.net"]
}

COTS_INDICATORS = [
    "commercial off-the-shelf",
    "COTS product",
    "commercially available",
    "standard commercial item"
]

# Enhanced explanation quality assessment patterns
EXPLANATION_QUALITY_INDICATORS = {
    'high_quality': [
        'directly references section 508',
        'explicitly requires',
        'compliance with wcag',
        'accessibility conformance',
        'assistive technology',
        'vendor shall provide'
    ],
    'medium_quality': [
        'accessibility',
        'section 508',
        'comply with',
        'requirements',
        'standards'
    ],
    'low_quality': [
        'mentions',
        'references',
        'includes',
        'general'
    ]
}

logger = logging.getLogger(__name__)

class BedrockClient:
    def __init__(self, region_name: str = 'us-east-1', timeout: int = 120, max_retries: int = 3):
        """
        Initializes the enhanced Bedrock client.

        Args:
            region_name (str): The AWS region to connect to.
            timeout (int): Connection timeout for the Boto3 client.
            max_retries (int): Maximum number of retries for throttling errors.
        """
        try:
            self.bedrock_runtime = boto3.client(
                service_name='bedrock-runtime',
                region_name=region_name
            )
            self.max_retries = max_retries
            logger.info(f"Initialized enhanced Bedrock client for region: {region_name} with max_retries: {max_retries}")
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise

    def _get_foundation_model_id(self, model_id_or_arn: str) -> str:
        """
        Extracts the foundation model ID from a model ID or ARN.
        Example ARN: arn:aws:bedrock:us-east-1:123456789012:inference-profile/anthropic.claude-3-sonnet...
        Example Model ID: anthropic.claude-3-sonnet...
        """
        if model_id_or_arn.startswith("arn:aws:bedrock:"):
            # For ARNs, the foundation model ID is usually after the last '/' or ':'
            parts = model_id_or_arn.split('/')
            if len(parts) > 1 and '.' in parts[-1]: # Checks if last part looks like a model ID
                potential_model_id = parts[-1]
                # Handle potential version suffixes like ':0' in profile names
                potential_model_id = potential_model_id.split(':')[0]
                if potential_model_id.startswith("us."): # Common prefix in some profile names
                     # Check specific models after stripping prefix
                     if potential_model_id[3:].startswith("anthropic.claude-3"): return potential_model_id[3:]
                     if potential_model_id[3:].startswith("anthropic.claude-"): return potential_model_id[3:]
                # Check specific models without prefix
                if potential_model_id.startswith("anthropic.claude-3"): return potential_model_id
                if potential_model_id.startswith("anthropic.claude-"): return potential_model_id
                if potential_model_id.startswith("ai21.j2"): return potential_model_id
                if potential_model_id.startswith("amazon.titan-text"): return potential_model_id

                logger.warning(f"Could not determine foundation model from profile name part: {parts[-1]}")
                return potential_model_id

            # Fallback for other ARN types
            if "anthropic.claude-3" in model_id_or_arn:
                match = re.search(r'(anthropic\.claude-3-[a-zA-Z0-9\-:]+)', model_id_or_arn)
                if match:
                    return match.group(1).split(':')[0]
                return "anthropic.claude-3"
            elif "anthropic.claude-" in model_id_or_arn:
                match = re.search(r'(anthropic\.claude-[a-zA-Z0-9\-:]+)', model_id_or_arn)
                if match:
                    return match.group(1).split(':')[0]
                return "anthropic.claude-"
            elif "ai21.j2" in model_id_or_arn:
                return "ai21.j2"
            elif "amazon.titan-text" in model_id_or_arn:
                match = re.search(r'(amazon\.titan-text-[\w-]+-v\d+)', model_id_or_arn)
                if match:
                    return match.group(1)
                return "amazon.titan-text"

            logger.warning(f"Could not reliably extract foundation model ID from ARN: {model_id_or_arn}")
            return model_id_or_arn
        # If it doesn't start with 'arn:', assume it's a direct model ID
        return model_id_or_arn.split(':')[0]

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
        Enhanced model invocation with retry logic and better error handling.
        """
        raw_text_response = None
        retries = 0
        base_wait_time = 1.0

        while retries <= self.max_retries:
            try:
                accept = 'application/json'
                contentType = 'application/json'

                # Determine the foundation model type for API structuring
                foundation_model_id_for_api = self._get_foundation_model_id(model_id_or_arn)
                logger.debug(f"Attempt {retries+1}/{self.max_retries+1}: Invoking model_or_arn: {model_id_or_arn}, using foundation_id_for_api: {foundation_model_id_for_api}")

                body = None
                # --- Model Provider Specific Logic ---
                # Claude 3 (Haiku, Sonnet, Opus) - Uses Messages API
                if foundation_model_id_for_api.startswith("anthropic.claude-3"):
                    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                    request_body_dict = {
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "messages": messages,
                    }
                    if top_p is not None: request_body_dict["top_p"] = top_p
                    if top_k is not None: request_body_dict["top_k"] = top_k
                    if stop_sequences: request_body_dict["stop_sequences"] = stop_sequences
                    body = json.dumps(request_body_dict)

                # Claude v1/v2 - Legacy Text Completions API
                elif foundation_model_id_for_api.startswith("anthropic.claude-") and \
                     not foundation_model_id_for_api.startswith("anthropic.claude-3"):
                    request_body_dict = {
                        "prompt": f"\n\nHuman: {prompt}\n\nAssistant:",
                        "max_tokens_to_sample": max_tokens,
                        "temperature": temperature,
                        "stop_sequences": stop_sequences or ["\n\nHuman:"]
                    }
                    if top_p is not None: request_body_dict["topP"] = top_p
                    if top_k is not None: request_body_dict["topK"] = top_k
                    body = json.dumps(request_body_dict)

                # AI21 J2 models
                elif foundation_model_id_for_api.startswith("ai21.j2"):
                    request_body_dict = {
                        "prompt": prompt, "maxTokens": max_tokens, "temperature": temperature,
                        "stopSequences": stop_sequences or []
                    }
                    if top_p is not None: request_body_dict["topP"] = top_p
                    if top_k is not None: request_body_dict["topK"] = top_k
                    body = json.dumps(request_body_dict)

                # Amazon Titan Text models
                elif foundation_model_id_for_api.startswith("amazon.titan-text"):
                    text_gen_config = {
                        "maxTokenCount": max_tokens, "temperature": temperature,
                        "stopSequences": stop_sequences or []
                    }
                    if top_p is not None: text_gen_config["topP"] = top_p
                    body = json.dumps({"inputText": prompt, "textGenerationConfig": text_gen_config})

                else:
                    logger.error(f"Model provider for {model_id_or_arn} (foundation: {foundation_model_id_for_api}) not explicitly handled.")
                    return {"error": f"Unsupported model provider or ID format for {model_id_or_arn}"}

                # --- API Call ---
                response = self.bedrock_runtime.invoke_model(
                    body=body, modelId=model_id_or_arn, accept=accept, contentType=contentType
                )
                response_body = json.loads(response.get('body').read())

                # --- Response Processing (Provider Specific) ---
                if foundation_model_id_for_api.startswith("anthropic.claude-3"):
                    if response_body.get("type") == "error":
                        logger.error(f"Claude 3 API Error: {response_body}")
                        return {"error": f"Claude 3 API Error: {response_body.get('error', {}).get('message', 'Unknown')}"}
                    content_blocks = response_body.get('content', [])
                    if content_blocks and content_blocks[0].get("type") == "text":
                        raw_text_response = content_blocks[0].get('text', '')
                    else:
                        logger.warning(f"Unexpected content block from Claude 3 {model_id_or_arn}: {content_blocks}")
                        raw_text_response = ""

                elif foundation_model_id_for_api.startswith("anthropic.claude-") and \
                     not foundation_model_id_for_api.startswith("anthropic.claude-3"):
                    raw_text_response = response_body.get('completion')

                elif foundation_model_id_for_api.startswith("ai21.j2"):
                    completions = response_body.get('completions')
                    if completions and completions[0].get('data'):
                        raw_text_response = completions[0].get('data').get('text')
                    else:
                        logger.warning(f"Unexpected response from AI21 {model_id_or_arn}: {response_body}")
                        raw_text_response = ""

                elif foundation_model_id_for_api.startswith("amazon.titan-text"):
                    results = response_body.get('results')
                    if results:
                        raw_text_response = results[0].get('outputText')
                    else:
                        logger.warning(f"Unexpected response from Titan {model_id_or_arn}: {response_body}")
                        raw_text_response = ""

                # --- Common Response Parsing ---
                if raw_text_response is None:
                    logger.warning(f"Raw text response was None after processing model {model_id_or_arn}.")
                    return {"error": "Failed to extract text response from model output"}
                if not raw_text_response.strip() and is_json_output:
                     logger.warning(f"Empty response content from {model_id_or_arn} when JSON output was expected.")
                     return {"error": "Empty response content from model when JSON was expected", "raw_response": raw_text_response}

                logger.debug(f"Raw response from {model_id_or_arn}: {raw_text_response[:500]}...")

                # --- JSON Parsing ---
                if is_json_output:
                    extracted_json = None
                    try:
                        extracted_json = json.loads(raw_text_response)
                        logger.debug(f"Direct JSON parse successful for {model_id_or_arn}")
                    except json.JSONDecodeError:
                        logger.warning(f"Direct JSON parse failed for {model_id_or_arn}, falling back to regex.")
                        json_match = re.search(r'\{(?:[^{}]|(?R))*\}|\[(?:[^\[\]]|(?R))*\]', raw_text_response, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(0)
                            try:
                                extracted_json = json.loads(json_str)
                                logger.info(f"Successfully parsed JSON via regex fallback for {model_id_or_arn}")
                            except json.JSONDecodeError as e_regex:
                                logger.error(f"JSONDecodeError (regex) for {model_id_or_arn}: {e_regex}. String: {json_str[:500]}...")
                                return {"error": "Failed to parse JSON (regex)", "raw_response": raw_text_response}
                        else:
                            logger.warning(f"No JSON object found via regex in {model_id_or_arn}. Raw: {raw_text_response[:500]}")
                            return {"error": "No JSON object found", "raw_response": raw_text_response}

                    if extracted_json is not None:
                        # Specific check for recommendations expecting a list
                        prompt_indicates_recommendations = "recommendations" in prompt.lower() and "json array" in prompt.lower()
                        if prompt_indicates_recommendations and not isinstance(extracted_json, list):
                            logger.warning(f"Expected list for recommendations from {model_id_or_arn}, got {type(extracted_json)}.")
                            if isinstance(extracted_json, dict):
                                potential_list = next((v for v in extracted_json.values() if isinstance(v, list)), None)
                                if potential_list is not None:
                                    logger.info("Extracted list from nested dict for recommendations.")
                                    return potential_list
                            return {"error": "Expected list for recommendations, got different structure", "raw_response": raw_text_response}
                        return extracted_json
                    else:
                        logger.error(f"Failed to extract JSON despite checks for {model_id_or_arn}.")
                        return {"error": "JSON extraction failed unexpectedly", "raw_response": raw_text_response}
                else:
                    # Return plain text response
                    return {"text_response": raw_text_response.strip()}

            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code")
                error_message = e.response.get("Error", {}).get("Message")
                logger.warning(f"Bedrock ClientError on attempt {retries+1}: {error_code} - {error_message}")

                if error_code == 'ThrottlingException' and retries < self.max_retries:
                    wait_time = (base_wait_time * (2 ** retries)) + random.uniform(0, 1)
                    logger.warning(f"Throttled. Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                    retries += 1
                    continue

                elif error_code == 'AccessDeniedException':
                    logger.error(f"Access Denied for model {model_id_or_arn}. Check IAM permissions.")
                    return {"error": f"Access Denied for model {model_id_or_arn}"}
                elif error_code == 'ValidationException':
                     if "on-demand throughput isn't supported" in error_message:
                          logger.error(f"ValidationException for {model_id_or_arn}: {error_message}.")
                          return {"error": f"Model {model_id_or_arn} not available for on-demand. Check Provisioned Throughput/Inference Profile settings."}
                     else:
                          logger.error(f"ValidationException for {model_id_or_arn}: {error_message}.")
                          return {"error": f"Bedrock Validation Error: {error_message}"}
                else:
                    logger.error(f"Unhandled Bedrock ClientError for {model_id_or_arn}: {error_code} - {error_message}")
                    return {"error": f"AWS Bedrock API error: {error_message}"}

            except Exception as e:
                logger.error(f"Unexpected error on attempt {retries+1} invoking model {model_id_or_arn}: {e}", exc_info=True)
                if retries >= self.max_retries:
                    return {"error": f"Unexpected error after {retries} retries: {e}"}
                return {"error": f"Unexpected error: {e}"}

        # If loop finishes due to max_retries exceeded
        logger.error(f"Request failed after {self.max_retries + 1} attempts for model {model_id_or_arn}.")
        return {"error": f"Request failed after {self.max_retries} retries (likely due to throttling)"}

    # === ENHANCED PUBLIC METHODS ===

    def assess_508_applicability(
        self,
        document_text: str,
        model_id: str,
        temperature: float = 0.1,
        max_tokens: int = 1000,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> dict:
        """
        Enhanced 508 applicability assessment with better context awareness and false positive filtering.
        """
        logger.info(
            "Assessing enhanced 508 applicability for text length %d chars using %s",
            len(document_text),
            model_id,
        )

        prompt = f"""
You are an expert federal solicitation analyst with enhanced Section 508 compliance expertise. 

**PRIMARY TASK**: Determine whether the **actual product or service being procured** (not the submission process) is subject to Section 508 accessibility requirements.

**ENHANCED ANALYSIS FRAMEWORK**:

❌ **COMPLETELY IGNORE (False Positives)**:
- Quote submission formats (Word, Excel, PDF, submission portals)
- Administrative submission requirements and deadlines
- Contract vehicles, CLINs, evaluation factors, generic FAR clauses
- Kaspersky prohibition clauses (FAR 52.204-19) - these are security, not accessibility
- Standard contract boilerplate language

✅ **FOCUS ON (True Indicators)**:
- The actual item/service being purchased (software, hardware, training, systems)
- Whether it includes Electronic & Information Technology (EIT) used by people
- Digital interfaces, embedded software, or user-facing technology
- Web portals, applications, databases, or interactive systems
- Training or services related to accessible technology

**ENHANCED CONTEXT AWARENESS**:
- **DIBBS procurements**: Often Navy parts/components - assess if they have digital interfaces
- **NECO procurements**: Standard forms - typically not subject to 508
- **SAM procurements**: General federal - apply standard 508 analysis
- **COTS products**: Commercial items may have different compliance expectations

**SPECIAL CONSIDERATIONS**:
- Simple peripheral devices (headsets, keyboards, mice) with NO embedded digital interface = NOT subject to 508
- Hardware WITH embedded software/displays/menus = MAY be subject to 508
- Any web-based system, software application, or digital platform = LIKELY subject to 508

───────── DOCUMENT (truncated to 15 kB) ─────────
{document_text[:15000]}
──────────────────────────────────────────────────

**OUTPUT FORMAT**: Return ONLY this JSON schema with enhanced fields:

{{
  "is_508_applicable": true/false,
  "confidence_score": 1-10,
  "key_eit_indicators": ["specific technology keywords found"],
  "applicability_explanation": "2-3 sentences explaining decision (NO mention of submission formats)",
  "accessibility_considerations": "Specific accessibility features needed or 'None' if not applicable",
  "is_physical_only": true/false,
  "has_explicit_508_mention": true/false,
  "alternative_accessibility_regs": ["FAR 852-239-75", "BSA Commercial Items", etc.],
  "is_cots_product": true/false,
  "website_source_indicators": ["DIBBS", "NECO", "SAM", "PIEE", "Unknown"],
  "false_positive_flags": ["admin_format_reference", "kaspersky_clause", etc.],
  "procurement_context": "Brief context about type of procurement",
  "ict_complexity": "Simple/Medium/Complex"
}}
"""

        response = self._invoke_model(
            model_id_or_arn=model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            is_json_output=True,
        )

        # Enhanced error handling and post-processing
        if "error" in response or not isinstance(response, dict):
            logger.warning(
                "Enhanced assess_508_applicability failed for model %s. Error: %s",
                model_id,
                response.get("error", "non-dict response"),
            )
            return self._default_applicability_response()

        # Enhanced post-processing guardrail
        admin_terms = {"word", "excel", "pdf", "quote submission", "quote format", "submission requirements"}
        explanation = response.get("applicability_explanation", "").lower()
        indicators = [k.lower() for k in response.get("key_eit_indicators", [])]

        # Enhanced false positive detection
        if (
            any(t in explanation for t in admin_terms)
            or (indicators and all(any(t in ind for t in admin_terms) for ind in indicators))
            or "kaspersky" in explanation
        ):
            logger.info("Enhanced false positive detection - overriding to N/A.")
            response["is_508_applicable"] = False
            response["is_physical_only"] = True
            response.setdefault("false_positive_flags", []).append("admin_format_reference")
            response["applicability_explanation"] = (
                "Administrative or security-related language detected. The actual procurement appears to be "
                "for physical items or services without Electronic & Information Technology components "
                "that would require Section 508 compliance."
            )
            response["key_eit_indicators"] = [
                ind for ind in response.get("key_eit_indicators", []) if ind.lower() not in admin_terms
            ]

        return response

    def analyze_508_compliance(self, document_text: str, standard_text: str, model_id: str,
                               temperature: float = 0.1, max_tokens: int = 800,
                               top_p: Optional[float] = None, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Enhanced 508 compliance analysis based on prior pipeline step results.
        """
        logger.info("Enhanced 508 compliance analysis using %s", model_id)
        prompt = (
            "You are an expert Section 508 compliance analyst making a FINAL determination.\n\n"
            "You are the last step in an automated analysis pipeline. The previous steps have already:\n"
            "1. Assessed whether Section 508 applies to this solicitation\n"
            "2. Identified what types of ICT are involved\n"
            "3. Used RAG to find sections of the document that match known 508 standards\n"
            "4. Had an AI explain and validate each match\n\n"
            "Below is the complete evidence gathered by the pipeline. Use ALL of this evidence "
            "to make your final compliance determination.\n\n"
            "**IMPORTANT**: A solicitation is COMPLIANT if it includes appropriate Section 508 / "
            "accessibility language for the ICT being procured. Do NOT judge the document's own "
            "formatting — judge whether the solicitation CONTENT adequately addresses accessibility.\n\n"
            "**FALSE POSITIVE FILTERING**:\n"
            "- FAR 52.204-19 (Kaspersky prohibition) is NOT accessibility related\n"
            "- Administrative submission requirements are NOT accessibility\n"
            "- Focus on substantive accessibility requirements\n\n"
            f"{document_text[:15000]}\n\n"
            "**SECTION 508 STANDARD (for reference)**:\n"
            f"{standard_text[:3000]}\n\n"
            "**OUTPUT FORMAT**: Return ONLY a JSON object with enhanced analysis:\n"
            "{\n"
            '  "is_discussing_508": boolean,\n'
            '  "compliance_explanation": "Detailed 2-3 sentence explanation referencing pipeline evidence",\n'
            '  "match_strength": integer (1-10 rating of specificity and actionability),\n'
            '  "specific_requirements": ["list of specific accessibility requirements found"],\n'
            '  "has_explicit_mention": boolean,\n'
            '  "alternative_regs_found": ["FAR 852-239-75", "BSA Commercial Items", etc.],\n'
            '  "false_positive_indicators": ["kaspersky_clause", "admin_language", etc.],\n'
            '  "procurement_context": "DIBBS/NECO/SAM/Unknown",\n'
            '  "is_cots_related": boolean,\n'
            '  "vendor_responsibilities": ["list of vendor accessibility obligations"],\n'
            '  "accessibility_standards_mentioned": ["WCAG 2.1", "Section 508", etc.],\n'
            '  "recommended_actions": "Brief description of needed improvements or confirmation of adequacy",\n'
            '  "quality_indicators": ["high", "medium", "low"] assessment\n'
            "}\n"
        )
        
        response = self._invoke_model(
            model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, is_json_output=True
        )
        
        if "error" in response:
            logger.warning(f"Enhanced analyze_508_compliance failed for model {model_id}. Error: {response['error']}")
            return self._default_compliance_response()
        elif not isinstance(response, dict):
             logger.error(f"Enhanced analyze_508_compliance received non-dict response type {type(response)} for model {model_id}")
             return self._default_compliance_response()
        
        return response

    def analyze_ict_types(self, text: str, model_id: str,
                      temperature: float = 0.3, max_tokens: int = 1000,
                      top_p: Optional[float] = None, top_k: Optional[int] = None) -> dict:
        """
        Enhanced ICT type analysis with context awareness and quality assessment.
        """
        logger.info("Enhanced ICT type analysis using %s", model_id)
        prompt = (
            "You are an expert in Section 508 compliance analysis. Perform an enhanced analysis of ICT types "
            "and context for the following solicitation.\n\n"
            
            "**ICT TYPES TO EVALUATE**:\n" +
            "\n".join([f"- {ict_type}" for ict_type in ICT_TYPES]) + "\n\n"
            
            "**EXEMPTIONS TO CONSIDER**:\n" +
            "\n".join([f"- {exemption}" for exemption in EXEMPTIONS]) + "\n\n"
            
            "**ENHANCED CONTEXT ANALYSIS**:\n"
            "1. **Procurement source assessment**:\n"
            "   - DIBBS: Often Navy parts/components, may not require ICT compliance\n"
            "   - NECO: Standard forms, typically non-ICT\n"
            "   - SAM: General federal procurements\n"
            "2. **ICT vs. Non-ICT distinction**:\n"
            "   - True ICT systems: software, websites, digital interfaces, databases\n"
            "   - Physical items with incidental software: may or may not be ICT\n"
            "   - Simple hardware devices: typically not ICT unless they have user interfaces\n"
            "3. **COTS product considerations**:\n"
            "   - Commercial products have different compliance expectations\n"
            "   - Vendor responsibility vs. government configuration\n"
            "4. **False trigger filtering**:\n"
            "   - Kaspersky prohibition clauses (security, not ICT procurement)\n"
            "   - Administrative software references (submission tools, not procured items)\n\n"
            
            "**SOLICITATION TEXT**:\n"
            f"{text[:18000]}\n\n"
            
            "**ANALYSIS TASK**:\n"
            "1. For each ICT Type, determine applicability with confidence scoring\n"
            "2. Identify any applicable exemptions with reasoning\n"
            "3. Assess procurement context and source implications\n"
            "4. Evaluate ICT complexity and accessibility risk level\n"
            "5. Detect false triggers and provide filtering recommendations\n\n"
            
            "**OUTPUT FORMAT**: Return ONLY a JSON object with enhanced ICT analysis:\n"
            "{\n"
            '  "ict_types": { ' + ", ".join([f'"{ict}": boolean' for ict in ICT_TYPES]) + ' },\n'
            '  "ict_confidence_scores": { ' + ", ".join([f'"{ict}": float' for ict in ICT_TYPES]) + ' },\n'
            '  "exemptions": { ' + ", ".join([f'"{ex}": boolean' for ex in EXEMPTIONS]) + ' },\n'
            '  "explanation": "Comprehensive 3-5 sentence explanation of ICT assessment",\n'
            '  "procurement_context": "DIBBS/NECO/SAM/PIEE/Unknown",\n'
            '  "is_likely_non_ict": boolean,\n'
            '  "ict_complexity": "Simple/Medium/Complex",\n'
            '  "accessibility_risk_level": "Low/Medium/High",\n'
            '  "false_trigger_detected": boolean,\n'
            '  "false_trigger_types": ["kaspersky", "admin_software", etc.],\n'
            '  "cots_indicators": ["phrases indicating COTS products"],\n'
            '  "hardware_components": ["list of hardware items identified"],\n'
            '  "software_components": ["list of software items identified"],\n'
            '  "user_interface_requirements": ["interface requirements found"],\n'
            '  "navy_parts_indicators": boolean,\n'
            '  "recommended_508_applicability": boolean\n'
            "}\n"
        )
        
        response = self._invoke_model(
            model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, is_json_output=True
        )
        
        if "error" in response:
            logger.warning(f"Enhanced analyze_ict_types failed for model {model_id}. Error: {response['error']}")
            return self._default_ict_response()
        elif not isinstance(response, dict):
            logger.error(f"Enhanced analyze_ict_types received non-dict response type {type(response)} for model {model_id}")
            return self._default_ict_response()
        
        return response

    def explain_matched_section(self, chunk_text: str, standard_text: str, model_id: str,
                               temperature: float = 0.3, max_tokens: int = 400,
                               top_p: Optional[float] = None, top_k: Optional[int] = None) -> str:
       """
       Enhanced explanation generation with quality assessment and structured output.
       Now returns structured data for enhanced CSV integration.
       """
       logger.info("Generating enhanced explanation for matched section using %s", model_id)
       prompt = (
           "You are an expert Section 508 compliance analyst. Analyze the relationship between a solicitation excerpt "
           "and a matched Section 508 standard to provide a comprehensive, quality-assessed explanation.\n\n"
           
           "**SOLICITATION EXCERPT**:\n" + chunk_text[:2000] + "\n\n"
           "**MATCHED 508 STANDARD**:\n" + standard_text[:2000] + "\n\n"
           
           "**ENHANCED ANALYSIS FRAMEWORK**:\n"
           "1. **Relationship Assessment**:\n"
           "   - Genuine accessibility requirement with specific compliance obligations\n"
           "   - Alternative accessibility regulation (FAR 852-239-75, BSA Commercial Items)\n"
           "   - False positive (Kaspersky clause, administrative language, incidental mention)\n"
           "   - COTS product reference requiring vendor responsibility\n\n"
           
           "2. **Compliance Implication Analysis**:\n"
           "   - Direct compliance mandate vs. general reference\n"
           "   - Vendor responsibility assignment vs. government obligation\n"
           "   - Specific accessibility features vs. general compliance language\n"
           "   - Evaluation criteria vs. contractual requirement\n\n"
           
           "3. **Quality Assessment Criteria**:\n"
           "   - Specificity: Are specific standards (WCAG, Section 508) mentioned?\n"
           "   - Actionability: Are there clear compliance obligations or deliverables?\n"
           "   - Context relevance: Does this relate to the actual procurement or administration?\n\n"
           
           "**TASK**: Provide a concise but comprehensive explanation (2-3 sentences) that:\n"
           "1. Describes the specific relationship between excerpt and standard\n"
           "2. Explains the compliance implications and vendor responsibilities\n"
           "3. Identifies any false positive indicators or alternative regulations\n"
           "4. Assesses the quality and actionability of the compliance requirement\n\n"
           
           "**OUTPUT FORMAT**: Provide ONLY the plain text explanation (2-3 sentences). "
           "Focus on compliance implications and avoid generic language. "
           "Be specific about what accessibility features or standards are addressed."
       )
       
       response_dict = self._invoke_model(
           model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
           top_p=top_p, top_k=top_k, is_json_output=False
       )
       
       content = response_dict.get("text_response", "")
       if not content or "error" in response_dict:
           error_msg = response_dict.get('error', 'Empty response')
           logger.error(f"Enhanced explanation generation failed using {model_id}. Error: {error_msg}")
           return f"Enhanced explanation unavailable. Error: {error_msg}"
       
       return content.strip()
   
    def validate_match_explanation(
        self,
        match_explanation: str,
        model_id: str,
        temperature: float = 0.1,
        max_tokens: int = 300,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        NEW: Validates if a matched explanation logically supports Section 508 applicability.
        """
        logger.info("Validating match explanation for meaningfulness using %s", model_id)

        prompt = f"""
You are reviewing text that was previously identified as potentially indicating a requirement for Section 508 compliance.

Your task is to validate whether the provided matched explanation logically supports the conclusion that Section 508 compliance should indeed apply.

Matched Explanation:
\"\"\"
{match_explanation}
\"\"\"

Evaluate the provided explanation and answer with a JSON object:

{{
  "is_meaningful_match": true or false,
  "reasoning": "Briefly explain why the matched section logically justifies or does not justify applicability of Section 508 compliance."
}}

Criteria for meaningful match:
- Clearly references Electronic and Information Technology (EIT), such as software, digital content, websites, telecommunications, or multimedia.
- Explicitly or implicitly indicates a requirement that would impact accessibility for individuals with disabilities.
- Directly or indirectly aligns with Section 508 standards for digital or electronic accessibility.

If the match is vague, unrelated, or insufficient to justify Section 508 compliance, mark as false.
"""
        response = self._invoke_model(
            model_id_or_arn=model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            is_json_output=True,
        )

        if "error" in response or not isinstance(response, dict):
            logger.warning(
                "validate_match_explanation failed for model %s. Error: %s",
                model_id,
                response.get("error", "non-dict response"),
            )
            return self._default_validation_response()

        return response

    def assess_match_meaningfulness(
       self, 
       chunk_text: str, 
       standard_text: str, 
       similarity_score: float,
       model_id: str,
       temperature: float = 0.2,
       max_tokens: int = 300,
       top_p: Optional[float] = None,
       top_k: Optional[int] = None
   ) -> Dict[str, Any]:
       """
       NEW: Enhanced LLM-based assessment of match quality and relevance for vector matching.
       """
       logger.info("Assessing match meaningfulness using enhanced LLM analysis with %s", model_id)
       
       prompt = (
           "You are an expert Section 508 compliance analyst. Assess the quality and meaningfulness of a vector similarity match "
           "between a solicitation text chunk and a Section 508 standard.\n\n"
           
           f"**SOLICITATION CHUNK**:\n{chunk_text[:1500]}\n\n"
           f"**MATCHED 508 STANDARD**:\n{standard_text[:1500]}\n\n"
           f"**SIMILARITY SCORE**: {similarity_score:.3f} (lower = more similar)\n\n"
           
           "**ASSESSMENT CRITERIA**:\n"
           "1. **Relevance**: Does the chunk genuinely relate to accessibility compliance?\n"
           "2. **Specificity**: Are specific accessibility requirements or standards mentioned?\n"
           "3. **Actionability**: Does this create compliance obligations or vendor responsibilities?\n"
           "4. **False Positive Risk**: Could this be administrative language or security clauses?\n"
           "5. **Context Appropriateness**: Does this match serve the purpose of 508 compliance analysis?\n\n"
           
           "**OUTPUT FORMAT**: Return ONLY a JSON object:\n"
           "{\n"
           '  "is_meaningful_match": boolean,\n'
           '  "quality_score": float (0.0-1.0),\n'
           '  "relevance_category": "high_relevance/medium_relevance/low_relevance/false_positive",\n'
           '  "false_positive_likelihood": float (0.0-1.0),\n'
           '  "compliance_relationship": "direct_requirement/indirect_reference/evaluation_criteria/false_positive",\n'
           '  "accessibility_specificity": "explicit_standards/general_accessibility/incidental_mention/none",\n'
           '  "vendor_responsibility_level": "high/medium/low/none",\n'
           '  "reasoning": "Brief explanation of assessment (1-2 sentences)"\n'
           "}\n"
       )
       
       response = self._invoke_model(
           model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
           top_p=top_p, top_k=top_k, is_json_output=True
       )
       
       if "error" in response or not isinstance(response, dict):
           logger.warning(f"Match meaningfulness assessment failed for model {model_id}. Error: {response.get('error', 'Invalid response')}")
           return {
               "is_meaningful_match": False,
               "quality_score": 0.0,
               "relevance_category": "unknown",
               "false_positive_likelihood": 1.0,
               "compliance_relationship": "unknown",
               "accessibility_specificity": "none",
               "vendor_responsibility_level": "none",
               "reasoning": "Assessment failed due to LLM error"
           }
       
       return response

    def categorize_compliance_requirement(
       self, 
       text: str, 
       model_id: str,
       temperature: float = 0.2,
       max_tokens: int = 200,
       top_p: Optional[float] = None,
       top_k: Optional[int] = None
   ) -> Dict[str, str]:
       """
       NEW: Categorize the type of compliance requirement found in text.
       """
       logger.info("Categorizing compliance requirement using %s", model_id)
       
       prompt = (
           "Categorize the type of Section 508 accessibility compliance requirement in the following text.\n\n"
           
           f"**TEXT TO ANALYZE**:\n{text[:2000]}\n\n"
           
           "**CATEGORIES**:\n"
           "- **hardware**: Hardware devices, equipment with physical accessibility features\n"
           "- **software**: Software applications, programs, mobile apps\n"
           "- **web**: Websites, web applications, online portals\n"
           "- **electronic_content**: Documents, multimedia, digital content\n"
           "- **authoring_tools**: Tools for creating accessible content\n"
           "- **vendor_responsibility**: Vendor obligations and deliverables\n"
           "- **evaluation_criteria**: How accessibility will be evaluated\n"
           "- **training_services**: Accessibility training or consulting services\n"
           "- **alternative_regulation**: Non-508 accessibility requirements\n"
           "- **false_positive**: Administrative, security, or unrelated content\n\n"
           
           "**OUTPUT FORMAT**: Return ONLY a JSON object:\n"
           "{\n"
           '  "primary_category": "category_name",\n'
           '  "secondary_categories": ["additional applicable categories"],\n'
           '  "specific_requirements": ["specific accessibility features mentioned"],\n'
           '  "confidence": float (0.0-1.0)\n'
           "}\n"
       )
       
       response = self._invoke_model(
           model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
           top_p=top_p, top_k=top_k, is_json_output=True
       )
       
       if "error" in response or not isinstance(response, dict):
           logger.warning(f"Compliance requirement categorization failed for model {model_id}")
           return {
               "primary_category": "unknown",
               "secondary_categories": [],
               "specific_requirements": [],
               "confidence": 0.0
           }
       
       return response

    def generate_recommendations(self, solicitation_summary: Dict[str, Any], model_id: str,
                                temperature: float = 0.3, max_tokens: int = 1000,
                                top_p: Optional[float] = None, top_k: Optional[int] = None) -> List[str]:
       """
       Enhanced recommendation generation with quality considerations and context awareness.
       """
       logger.info("Generating enhanced recommendations using %s", model_id)
       
       # Extract enhanced info from the summary dict
       ict_types = [t for t, v in solicitation_summary.get("ict_types", {}).items() if v]
       is_compliant = solicitation_summary.get("is_compliant", False)
       match_count = solicitation_summary.get("match_count", 0)
       has_explicit_mention = solicitation_summary.get("has_explicit_mention", False)
       alternative_regs = solicitation_summary.get("alternative_regs_found", [])
       is_cots = solicitation_summary.get("is_cots_related", False)
       procurement_context = solicitation_summary.get("procurement_context", "Unknown")
       
       # Enhanced context from quality metrics (if available)
       avg_quality = solicitation_summary.get("average_quality", 0)
       high_quality_matches = solicitation_summary.get("high_quality_matches", 0)
       false_positives_detected = solicitation_summary.get("false_positives_detected", False)

       prompt = (
           "You are an expert Section 508 compliance analyst providing enhanced, actionable recommendations "
           "for a government solicitation based on comprehensive analysis.\n\n"
           
           "**ENHANCED ANALYSIS SUMMARY**:\n"
           "- **ICT Types Identified**: " + (", ".join(ict_types) if ict_types else "None identified") + "\n"
           "- **Current Compliance Status**: " + ("Compliant" if is_compliant else "Non-Compliant") + "\n"
           "- **Vector Matches Found**: " + str(match_count) + " (high-quality: " + str(high_quality_matches) + ")\n"
           "- **Explicit Section 508 Mention**: " + str(has_explicit_mention) + "\n"
           "- **Alternative Regulations Found**: " + (", ".join(alternative_regs) if alternative_regs else "None") + "\n"
           "- **COTS Product Identified**: " + str(is_cots) + "\n"
           "- **Procurement Context**: " + procurement_context + "\n"
           "- **Average Match Quality**: " + str(avg_quality) + "/1.0\n"
           "- **False Positives Detected**: " + str(false_positives_detected) + "\n\n"
           
           "**ENHANCED RECOMMENDATION FRAMEWORK**:\n"
           "1. **Quality-Based Recommendations**:\n"
           "   - High quality matches: Focus on maintaining and expanding good practices\n"
           "   - Low quality matches: Emphasize specificity and actionable requirements\n"
           "   - False positives: Clarify actual accessibility vs. administrative requirements\n\n"
           
           "2. **Context-Specific Guidance**:\n"
           "   - **COTS Products**: Vendor responsibility, configuration, testing requirements\n"
           "   - **DIBBS/Navy Context**: Operational environment, alternative compliance paths\n"
           "   - **Alternative Regulations**: Build upon existing accessibility language\n"
           "   - **High-Risk ICT**: Comprehensive testing and validation requirements\n\n"
           
           "3. **Procurement-Specific Considerations**:\n"
           "   - Contract language improvements\n"
           "   - Vendor deliverable specifications\n"
           "   - Evaluation criteria enhancements\n"
           "   - Post-award compliance monitoring\n\n"
           
           "**TASK**: Generate 4-6 specific, actionable recommendations tailored to the analysis above. "
           "Each recommendation should be:\n"
           "- Specific to the identified ICT types and compliance gaps\n"
           "- Actionable with clear implementation steps\n"
           "- Appropriate for the procurement context and quality level\n"
           "- Focused on improving accessibility outcomes\n\n"
           
           "**SPECIAL FOCUS AREAS**:\n"
       )
       
       # Add context-specific focus areas
       if is_cots:
           prompt += "- **COTS Product Requirements**: Include vendor accessibility statements, configuration guides, and testing protocols\n"
       
       if procurement_context == "DIBBS":
           prompt += "- **Navy/Military Context**: Consider operational requirements and alternative compliance approaches\n"
       
       if false_positives_detected:
           prompt += "- **False Positive Clarification**: Distinguish actual accessibility requirements from administrative clauses\n"
       
       if avg_quality < 0.5:
           prompt += "- **Quality Improvement**: Focus on specific, measurable accessibility requirements\n"
       
       prompt += (
           "\n**OUTPUT FORMAT**: Return ONLY a JSON array of recommendation strings:\n"
           '["Specific recommendation 1...", "Specific recommendation 2...", ...]\n\n'
           "Each recommendation should be 1-2 sentences and directly actionable."
       )
       
       response = self._invoke_model(
           model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
           top_p=top_p, top_k=top_k, is_json_output=True
       )

       # Enhanced response handling
       if isinstance(response, list):
           if all(isinstance(item, str) for item in response):
               logger.info(f"Generated {len(response)} enhanced recommendations")
               return response
           else:
               logger.warning(f"Enhanced recommendations contained non-string elements from {model_id}")
               return self._default_recommendations()
       elif isinstance(response, dict) and "error" in response:
           logger.warning(f"Enhanced recommendations generation failed for model {model_id}. Error: {response['error']}")
           return self._default_recommendations()
       else:
            logger.warning(f"Enhanced recommendations unexpected format from {model_id}. Expected list, got {type(response)}")
            if isinstance(response, dict):
                potential_list = next((v for v in response.values() if isinstance(v, list) and all(isinstance(i, str) for i in v)), None)
                if potential_list is not None:
                    logger.info("Extracted enhanced recommendations list from nested dict.")
                    return potential_list
            return self._default_recommendations()

    def generate_key_findings(self, file_summaries: List[str], overall_compliance_status: str, model_id: str,
                             temperature: float = 0.3, max_tokens: int = 1000,
                             top_p: Optional[float] = None, top_k: Optional[int] = None) -> List[str]:
       """
       Enhanced key findings generation with quality awareness and actionable insights.
       """
       logger.info("Generating enhanced key findings using %s", model_id)
       summaries_text = "\n\n".join(file_summaries)
       max_summary_length = 18000
       if len(summaries_text) > max_summary_length:
           summaries_text = summaries_text[:max_summary_length] + "\n...[summary truncated]..."

       prompt = (
           "You are an expert Section 508 compliance analyst generating enhanced key findings for a government solicitation. "
           f"**Overall Compliance Status**: {overall_compliance_status}\n\n"
           
           "**ENHANCED ANALYSIS FRAMEWORK**:\n"
           "- **Quality-based insights**: Consider match quality, false positive rates, and analysis confidence\n"
           "- **Alternative accessibility regulations**: FAR 852-239-75, BSA Commercial Items, ADA references\n"
           "- **Procurement context implications**: DIBBS/Navy vs. standard federal vs. COTS considerations\n"
           "- **Processing efficiency**: False positive filtering effectiveness and analysis quality\n"
           "- **Actionable recommendations**: Specific steps for improvement or maintenance\n\n"
           
           "**TASK**: Generate 5-7 distinct, actionable key findings. Each finding should:\n"
           "- Focus on significant compliance patterns, gaps, or strengths\n"
           "- Include specific ICT types and accessibility requirements identified\n"
           "- Provide actionable insights for procurement improvement\n"
           "- Consider quality metrics and false positive patterns\n"
           "- Address vendor responsibilities and contract language needs\n\n"
       )
       
       # Enhanced status-specific guidance
       if overall_compliance_status == "N/A":
           prompt += (
               "**FOCUS AREAS** (Not Applicable Status):\n"
               "- Explain why Section 508 does not apply (specific reasons)\n"
               "- Identify the nature of procurement (Navy parts, non-IT services, etc.)\n"
               "- Confirm no remediation needed but note any alternative accessibility considerations\n"
               "- Address any false positive patterns that led to initial confusion\n\n"
           )
       elif overall_compliance_status == "COMPLIANT":
           prompt += (
               "**FOCUS AREAS** (Compliant Status):\n"
               "- Highlight specific strengths in accessibility language and requirements\n"
               "- Identify properly addressed ICT components and standards\n"
               "- Note best practices for maintaining compliance in future procurements\n"
               "- Address COTS product handling and vendor responsibility clarity\n\n"
           )
       else:  # NON-COMPLIANT or PARTIALLY COMPLIANT
           prompt += (
               "**FOCUS AREAS** (Non-Compliant/Partially Compliant):\n"
               "- Identify specific compliance gaps and missing accessibility language\n"
               "- Highlight ICT components needing better accessibility requirements\n"
               "- Recommend specific remediation actions and contract language improvements\n"
               "- Suggest leveraging alternative accessibility regulations where appropriate\n"
               "- Address COTS vendor responsibilities and testing requirements\n\n"
           )
       
       prompt += (
           "**OUTPUT FORMAT**: Return ONLY bullet points, one per line, starting with asterisk (*).\n"
           "Focus on actionable insights rather than generic observations.\n\n"
           "**FILE SUMMARIES**:\n" + summaries_text
       )

       response_dict = self._invoke_model(
           model_id_or_arn=model_id, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
           top_p=top_p, top_k=top_k, is_json_output=False
       )
       
       content = response_dict.get("text_response", "")
       if not content or "error" in response_dict:
           logger.error(f"Enhanced key findings generation failed for {model_id}. Error: {response_dict.get('error', 'Unknown')}")
           return ["* Unable to generate enhanced key findings due to API error."]

       # Enhanced bullet point parsing
       bullet_points = []
       for line in content.strip().split('\n'):
           line = line.strip()
           if line.startswith('*'):
               bullet_points.append(line[1:].strip())
           elif line and bullet_points:
               # Handle multi-line bullet points more carefully
               if len(line) > 10 and not line.startswith('-'):  # Likely continuation
                   bullet_points[-1] += " " + line
           elif line and len(line) > 10:  # Standalone line that should be a bullet
               bullet_points.append(line)

       if not bullet_points:
           logger.warning(f"Could not parse enhanced bullet points from {model_id} response")
           return [line.strip() for line in content.strip().split('\n') if line.strip()] or ["* Enhanced analysis yielded no specific findings."]

       logger.info(f"Generated {len(bullet_points)} enhanced key findings using {model_id}")
       return bullet_points

    def generate_solicitation_summary_analysis(
    self,
    individual_file_analyses: List[Dict[str, Any]], 
    solicitation_id: str,
    model_id: str,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None
) -> Dict[str, Any]:
        """
        AI-powered solicitation-level summary analysis with accurate factual input.
        FIXED: Feeds AI the correct aggregated facts instead of asking it to re-analyze.
        """
        logger.info(f"Generating AI solicitation summary for {solicitation_id} with {len(individual_file_analyses)} files")
        
        if not individual_file_analyses:
            return self._default_solicitation_summary_response(solicitation_id)
        
        # ✅ CALCULATE ACCURATE FACTS FIRST (same as main.py fix)
        any_applicable = any(f.get('is_508_applicable', False) for f in individual_file_analyses)
        any_compliant = any(f.get('is_compliant', False) for f in individual_file_analyses)
        any_hardware = any(f.get('hardware_component') == 'Yes' for f in individual_file_analyses)
        any_software = any(f.get('software_component') == 'Yes' for f in individual_file_analyses)
        any_cots = any(f.get('is_cots_product', False) for f in individual_file_analyses)
        any_explicit_mention = any(f.get('has_explicit_508_mention', False) for f in individual_file_analyses)
        
        # Calculate accurate statistics
        unique_files = len(set(f.get('file_name', '') for f in individual_file_analyses if f.get('file_name')))
        total_matches = sum(f.get('matches_found', 0) for f in individual_file_analyses)
        applicable_files = [f for f in individual_file_analyses if f.get('is_508_applicable', False)]
        compliant_files = [f for f in applicable_files if f.get('is_compliant', False)]
        
        # Aggregate ICT types from actual file analysis
        all_ict_types = set()
        for analysis in individual_file_analyses:
            ict_analysis = analysis.get("ict_analysis", {})
            ict_types = ict_analysis.get("ict_types", {})
            for ict_type, is_applicable in ict_types.items():
                if is_applicable:
                    all_ict_types.add(ict_type)
        
        # Website source analysis
        website_sources = [f.get("website_source", "Unknown") for f in individual_file_analyses]
        primary_source = max(set(website_sources), key=website_sources.count) if website_sources else "Unknown"
        
        # Alternative regulations
        all_alt_regs = set()
        for analysis in individual_file_analyses:
            alt_regs = analysis.get('alternative_accessibility_regs', [])
            if isinstance(alt_regs, list):
                all_alt_regs.update(alt_regs)
            elif isinstance(alt_regs, str) and alt_regs:
                all_alt_regs.update([alt_regs])
        
        # Prepare individual file summaries for context (but facts are pre-determined)
        file_summaries = []
        for i, analysis in enumerate(individual_file_analyses, 1):
            summary = (
                f"FILE {i}: {analysis.get('file_name', 'Unknown')} | "
                f"508 Applicable: {analysis.get('is_508_applicable', False)} | "
                f"Compliant: {analysis.get('is_compliant', False)} | "
                f"Matches: {analysis.get('matches_found', 0)} | "
                f"Hardware: {analysis.get('hardware_component', 'No')} | "
                f"Software: {analysis.get('software_component', 'No')} | "
                f"COTS: {analysis.get('is_cots_product', False)} | "
                f"Explanation: {analysis.get('applicability_explanation', 'None')[:100]}..."
            )
            file_summaries.append(summary)

        prompt = f"""
    You are a Section 508 compliance expert providing solicitation-level insights based on COMPLETED file analysis.

    **FINAL FACTUAL DETERMINATIONS** (DO NOT re-analyze these - they are already determined):
    ✅ Solicitation 508 Applicable: {any_applicable} (Business Rule: ANY file applicable = solicitation applicable)
    ✅ Solicitation 508 Compliant: {any_compliant} (Business Rule: ANY applicable file compliant = solicitation compliant)
    ✅ Hardware Components Present: {any_hardware} (Aggregated from file-level analysis)
    ✅ Software Components Present: {any_software} (Aggregated from file-level analysis)
    ✅ COTS Products Present: {any_cots} (Aggregated from file-level analysis)
    ✅ Explicit Section 508 Mentions: {any_explicit_mention} (Aggregated from file-level analysis)
    ✅ Total Unique Files: {unique_files}
    ✅ Total Section 508 Matches: {total_matches}
    ✅ Files Applicable: {len(applicable_files)} out of {unique_files}
    ✅ Applicable Files Compliant: {len(compliant_files)} out of {len(applicable_files)}
    ✅ Primary Website Source: {primary_source}
    ✅ ICT Types Found: {', '.join(sorted(all_ict_types)) if all_ict_types else 'None'}
    ✅ Alternative Accessibility Regulations: {', '.join(sorted(all_alt_regs)) if all_alt_regs else 'None'}

    **INDIVIDUAL FILE ANALYSIS RESULTS** ({unique_files} files analyzed):
    {chr(10).join(file_summaries)}

    **YOUR TASK - SOLICITATION-LEVEL INSIGHTS ONLY**:
    Do NOT re-determine hardware/software/COTS presence - those facts are final.
    Do NOT re-analyze individual ICT applicability - that analysis is complete.

    FOCUS ON providing solicitation-wide insights:

    1. **Procurement Analysis**: What type of procurement is this overall? (use the factual determinations above)
    2. **Risk Assessment**: What are the Section 508 compliance risks given these facts?
    3. **Consistency Analysis**: Are there conflicts between individual file determinations? How should they be resolved?
    4. **Strategic Recommendations**: What should procurement officers do given these results?
    5. **Vendor Guidance**: What vendor responsibilities should be emphasized?

    **OUTPUT FORMAT**: Return ONLY this JSON:

    {{
        "procurement_type": "Brief description based on factual components above",
        "procurement_complexity": "Simple/Medium/Complex based on conflicts and component mix", 
        "conflicts_detected": {len(set(f.get('is_508_applicable', False) for f in individual_file_analyses)) > 1},
        "conflict_resolution_summary": "How to handle conflicts between files (if any)",
        "solicitation_explanation": "2-3 sentence summary explaining the solicitation-wide 508 status based on the facts above",
        "key_findings": ["Finding 1 based on facts", "Finding 2 based on facts", "Finding 3 based on facts"],
        "priority_recommendations": ["Action 1 for procurement officers", "Action 2 for procurement officers", "Action 3 for procurement officers"],
        "vendor_responsibilities": ["Vendor responsibility 1", "Vendor responsibility 2"],
        "file_consistency_assessment": "Assessment of how consistent the file analyses are",
        "overall_risk_level": "Low/Medium/High based on complexity and compliance gaps",
        "recommended_actions": ["Immediate action 1", "Immediate action 2"]
    }}

    Remember: You are providing INSIGHTS and RECOMMENDATIONS based on completed analysis, not re-determining component presence or ICT applicability.
    """

        response = self._invoke_model(
            model_id_or_arn=model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            is_json_output=True,
        )

        if "error" in response or not isinstance(response, dict):
            logger.warning(f"AI solicitation summary failed for {solicitation_id}. Error: {response.get('error', 'Invalid response')}")
            return self._default_solicitation_summary_response(solicitation_id)

        # ✅ RETURN AI INSIGHTS but preserve factual determinations
        response.update({
            "solicitation_id": solicitation_id,
            # FACTUAL DATA (not from AI, from your analysis):
            "total_files_analyzed": unique_files,
            "individual_applicable_count": len(applicable_files),
            "individual_compliant_count": len(compliant_files),
            "total_matches_found": total_matches,
            "explicit_mentions_count": sum(1 for f in individual_file_analyses if f.get('has_explicit_508_mention', False)),
            "website_source": primary_source,
            "primary_ict_types": list(sorted(all_ict_types)) if all_ict_types else [],
            "has_cots_products": any_cots,
            "explicit_508_coverage": any_explicit_mention,
            
            # METADATA:
            "analysis_timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "analysis_version": "2.0_AI_solicitation_summary_with_accurate_facts"
        })

        logger.info(f"✅ AI solicitation summary completed for {solicitation_id}: "
                f"Procurement type: {response.get('procurement_type', 'Unknown')}, "
                f"Risk level: {response.get('overall_risk_level', 'Unknown')}")

        return response

    def _default_solicitation_summary_response(self, solicitation_id: str) -> Dict[str, Any]:
        """Default response for solicitation summary when AI analysis fails."""
        logger.warning(f"Returning default solicitation summary for {solicitation_id}")
        return {
            "solicitation_id": solicitation_id,
            "solicitation_applicable": False,
            "solicitation_compliant": False,
            "conflicts_detected": True,
            "conflict_resolution_summary": "AI analysis failed - manual review required",
            "procurement_type": "Unknown",
            "procurement_complexity": "Unknown",
            "primary_ict_types": [],
            "website_source": "Unknown",
            "has_cots_products": False,
            "explicit_508_coverage": False,
            "solicitation_explanation": "AI solicitation analysis failed due to API error. Manual review required.",
            "key_findings": ["AI analysis unavailable - manual assessment needed"],
            "priority_recommendations": ["Conduct manual Section 508 review of entire solicitation"],
            "vendor_responsibilities": ["Standard Section 508 compliance obligations"],
            "file_consistency_assessment": "Unable to assess due to AI error",
            "overall_risk_level": "Unknown",
            "recommended_actions": ["Manual expert review required"],
            "total_files_analyzed": 0,
            "analysis_version": "2.0_AI_solicitation_summary_ERROR",
            "error": "Failed to generate AI solicitation summary"
        }

   # === ENHANCED DEFAULT RESPONSES ===

    def _default_applicability_response(self) -> Dict[str, Any]:
       """Enhanced default applicability response with additional fields."""
       logger.warning("Returning enhanced default applicability response due to API error.")
       return {
           "is_508_applicable": True, 
           "confidence_score": 1,
           "key_eit_indicators": [],
           "applicability_explanation": "Enhanced default response: Applicability assessment failed due to API error.",
           "accessibility_considerations": "Manual review required.",
           "is_physical_only": False, 
           "has_explicit_508_mention": False,
           "alternative_accessibility_regs": [],
           "is_cots_product": False,
           "website_source_indicators": [],
           "false_positive_flags": [],
           "procurement_context": "Unknown",
           "ict_complexity": "Unknown",
           "error": "Failed in enhanced assess_508_applicability"
       }
    
    def _default_validation_response(self) -> Dict[str, Any]:
        """Default validation response for error handling."""
        logger.warning("Returning default validation response due to API error.")
        return {
            "is_meaningful_match": False,
            "reasoning": "Validation failed due to an API or parsing error.",
            "error": "Failed in validate_match_explanation"
        }
   
    def _default_compliance_response(self) -> Dict[str, Any]:
       """Enhanced default compliance response with additional fields."""
       logger.warning("Returning enhanced default compliance response due to API error.")
       return {
           "is_discussing_508": False,
           "compliance_explanation": "Enhanced default response: Compliance analysis failed due to API error.",
           "match_strength": 0, 
           "specific_requirements": [], 
           "has_explicit_mention": False,
           "alternative_regs_found": [],
           "false_positive_indicators": [],
           "procurement_context": "Unknown",
           "is_cots_related": False,
           "vendor_responsibilities": [],
           "accessibility_standards_mentioned": [],
           "recommended_actions": "Manual review required.",
           "quality_indicators": ["unknown"],
           "error": "Failed in enhanced analyze_508_compliance"
       }
   
    def _default_ict_response(self) -> Dict[str, Any]:
       """Enhanced default ICT response with additional fields."""
       logger.warning("Returning enhanced default ICT response due to API error.")
       return {
           "ict_types": {t: False for t in ICT_TYPES}, 
           "ict_confidence_scores": {t: 0.0 for t in ICT_TYPES},
           "exemptions": {e: False for e in EXEMPTIONS},
           "explanation": "Enhanced default response: ICT type analysis failed due to API error.",
           "procurement_context": "Unknown",
           "is_likely_non_ict": False,
           "ict_complexity": "Unknown",
           "accessibility_risk_level": "Unknown",
           "false_trigger_detected": False,
           "false_trigger_types": [],
           "cots_indicators": [],
           "hardware_components": [],
           "software_components": [],
           "user_interface_requirements": [],
           "navy_parts_indicators": False,
           "recommended_508_applicability": False,
           "error": "Failed in enhanced analyze_ict_types"
       }
   
    def _default_recommendations(self) -> List[str]:
       """Enhanced default recommendations."""
       logger.warning("Returning enhanced default recommendations due to API error.")
       return ["Enhanced recommendation generation failed due to API error. Manual expert review required for Section 508 compliance assessment."]

    def _assess_explanation_quality(self, explanation: str) -> Dict[str, Any]:
       """
       NEW: Internal method to assess explanation quality using predefined patterns.
       """
       explanation_lower = explanation.lower()
       
       # Check for high-quality indicators
       high_quality_count = sum(1 for indicator in EXPLANATION_QUALITY_INDICATORS['high_quality'] 
                               if indicator in explanation_lower)
       
       # Check for medium-quality indicators
       medium_quality_count = sum(1 for indicator in EXPLANATION_QUALITY_INDICATORS['medium_quality'] 
                                 if indicator in explanation_lower)
       
       # Check for low-quality indicators
       low_quality_count = sum(1 for indicator in EXPLANATION_QUALITY_INDICATORS['low_quality'] 
                              if indicator in explanation_lower)
       
       # Determine quality score and category
       if high_quality_count >= 2:
           quality_score = 0.9
           quality_category = "detailed"
       elif high_quality_count >= 1 or medium_quality_count >= 3:
           quality_score = 0.7
           quality_category = "good"
       elif medium_quality_count >= 1 or low_quality_count >= 2:
           quality_score = 0.5
           quality_category = "basic"
       else:
           quality_score = 0.3
           quality_category = "minimal"
       
       # Additional quality factors
       length_factor = min(len(explanation) / 100, 1.0)  # Normalize to 100 chars
       specificity_factor = 1.0 if any(term in explanation_lower for term in ['wcag', 'section 508', 'accessibility', 'comply']) else 0.5
       
       final_score = quality_score * 0.7 + length_factor * 0.2 + specificity_factor * 0.1
       
       return {
           "quality_score": round(final_score, 2),
           "quality_category": quality_category,
           "high_quality_indicators": high_quality_count,
           "medium_quality_indicators": medium_quality_count,
           "explanation_length": len(explanation),
           "has_specific_standards": specificity_factor > 0.5
       }


# Example usage and testing
if __name__ == '__main__':
   logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')
   logger.info("Starting Enhanced BedrockClient test with advanced Section 508 analysis...")
   
   try:
       # Configuration for enhanced testing
       test_region = "us-east-2"
       test_profile_arn = "arn:aws:bedrock:us-east-2:637423570632:inference-profile/us.anthropic.claude-3-5-sonnet-20240620-v1:0"
       
       logger.info(f"Testing Enhanced BedrockClient with model: {test_profile_arn}")
       client = BedrockClient(region_name=test_region)

       # Test 1: Enhanced applicability assessment
       logger.info("\n=== Testing Enhanced 508 Applicability Assessment ===")
       sample_doc_text = (
           "This Request for Proposal (RFP) seeks a vendor to develop a new internal web portal "
           "using React and Node.js. The portal must be accessible to all employees, including "
           "those using screen readers and keyboard navigation. It should comply with WCAG 2.1 AA "
           "standards and Section 508 requirements. Vendors must provide accessibility conformance "
           "reports and support assistive technology testing."
       )
       
       enhanced_applicability = client.assess_508_applicability(sample_doc_text, model_id=test_profile_arn)
       logger.info(f"Enhanced Applicability Result: {json.dumps(enhanced_applicability, indent=2)}")
       
       # Test 2: Enhanced compliance analysis
       logger.info("\n=== Testing Enhanced 508 Compliance Analysis ===")
       standards_text = (
           "Section E205.4 requires that when ICT is a web page, it shall conform to the "
           "WCAG 2.0 Level AA Success Criteria and Conformance Requirements."
       )
       
       enhanced_compliance = client.analyze_508_compliance(
           sample_doc_text, standards_text, model_id=test_profile_arn
       )
       logger.info(f"Enhanced Compliance Result: {json.dumps(enhanced_compliance, indent=2)}")
       
       # Test 3: Enhanced ICT analysis
       logger.info("\n=== Testing Enhanced ICT Type Analysis ===")
       enhanced_ict = client.analyze_ict_types(sample_doc_text, model_id=test_profile_arn)
       logger.info(f"Enhanced ICT Result: {json.dumps(enhanced_ict, indent=2)}")
       
       # Test 4: Enhanced explanation generation
       logger.info("\n=== Testing Enhanced Explanation Generation ===")
       chunk_text = "The web portal must comply with WCAG 2.1 AA standards for accessibility."
       standard_text = "E205.4 Web pages shall conform to WCAG 2.0 Level AA Success Criteria."
       
       enhanced_explanation = client.explain_matched_section(
           chunk_text, standard_text, model_id=test_profile_arn
       )
       logger.info(f"Enhanced Explanation: {enhanced_explanation}")
       
       # Test 5: Match meaningfulness assessment
       logger.info("\n=== Testing Match Meaningfulness Assessment ===")
       meaningfulness = client.assess_match_meaningfulness(
           chunk_text, standard_text, 0.35, model_id=test_profile_arn
       )
       logger.info(f"Match Meaningfulness: {json.dumps(meaningfulness, indent=2)}")
       
       # Test 6: Compliance requirement categorization
       logger.info("\n=== Testing Compliance Requirement Categorization ===")
       categorization = client.categorize_compliance_requirement(
           sample_doc_text, model_id=test_profile_arn
       )
       logger.info(f"Requirement Categorization: {json.dumps(categorization, indent=2)}")
       
       # Test 7: Enhanced recommendations
       logger.info("\n=== Testing Enhanced Recommendations ===")
       recommendation_input = {
           "ict_types": ["ICT Services", "Software"],
           "is_compliant": True,
           "match_count": 3,
           "has_explicit_mention": True,
           "alternative_regs_found": [],
           "is_cots_related": False,
           "procurement_context": "SAM",
           "average_quality": 0.85,
           "high_quality_matches": 2,
           "false_positives_detected": False
       }
       
       enhanced_recommendations = client.generate_recommendations(
           recommendation_input, model_id=test_profile_arn
       )
       logger.info(f"Enhanced Recommendations: {enhanced_recommendations}")
       
       # Test 8: Enhanced key findings
       logger.info("\n=== Testing Enhanced Key Findings ===")
       file_summaries = [
           "Web portal development with explicit WCAG 2.1 AA requirements and Section 508 compliance mandates.",
           "Vendor responsibilities clearly defined for accessibility testing and conformance reporting.",
           "High-quality accessibility language with specific standards and evaluation criteria."
       ]
       
       enhanced_findings = client.generate_key_findings(
           file_summaries, "COMPLIANT", model_id=test_profile_arn
       )
       logger.info(f"Enhanced Key Findings: {enhanced_findings}")
       
       # Test 9: Enhanced overall summary
       logger.info("\n=== Testing Enhanced Overall Summary ===")
       enhanced_summary = client.generate_overall_summary(
           file_summaries, "COMPLIANT", model_id=test_profile_arn
       )
       logger.info(f"Enhanced Summary: {json.dumps(enhanced_summary, indent=2)}")
       
       logger.info("\n=== Enhanced BedrockClient Testing Complete ===")
       logger.info("All enhanced features tested successfully!")
       
   except Exception as e:
       logger.error(f"Enhanced BedrockClient testing failed: {e}", exc_info=True)
       logger.error("Ensure AWS credentials, Bedrock model access, and region configuration are correct.")