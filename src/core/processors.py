#!/usr/bin/env python3
"""
Enhanced Processing functions for Section 508 Compliance Analyzer.

ENHANCED: Updated with improved compliance detection, false positive filtering,
COTS product handling, website source awareness, and alternative regulation support.

Key improvements:
- Enhanced compliance logic with alternative accessibility regulations
- False positive filtering (Kaspersky clauses, etc.)
- Website source detection and context-aware processing
- COTS product identification and special handling
- Improved audit trail with detailed match information
- Integration with enhanced vector matching
- Comprehensive CSV export with 70+ fields
"""

import os
import re
import csv
import json
import time
import logging
import traceback
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Import from other modules
from src.core.file_utils import load_document_text, get_file_metadata

# Enhanced vector matching imports
try:
    from src.core.vector_matching import (
        analyze_508_mentions, 
        extract_key_standards,
        generate_match_summary_stats,
        calculate_overall_compliance_score
    )
except ImportError:
    logging.error("Failed to import from enhanced vector_matching.py. Ensure the file exists and is in the Python path.")
    def analyze_508_mentions(text: str, db: Any, chunks: List[str], client_instance: Any, model_id: str, **kwargs) -> Dict[str, Any]:
        logging.warning("Using dummy analyze_508_mentions due to import error.")
        return {"matches_found": 0, "matches": [], "match_strength": "Low", "total_chunks": 0, "explicit_mentions": 0, "processing_stats": {}}
    def extract_key_standards(matches_list: List[Dict[str, Any]]) -> List[str]:
        logging.warning("Using dummy extract_key_standards due to import error.")
        return []
    def generate_match_summary_stats(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        return {"total_matches": 0}
    def calculate_overall_compliance_score(matches: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"overall_score": 0.0, "confidence": "low", "assessment": "no_matches"}
    
try:
    from rag_data_writer import create_rag_data_writer
    RAG_DATABASE_AVAILABLE = True
except ImportError:
    RAG_DATABASE_AVAILABLE = False
    
# ── PDF report helpers ───────────────────────────────────────────
try:
    from report_generator import (  # noqa: F401
        generate_individual_pdf_report,
        generate_consolidated_pdf_report,   # <-- or whatever the real name is
    )
    REPORTS_OK = True
except ImportError:
    REPORTS_OK = False
    logging.warning(
        "report_generator.py not found – PDF generation disabled. "
        "Use --no-report to silence this warning."
    )

    # no-op fall-backs so calls won't break
    def generate_individual_pdf_report(*_a, **_kw):
        return False
    def generate_consolidated_pdf_report(*_a, **_kw):
        return False

try:
    from src.core.bedrock_client import BedrockClient
except ImportError:
     logging.error("Failed to import BedrockClient. Ensure bedrock_client.py exists and is accessible.")
     class BedrockClient:
         def __init__(self, *args: Any, **kwargs: Any) -> None: pass
         def __getattr__(self, name: str) -> Any: return lambda *args, **kwargs: {"error": f"BedrockClient not loaded: cannot call {name}"}
         def _default_applicability_response(self) -> Dict[str, Any]: return {"error": "BedrockClient not loaded"}
         def _default_compliance_response(self) -> Dict[str, Any]: return {"error": "BedrockClient not loaded"}
         def _default_ict_response(self) -> Dict[str, Any]: return {"error": "BedrockClient not loaded"}
         def _default_recommendations(self) -> List[str]: return ["BedrockClient not loaded"]

# Configure logging
logger = logging.getLogger(__name__)

# Store the last batch of file analyses for database storage
_last_file_analyses: List[Dict[str, Any]] = []

# --- MODEL ID CONFIGURATION ---
SONNET_35_PROFILE_ARN = "arn:aws:bedrock:us-east-2:637423570632:inference-profile/us.anthropic.claude-3-5-sonnet-20240620-v1:0"
# Add this near the other model constants in processors.py
DEFAULT_VALIDATION_MODEL_ID = "arn:aws:bedrock:us-east-2:637423570632:inference-profile/us.anthropic.claude-3-5-sonnet-20240620-v1:0"
DEFAULT_APPLICABILITY_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_ICT_ANALYSIS_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_COMPLIANCE_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_RECOMMENDATION_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_SUMMARY_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_KEY_FINDINGS_MODEL_ID = SONNET_35_PROFILE_ARN
DEFAULT_EXPLANATION_MODEL_ID = SONNET_35_PROFILE_ARN

# Enhanced compliance patterns and detection
ALTERNATIVE_ACCESSIBILITY_REGS = [
    r"FAR\s*852-239-75",
    r"BSA\s*Commercial\s*Items.*Rev.*22.*Sep.*2022",
    r"federal\s+accessibility\s+requirements",
    r"applicable\s+federal.*laws.*accessibility",
    r"executive\s+orders.*accessibility"
]

FALSE_POSITIVE_PATTERNS = [
    r"52\.204-19.*[Kk]aspersky",
    r"prohibition\s+on\s+contracting.*[Kk]aspersky",
    r"hardware.*software.*[Kk]aspersky",
    r"[Kk]aspersky\s+[Ll]ab"
]

WEBSITE_INDICATORS = {
    'DIBBS': [
        r"Standard\s*Form\s*18",
        r"GSA-FAR\s*48\s*CFR\s*53-215-1a",
        r"dibbs\.mil"
    ],
    'NECO': [
        r"Exception\s*to\s*Standard\s*Form\s*18",
        r"Rev\.\s*10-83",
        r"neco\.navy\.mil"
    ],
    'SAM': [
        r"sam\.gov",
        r"System\s*for\s*Award\s*Management"
    ],
    'PIEE': [
        r"piee\.eb\.mil"
    ],
    'FedConnect': [
        r"fedconnect\.net"
    ]
}

COTS_INDICATORS = [
    r"commercial\s*off[- ]the[- ]shelf",
    r"COTS\s*product",
    r"commercially\s*available",
    r"standard\s*commercial\s*item",
    r"existing\s*commercial\s*product"
]

NAVY_PARTS_INDICATORS = [
    r"gauge",
    r"display\s*unit",
    r"sensor",
    r"component",
    r"spare\s*part",
    r"replacement\s*part",
    r"Navy\s*stock\s*number",
    r"NSN",
    r"part\s*number"
]

def get_last_file_analyses() -> List[Dict[str, Any]]:
    global _last_file_analyses
    return _last_file_analyses

def detect_website_source(file_path: str, document_text: str) -> str:
    """
    Detect the likely website source of the document based on content and path.
    
    Args:
        file_path: Path to the document file
        document_text: Content of the document
        
    Returns:
        str: Detected website source (DIBBS, NECO, SAM, PIEE, FedConnect, or Unknown)
    """
    text_lower = document_text.lower()
    
    # Check path for indicators
    path_lower = file_path.lower()
    if 'dibbs' in path_lower:
        return 'DIBBS'
    elif 'neco' in path_lower:
        return 'NECO'
    elif 'sam' in path_lower:
        return 'SAM'
    
    # Check content for website indicators
    for website, patterns in WEBSITE_INDICATORS.items():
        for pattern in patterns:
            if re.search(pattern, document_text, re.IGNORECASE):
                logger.debug(f"Detected {website} source via pattern: {pattern}")
                return website
    
    return 'Unknown'

def is_cots_product(document_text: str) -> bool:
    """
    Identify if the document relates to a COTS (Commercial Off-The-Shelf) product.
    
    Args:
        document_text: Content of the document
        
    Returns:
        bool: True if COTS product indicators found
    """
    for pattern in COTS_INDICATORS:
        if re.search(pattern, document_text, re.IGNORECASE):
            logger.debug(f"COTS product detected via pattern: {pattern}")
            return True
    return False

def check_alternative_accessibility_regs(text: str) -> List[str]:
    """
    Find alternative accessibility regulations in the document.
    
    Args:
        text: Document content to search
        
    Returns:
        List[str]: List of alternative accessibility regulations found
    """
    found_regs = []
    for pattern in ALTERNATIVE_ACCESSIBILITY_REGS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            found_regs.extend(matches)
            logger.debug(f"Alternative accessibility regulation found: {matches[0]}")
    
    return list(set(found_regs))  # Remove duplicates

def filter_false_positive_triggers(text: str) -> Tuple[str, List[str]]:
    """
    Filter out false positive triggers and return cleaned text with list of removed items.
    
    Args:
        text: Original document text
        
    Returns:
        Tuple[str, List[str]]: (filtered_text, list_of_false_positives_found)
    """
    false_positives_found = []
    filtered_text = text
    
    for pattern in FALSE_POSITIVE_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            false_positives_found.extend(matches)
            # Replace the false positive pattern with a neutral phrase
            filtered_text = re.sub(pattern, "[FILTERED: Non-accessibility clause]", filtered_text, flags=re.IGNORECASE)
            logger.debug(f"Filtered false positive: {matches[0]}")
    
    return filtered_text, false_positives_found

def is_likely_navy_parts(document_text: str, website_source: str) -> bool:
    """
    Determine if this is likely a Navy parts/components procurement vs. IT system.
    
    Args:
        document_text: Content of the document
        website_source: Detected website source
        
    Returns:
        bool: True if likely Navy parts/components
    """
    if website_source == 'DIBBS':
        # DIBBS is primarily Navy parts
        for pattern in NAVY_PARTS_INDICATORS:
            if re.search(pattern, document_text, re.IGNORECASE):
                logger.debug(f"Navy parts indicator found: {pattern}")
                return True
        # If DIBBS but no clear IT indicators, assume parts
        it_indicators = ['software', 'website', 'portal', 'system', 'application', 'interface']
        it_count = sum(1 for indicator in it_indicators if indicator in document_text.lower())
        return it_count < 2  # Few IT indicators suggests parts
    
    return False

def determine_compliance_with_conflict_resolution(
    file_analysis: Dict[str, Any],
    matches: List[Dict[str, Any]],
    compliance_details: Dict[str, Any]
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Enhanced compliance determination that prioritizes LLM-validated meaningful matches.
    
    Returns:
        Tuple[bool, str, Dict]: (is_compliant, explanation, updated_compliance_details)
    """
    # Count LLM-validated meaningful matches
    meaningful_matches = [m for m in matches if m.get("is_meaningful_match", False)]
    has_explicit_508_mention = compliance_details.get("has_explicit_508_mention", False)
    has_alternative_regs = compliance_details.get("has_alternative_regs", False)
    is_cots = compliance_details.get("is_cots_product", False)
    
    # Check if file is even applicable
    is_508_applicable = file_analysis.get("is_508_applicable", False)
    if not is_508_applicable:
        return False, "Not applicable - No Electronic Information Technology (EIT) requirements identified", compliance_details
    
    # PRIORITY 1: Explicit Section 508 mentions
    if has_explicit_508_mention:
        return True, "Compliant - Explicit Section 508 accessibility requirements mentioned", compliance_details
    
    # PRIORITY 2: Alternative accessibility regulations
    if has_alternative_regs:
        alt_regs = compliance_details.get("alternative_regs_found", [])
        alt_reg_list = ", ".join(set(alt_regs))
        return True, f"Compliant - Alternative accessibility regulations found: {alt_reg_list}", compliance_details
    
    # PRIORITY 3: LLM-validated meaningful matches (THIS IS THE KEY FIX)
    if len(meaningful_matches) >= 2:
        # Multiple meaningful matches = compliant
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "multiple_meaningful_matches_override"
        return True, "Compliant - Multiple LLM-validated accessibility requirements found", compliance_details
    
    elif len(meaningful_matches) == 1:
        # Single meaningful match - check quality
        match = meaningful_matches[0]
        match_quality = match.get("match_quality_score", 0)
        has_compliance_language = match.get("compliance_language_detected", False)
        has_explicit_mention = match.get("explicit_accessibility_mention", False)
        
        if match_quality >= 0.7 or has_compliance_language or has_explicit_mention:
            compliance_details["compliance_conflict_detected"] = True
            compliance_details["compliance_resolution_method"] = "single_high_quality_meaningful_match"
            return True, "Compliant - High-quality LLM-validated accessibility requirement identified", compliance_details
        else:
            # Low quality meaningful match
            return False, "Non-compliant - Single meaningful match but insufficient quality/specificity", compliance_details
    
    # PRIORITY 4: COTS product special handling
    if is_cots:
        matches_found = len(matches)
        if matches_found > 0:
            return True, "Compliant - COTS product with some accessibility considerations addressed", compliance_details
        else:
            return False, "Non-compliant - COTS product lacks accessibility requirements or vendor responsibility statements", compliance_details
    
    # PRIORITY 5: High-quality non-meaningful matches (fallback)
    high_quality_matches = [m for m in matches if m.get("match_quality_score", 0) >= 0.8]
    if len(high_quality_matches) >= 2:
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "high_quality_matches_fallback"
        return True, "Compliant - Multiple high-quality accessibility matches found (recommend manual validation)", compliance_details
    
    # DEFAULT: Non-compliant
    return False, "Non-compliant - Insufficient or missing accessibility requirements for EIT procurement", compliance_details


def enhance_compliance_determination(
    applicability_result: Dict[str, Any],
    compliance_analysis: Dict[str, Any],
    ict_analysis: Dict[str, Any],
    mention_analysis: Dict[str, Any],
    website_source: str,
    is_cots: bool,
    alternative_regs: List[str],
    false_positives: List[str]
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Enhanced compliance determination logic with FULL conflict resolution that allows
    files to be compliant even if they're not applicable (due to good compliance language).
    
    Returns:
        Tuple[bool, str, Dict[str, Any]]: (is_compliant, explanation, compliance_details)
    """
    import logging
    logger = logging.getLogger(__name__)
    
    # Extract key indicators
    is_508_applicable = applicability_result.get("is_508_applicable", False)
    has_explicit_508_mention = (
        applicability_result.get("has_explicit_508_mention", False) or
        compliance_analysis.get("has_explicit_mention", False) or
        mention_analysis.get("explicit_mentions", 0) > 0
    )
    
    has_alternative_regs = len(alternative_regs) > 0 or len(compliance_analysis.get("alternative_regs_found", [])) > 0
    
    matches_found = mention_analysis.get("matches_found", 0)
    is_discussing_508 = compliance_analysis.get("is_discussing_508", False)
    match_strength_val = compliance_analysis.get("match_strength", "0")
    
    processing_stats = mention_analysis.get("processing_stats", {})
    avg_match_quality = processing_stats.get("average_match_quality", 0)
    high_quality_matches = processing_stats.get("high_quality_matches_count", 0)
    
    # ENHANCED: Detailed analysis of meaningful matches
    matches = mention_analysis.get("matches", [])
    meaningful_matches = [m for m in matches if m.get("is_meaningful_match", False)]
    has_validated_meaningful_match = len(meaningful_matches) > 0
    
    # Count different types of matches for better decision making
    high_quality_meaningful_matches = [
        m for m in meaningful_matches 
        if m.get("match_quality_score", 0) >= 0.7
    ]
    
    explicit_accessibility_matches = [
        m for m in matches 
        if m.get("explicit_accessibility_mention", False)
    ]
    
    compliance_language_matches = [
        m for m in matches 
        if m.get("compliance_language_detected", False)
    ]

    try:
        llm_match_strength = int(float(match_strength_val))
    except (ValueError, TypeError):
        llm_match_strength = 0
    
    # ENHANCED: Detailed compliance details for tracking
    compliance_details = {
        "has_explicit_508_mention": has_explicit_508_mention,
        "has_alternative_regs": has_alternative_regs,
        "alternative_regs_found": alternative_regs + compliance_analysis.get("alternative_regs_found", []),
        "is_cots_product": is_cots,
        "website_source": website_source,
        "false_positives_filtered": false_positives,
        "llm_match_strength": llm_match_strength,
        "vector_matches": matches_found,
        "is_discussing_accessibility": is_discussing_508,
        "average_match_quality": avg_match_quality,
        "high_quality_matches": high_quality_matches,
        "has_validated_meaningful_match": has_validated_meaningful_match,
        
        # NEW: Enhanced tracking for conflict resolution
        "meaningful_matches_count": len(meaningful_matches),
        "high_quality_meaningful_matches_count": len(high_quality_meaningful_matches),
        "explicit_accessibility_matches_count": len(explicit_accessibility_matches),
        "compliance_language_matches_count": len(compliance_language_matches),
        
        # Conflict resolution tracking
        "applicability_conflict_detected": False,
        "applicability_resolution_method": "original_assessment",
        "applicability_override_reason": "",
        "compliance_conflict_detected": False,
        "compliance_resolution_method": "standard_logic",
        "compliance_decision_reasoning": "",
        
        # Original values for reference
        "original_is_508_applicable": is_508_applicable,
        "original_applicability_explanation": applicability_result.get("applicability_explanation", "")
    }
    
    # PRE-STEP: APPLICABILITY CONFLICT RESOLUTION
    # Check if we should override the applicability decision based on meaningful matches
    original_applicable = is_508_applicable
    
    if not is_508_applicable and len(meaningful_matches) > 0:
        logger.info(f"APPLICABILITY CONFLICT DETECTED: File-level says not applicable but found {len(meaningful_matches)} meaningful matches")
        
        # Analyze the quality of meaningful matches
        high_quality_meaningful = [m for m in meaningful_matches if m.get("match_quality_score", 0) >= 0.6]
        explicit_accessibility_meaningful = [m for m in meaningful_matches if m.get("explicit_accessibility_mention", False)]
        detailed_reasoning_matches = [
            m for m in meaningful_matches 
            if len(m.get("llm_validation_reasoning", "")) > 100
        ]
        
        # Strong evidence for applicability override
        should_override = (
            len(high_quality_meaningful) > 0 or  # High-quality meaningful matches
            len(explicit_accessibility_meaningful) > 0 or  # Explicit accessibility mentions
            len(detailed_reasoning_matches) >= 2 or  # Multiple detailed reasoning
            (len(meaningful_matches) >= 2 and avg_match_quality >= 0.5)  # Multiple decent matches
        )
        
        if should_override:
            is_508_applicable = True  # OVERRIDE the applicability decision
            compliance_details["applicability_conflict_detected"] = True
            compliance_details["applicability_resolution_method"] = "meaningful_matches_override"
            compliance_details["applicability_override_reason"] = (
                f"Overridden due to {len(meaningful_matches)} LLM-validated meaningful matches. "
                f"Original assessment focused on document type but content contains actual Section 508 procurement requirements."
            )
            logger.info(f"APPLICABILITY OVERRIDDEN: Now treating as applicable due to meaningful matches")
        else:
            compliance_details["applicability_conflict_detected"] = True
            compliance_details["applicability_resolution_method"] = "meaningful_matches_insufficient"
            compliance_details["applicability_override_reason"] = (
                f"Meaningful matches found ({len(meaningful_matches)}) but insufficient quality "
                f"to override file-level assessment. Keeping original not applicable decision."
            )
            logger.info(f"APPLICABILITY CONFLICT: Meaningful matches found but insufficient to override")
    
    elif is_508_applicable and len(meaningful_matches) == 0:
        # Reverse conflict: file says applicable but no meaningful matches
        if matches_found == 0:
            logger.info(f"REVERSE APPLICABILITY CONFLICT: File says applicable but no matches found")
            compliance_details["applicability_conflict_detected"] = True
            compliance_details["applicability_resolution_method"] = "no_matches_detected"
            compliance_details["applicability_override_reason"] = "File-level assessment says applicable but vector matching found no supporting evidence"
        else:
            logger.info(f"File says applicable, found {matches_found} matches but none validated as meaningful by LLM")
            compliance_details["applicability_resolution_method"] = "matches_not_meaningful"
    
    # ============================================================
    # COMPLIANCE DETERMINATION - REGARDLESS OF APPLICABILITY
    # ============================================================
    
    # STEP 1: PRIORITY 1 - Explicit Section 508 mentions (highest priority)
    if has_explicit_508_mention:
        compliance_details["compliance_decision_reasoning"] = "Explicit Section 508 mention found in document"
        explanation = "Compliant - Explicit Section 508 accessibility requirements mentioned"
        return True, explanation, compliance_details
    
    # STEP 2: PRIORITY 2 - Alternative accessibility regulations
    if has_alternative_regs:
        compliance_details["compliance_decision_reasoning"] = "Alternative accessibility regulations identified"
        alt_reg_list = ", ".join(set(alternative_regs + compliance_analysis.get("alternative_regs_found", [])))
        explanation = f"Compliant - Alternative accessibility regulations found: {alt_reg_list}"
        return True, explanation, compliance_details
    
    # STEP 3: PRIORITY 3 - LLM-validated meaningful matches (WORKS REGARDLESS OF APPLICABILITY)
    if len(meaningful_matches) >= 2:
        # Multiple meaningful matches = strong evidence of compliance
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "multiple_meaningful_matches"
        compliance_details["compliance_decision_reasoning"] = (
            f"Found {len(meaningful_matches)} LLM-validated meaningful accessibility requirements. "
            f"Average match quality: {avg_match_quality:.2f}. "
            f"High-quality meaningful matches: {len(high_quality_meaningful_matches)}."
        )
        explanation = f"Compliant - Multiple LLM-validated accessibility requirements found ({len(meaningful_matches)} meaningful matches)"
        if not is_508_applicable:
            explanation += " [Note: File deemed not applicable but contains excellent compliance language]"
        return True, explanation, compliance_details
    
    elif len(meaningful_matches) == 1:
        # Single meaningful match - analyze its quality thoroughly
        meaningful_match = meaningful_matches[0]
        match_quality = meaningful_match.get("match_quality_score", 0)
        has_compliance_lang = meaningful_match.get("compliance_language_detected", False)
        has_explicit_mention = meaningful_match.get("explicit_accessibility_mention", False)
        reasoning = meaningful_match.get("llm_validation_reasoning", "")
        chunk_category = meaningful_match.get("chunk_relevance_category", "")
        
        # Analyze reasoning quality
        strong_reasoning_indicators = [
            "explicitly", "clearly", "directly", "requires", "mandates", 
            "compatibility", "assistive technology", "accessibility", "section 508"
        ]
        reasoning_strength = sum(1 for indicator in strong_reasoning_indicators if indicator.lower() in reasoning.lower())
        
        # Decision logic for single meaningful match
        is_high_quality_single = (
            match_quality >= 0.7 or  # High vector similarity
            has_compliance_lang or  # Contains compliance language
            has_explicit_mention or  # Explicit accessibility mention
            reasoning_strength >= 3 or  # Strong LLM reasoning
            chunk_category == "requirement"  # Categorized as requirement
        )
        
        if is_high_quality_single:
            compliance_details["compliance_conflict_detected"] = True
            compliance_details["compliance_resolution_method"] = "single_high_quality_meaningful_match"
            compliance_details["compliance_decision_reasoning"] = (
                f"Single high-quality meaningful match: quality={match_quality:.2f}, "
                f"compliance_lang={has_compliance_lang}, explicit_mention={has_explicit_mention}, "
                f"reasoning_strength={reasoning_strength}, category='{chunk_category}'"
            )
            explanation = "Compliant - High-quality LLM-validated accessibility requirement identified"
            if not is_508_applicable:
                explanation += " [Note: File deemed not applicable but contains strong compliance language]"
            return True, explanation, compliance_details
        
        # Medium-quality single meaningful match with detailed reasoning
        elif len(reasoning) > 100 and reasoning_strength >= 2:
            compliance_details["compliance_conflict_detected"] = True
            compliance_details["compliance_resolution_method"] = "single_meaningful_match_detailed_reasoning"
            compliance_details["compliance_decision_reasoning"] = (
                f"Single meaningful match with detailed LLM reasoning (length: {len(reasoning)}, "
                f"strength indicators: {reasoning_strength})"
            )
            explanation = "Compliant - LLM-validated accessibility requirement with detailed supporting reasoning"
            if not is_508_applicable:
                explanation += " [Note: File deemed not applicable but contains detailed compliance language]"
            return True, explanation, compliance_details
        
        # Lower-quality meaningful match - be more cautious but still document
        else:
            compliance_details["compliance_decision_reasoning"] = (
                f"Single meaningful match but lower confidence: quality={match_quality:.2f}, "
                f"reasoning_length={len(reasoning)}, reasoning_strength={reasoning_strength}"
            )
            # Continue to fallback logic rather than immediately failing
    
    # STEP 4: PRIORITY 4 - Fallback logic for non-meaningful matches
    
    # Check for explicit accessibility language even if not LLM-validated as meaningful
    if len(explicit_accessibility_matches) >= 2:
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "explicit_accessibility_language_fallback"
        compliance_details["compliance_decision_reasoning"] = (
            f"Multiple matches with explicit accessibility mentions ({len(explicit_accessibility_matches)}) "
            f"even though not validated as meaningful by LLM"
        )
        explanation = "Compliant - Multiple explicit accessibility mentions found (recommend manual validation)"
        if not is_508_applicable:
            explanation += " [Note: File deemed not applicable but contains accessibility language]"
        return True, explanation, compliance_details
    
    # Check for compliance language patterns
    if len(compliance_language_matches) >= 2 and avg_match_quality >= 0.6:
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "compliance_language_patterns_fallback"
        compliance_details["compliance_decision_reasoning"] = (
            f"Multiple compliance language patterns detected ({len(compliance_language_matches)} matches) "
            f"with decent average quality ({avg_match_quality:.2f})"
        )
        explanation = "Compliant - Multiple compliance language patterns identified (recommend manual validation)"
        if not is_508_applicable:
            explanation += " [Note: File deemed not applicable but contains compliance patterns]"
        return True, explanation, compliance_details
    
    # High-quality matches even if not meaningful (conservative fallback)
    if high_quality_matches >= 2 and avg_match_quality >= 0.8:
        compliance_details["compliance_conflict_detected"] = True
        compliance_details["compliance_resolution_method"] = "high_quality_matches_fallback"
        compliance_details["compliance_decision_reasoning"] = (
            f"Multiple high-quality vector matches ({high_quality_matches} matches, "
            f"avg quality: {avg_match_quality:.2f}) despite LLM non-validation as meaningful"
        )
        explanation = "Compliant - Multiple high-quality accessibility matches found (manual review strongly recommended)"
        if not is_508_applicable:
            explanation += " [Note: File deemed not applicable but contains high-quality matches]"
        return True, explanation, compliance_details
    
    # STEP 5: PRIORITY 5 - COTS product special handling
    if is_cots:
        if matches_found > 0:
            if is_discussing_508 or len(explicit_accessibility_matches) > 0:
                compliance_details["compliance_decision_reasoning"] = (
                    f"COTS product with accessibility discussion: {matches_found} matches, "
                    f"discussing_508={is_discussing_508}, explicit_matches={len(explicit_accessibility_matches)}"
                )
                explanation = "Compliant - COTS product with accessibility considerations addressed"
                if not is_508_applicable:
                    explanation += " [Note: File deemed not applicable but COTS has accessibility content]"
                return True, explanation, compliance_details
            else:
                compliance_details["compliance_decision_reasoning"] = (
                    f"COTS product with {matches_found} matches but unclear accessibility focus"
                )
                explanation = "Compliant - COTS product with some accessibility considerations (manual validation recommended)"
                if not is_508_applicable:
                    explanation += " [Note: File deemed not applicable but COTS has some content]"
                return True, explanation, compliance_details
        else:
            compliance_details["compliance_decision_reasoning"] = "COTS product with no accessibility matches found"
            explanation = "Non-compliant - COTS product lacks accessibility requirements or vendor responsibility statements"
            return False, explanation, compliance_details
    
    # STEP 6: PRIORITY 6 - Strong LLM analysis even without meaningful matches
    if (is_discussing_508 or matches_found > 0) and llm_match_strength >= 7:
        compliance_details["compliance_decision_reasoning"] = (
            f"Strong LLM analysis score ({llm_match_strength}) with {matches_found} matches, "
            f"discussing_508={is_discussing_508}, despite no meaningful matches"
        )
        explanation = "Compliant - Strong accessibility language identified (manual validation recommended)"
        if not is_508_applicable:
            explanation += " [Note: File deemed not applicable but contains strong language]"
        return True, explanation, compliance_details
    
    # STEP 7: DEFAULT - Non-compliant
    compliance_details["compliance_decision_reasoning"] = (
        f"Insufficient evidence for compliance: {len(meaningful_matches)} meaningful matches, "
        f"{matches_found} total matches, avg_quality={avg_match_quality:.2f}, "
        f"LLM_strength={llm_match_strength}, discussing_508={is_discussing_508}"
    )
    
    # Final explanation depends on applicability
    if is_508_applicable:
        explanation = "Non-compliant - Insufficient or missing accessibility requirements for EIT procurement"
    else:
        explanation = "Not applicable - No Electronic Information Technology (EIT) requirements identified"
    
    return False, explanation, compliance_details
    
def add_cots_recommendation(recommendations: List[str], is_cots: bool, is_compliant: bool) -> List[str]:
    """
    Add COTS-specific recommendations based on compliance status.
    
    Args:
        recommendations: Existing recommendations list
        is_cots: Whether this is a COTS product
        is_compliant: Current compliance status
        
    Returns:
        List[str]: Enhanced recommendations with COTS considerations
    """
    if not is_cots:
        return recommendations
    
    cots_recs = []
    
    if not is_compliant:
        cots_recs.append(
            "Require vendor to provide Section 508 accessibility conformance statement and documentation for COTS product"
        )
        cots_recs.append(
            "Include contract language requiring vendor to support accessibility features and configuration options"
        )
    else:
        cots_recs.append(
            "Verify vendor's accessibility claims and test COTS product with assistive technologies before deployment"
        )
    
    cots_recs.append(
        "Address 'busy screen' accessibility concerns by requiring scalable interfaces and keyboard navigation support"
    )
    
    # Insert COTS recommendations at the beginning
    return cots_recs + recommendations

def calculate_file_level_quality_metrics(enhanced_matches: List[Dict]) -> Dict[str, Any]:
    """
    Calculate file-level quality metrics from enhanced matches.
    
    Args:
        enhanced_matches: List of enhanced match dictionaries
        
    Returns:
        Dict with aggregated quality metrics
    """
    if not enhanced_matches:
        return {
            "total_matches": 0,
            "average_match_quality": 0.0,
            "high_quality_matches_count": 0,
            "meaningful_matches_ratio": 0.0,
            "false_positive_matches_filtered": 0,
            "explicit_mentions_count": 0,
            "compliance_language_count": 0,
            "average_ict_relevance": 0.0
        }
    
    total_matches = len(enhanced_matches)
    quality_scores = [m.get("match_quality_score", 0) for m in enhanced_matches]
    meaningful_matches = [m for m in enhanced_matches if m.get("is_meaningful_match", False)]
    high_quality_matches = [m for m in enhanced_matches if m.get("match_quality_score", 0) >= 0.8]
    false_positive_matches = [m for m in enhanced_matches if m.get("false_positive_likelihood", 0) > 0.7]
    explicit_mentions = [m for m in enhanced_matches if m.get("explicit_accessibility_mention", False)]
    compliance_language = [m for m in enhanced_matches if m.get("compliance_language_detected", False)]
    ict_relevance_scores = [m.get("ict_relevance_score", 0) for m in enhanced_matches]
    
    return {
        "total_matches": total_matches,
        "average_match_quality": sum(quality_scores) / max(total_matches, 1),
        "high_quality_matches_count": len(high_quality_matches),
        "meaningful_matches_ratio": len(meaningful_matches) / max(total_matches, 1),
        "false_positive_matches_filtered": len(false_positive_matches),
        "explicit_mentions_count": len(explicit_mentions),
        "compliance_language_count": len(compliance_language),
        "average_ict_relevance": sum(ict_relevance_scores) / max(total_matches, 1)
    }

def aggregate_processing_stats(mention_analysis: Dict) -> Dict[str, Any]:
    """
    Aggregate processing statistics from mention analysis.
    
    Args:
        mention_analysis: Enhanced mention analysis results
        
    Returns:
        Dict with processing statistics
    """
    processing_stats = mention_analysis.get("processing_stats", {})
    
    return {
        "total_chunks_processed": processing_stats.get("total_chunks_processed", 0),
        "chunks_filtered_out": processing_stats.get("chunks_filtered_out", 0),
        "filtering_efficiency_ratio": processing_stats.get("filtering_efficiency_ratio", 0.0),
        "processing_time_ms": processing_stats.get("processing_time_ms", 0),
        "average_match_quality": processing_stats.get("average_match_quality", 0.0),
        "high_quality_matches_count": processing_stats.get("high_quality_matches_count", 0),
        "meaningful_matches_ratio": processing_stats.get("meaningful_matches_ratio", 0.0)
    }

def process_single_file(
    file_path: str,
    client: BedrockClient,
    db: Any,
    section_508_chunks: list,
    standards_text: str,
    model_ids: Dict[str, str] = None
) -> Dict[str, Any]:
    logger.info(f"Processing file: {file_path} using enhanced BedrockClient and vector matching")

    # Initialize with default model IDs and override if specific ones are provided
    current_model_ids = {
        "applicability": DEFAULT_APPLICABILITY_MODEL_ID,
        "ict": DEFAULT_ICT_ANALYSIS_MODEL_ID,
        "compliance": DEFAULT_COMPLIANCE_MODEL_ID,
        "recommendation": DEFAULT_RECOMMENDATION_MODEL_ID,
        "explanation": DEFAULT_EXPLANATION_MODEL_ID,
        "summary": DEFAULT_SUMMARY_MODEL_ID,
        "key_findings": DEFAULT_KEY_FINDINGS_MODEL_ID,
        "validation": DEFAULT_VALIDATION_MODEL_ID # ADDED
    }
    if model_ids:
        current_model_ids.update(model_ids)
    logger.debug(f"Using model IDs for single file processing: {current_model_ids}")

    file_info = get_file_metadata(file_path)
    text = load_document_text(file_path)
    if not text:
        logger.error(f"Could not extract text from {file_path}")
        return {"file_name": os.path.basename(file_path), "is_508_applicable": False, "is_compliant": False, "error": "Failed to extract text", **file_info}

    try:
        # Enhanced pre-processing
        website_source = detect_website_source(file_path, text)
        is_cots = is_cots_product(text)
        alternative_regs = check_alternative_accessibility_regs(text)
        filtered_text, false_positives = filter_false_positive_triggers(text)
        
        logger.info(f"Enhanced context for {file_path}: website={website_source}, COTS={is_cots}, alt_regs={len(alternative_regs)}, false_positives={len(false_positives)}")
        
        # Use filtered text for analysis to avoid false positives
        sample_text = filtered_text[:15000]

        # Step 1: Assess 508 applicability with enhanced context
        logger.debug(f"Calling assess_508_applicability with model: {current_model_ids['applicability']}")
        applicability_result = client.assess_508_applicability(sample_text, model_id=current_model_ids['applicability'])
        if "error" in applicability_result:
             logger.warning(f"Applicability assessment error for {file_path}: {applicability_result['error']}")
             applicability_result = client._default_applicability_response()

        # Step 2: Analyze ICT types with enhanced context
        logger.debug(f"Calling analyze_ict_types with model: {current_model_ids['ict']}")
        ict_analysis = client.analyze_ict_types(filtered_text[:18000], model_id=current_model_ids['ict'])
        if "error" in ict_analysis:
            logger.warning(f"ICT analysis error for {file_path}: {ict_analysis['error']}")
            ict_analysis = client._default_ict_response()

        # Step 3: Enhanced Section 508 standard matches with document context
        try:
            logger.debug(f"Calling enhanced analyze_508_mentions for {file_path}")
            document_context = {
                "website_source": website_source,
                "is_cots": is_cots,
                "file_path": file_path,
                "alternative_regs": alternative_regs
            }
            
            mention_analysis = analyze_508_mentions(
                solicitation_text=text,
                db=db,
                section_508_chunks=section_508_chunks,
                bedrock_client=client,
                explanation_model_id=current_model_ids['explanation'],
                validation_model_id=current_model_ids['validation'], # ADDED
                document_context=document_context
            )
        except TypeError as te:
            logger.error(f"TypeError calling analyze_508_mentions for {file_path}: {te}. Check function signature in vector_matching.py.", exc_info=True)
            mention_analysis = {"total_chunks": 0, "matches_found": 0, "match_strength": "Low", "explicit_mentions": 0, "matches": [], "processing_stats": {}}
        except Exception as e_mention:
            logger.error(f"Error in 508 mentions analysis for {file_path}: {e_mention}", exc_info=True)
            mention_analysis = {"total_chunks": 0, "matches_found": 0, "match_strength": "Low", "explicit_mentions": 0, "matches": [], "processing_stats": {}}

        # Step 4: Analyze compliance with Section 508 using ALL prior step results
        # Instead of sending raw truncated document text (which misses most of the
        # document), we build a structured evidence summary from Steps 1-3 so the
        # LLM can make an informed compliance judgment based on actual findings.
        meaningful_matches = [m for m in mention_analysis.get("matches", []) if m.get("is_meaningful_match")]
        match_evidence_parts = []
        for i, m in enumerate(meaningful_matches[:10], 1):
            part = f"Match {i}:\n"
            part += f"  Document chunk: {(m.get('chunk_text') or '')[:300]}\n"
            part += f"  Matched standard: {(m.get('matched_standard') or '')[:200]}\n"
            part += f"  Explanation: {(m.get('explanation') or '')[:200]}\n"
            part += f"  Category: {m.get('chunk_relevance_category', 'unknown')}\n"
            part += f"  Quality score: {m.get('match_quality_score', 0)}"
            match_evidence_parts.append(part)

        compliance_evidence = (
            f"=== PIPELINE EVIDENCE SUMMARY ===\n\n"
            f"--- Step 1: Applicability Assessment ---\n"
            f"508 Applicable: {applicability_result.get('is_508_applicable', 'unknown')}\n"
            f"Confidence: {applicability_result.get('confidence_score', 'unknown')}\n"
            f"Has explicit 508 mention: {applicability_result.get('has_explicit_508_mention', 'unknown')}\n"
            f"Explanation: {applicability_result.get('explanation', 'N/A')}\n\n"
            f"--- Step 2: ICT Types Detected ---\n"
            f"{json.dumps(ict_analysis.get('ict_types', {}), indent=2)}\n"
            f"ICT Explanation: {ict_analysis.get('explanation', 'N/A')}\n\n"
            f"--- Step 3: RAG Matches Against 508 Standards ---\n"
            f"Total matches found: {mention_analysis.get('matches_found', 0)}\n"
            f"Meaningful matches: {len(meaningful_matches)}\n"
            f"Match strength: {mention_analysis.get('match_strength', 'unknown')}\n"
            f"Explicit 508 mentions: {mention_analysis.get('explicit_mentions', 0)}\n\n"
            f"--- Meaningful Match Details ---\n"
            + ("\n\n".join(match_evidence_parts) if match_evidence_parts else "No meaningful matches found.")
            + f"\n\n--- Document Context ---\n"
            f"Website source: {website_source}\n"
            f"COTS product: {is_cots}\n"
            f"Alternative accessibility regs: {alternative_regs}\n"
            f"False positives filtered: {false_positives}\n"
        )

        logger.debug(f"Calling analyze_508_compliance with model: {current_model_ids['compliance']}")
        compliance_analysis = client.analyze_508_compliance(compliance_evidence, standards_text, model_id=current_model_ids['compliance'])
        if "error" in compliance_analysis:
            logger.warning(f"Compliance analysis error for {file_path}: {compliance_analysis['error']}")
            compliance_analysis = client._default_compliance_response()

        # Step 5: Extract enhanced key standards mentioned
        key_standards = extract_key_standards(mention_analysis.get("matches", []))

        # Step 6: Enhanced compliance determination
        is_compliant, compliance_explanation, compliance_details = enhance_compliance_determination(
            applicability_result, compliance_analysis, ict_analysis, mention_analysis,
            website_source, is_cots, alternative_regs, false_positives
        )

        # Step 7: Generate enhanced recommendations
        recommendation_input = {
            "ict_types": ict_analysis.get("ict_types", {}),
            "is_compliant": is_compliant,
            "match_count": mention_analysis.get("matches_found", 0),
            "has_explicit_mention": compliance_details["has_explicit_508_mention"],
            "alternative_regs_found": compliance_details["alternative_regs_found"],
            "is_cots_related": is_cots,
            "procurement_context": website_source
        }
        logger.debug(f"Calling generate_recommendations with model: {current_model_ids['recommendation']}")
        recommendations = client.generate_recommendations(recommendation_input, model_id=current_model_ids['recommendation'])
        if isinstance(recommendations, dict) and "error" in recommendations:
            logger.warning(f"Recommendations generation error for {file_path}: {recommendations['error']}")
            recommendations = client._default_recommendations()
        elif not isinstance(recommendations, list):
            logger.warning(f"Recommendations generation returned non-list for {file_path}: {type(recommendations)}")
            recommendations = client._default_recommendations()

        # Add COTS-specific recommendations
        recommendations = add_cots_recommendation(recommendations, is_cots, is_compliant)

        # Step 8: Calculate enhanced quality metrics
        file_quality_metrics = calculate_file_level_quality_metrics(mention_analysis.get("matches", []))
        processing_stats = aggregate_processing_stats(mention_analysis)
        
        # Generate match summary statistics
        match_summary_stats = generate_match_summary_stats(mention_analysis)
        overall_compliance_score = calculate_overall_compliance_score(mention_analysis.get("matches", []))

        # Compile enhanced analysis result
        analysis_result = {
            **file_info,
            "is_508_applicable": applicability_result.get("is_508_applicable", False),
            "confidence_score": applicability_result.get("confidence_score", 0),
            "key_eit_indicators": applicability_result.get("key_eit_indicators", []),
            "applicability_explanation": applicability_result.get("applicability_explanation", ""),
            "accessibility_considerations": applicability_result.get("accessibility_considerations", ""),
            "is_physical_only": applicability_result.get("is_physical_only", False),
            "has_explicit_508_mention": compliance_details["has_explicit_508_mention"],
            "alternative_accessibility_regs": compliance_details["alternative_regs_found"],
            "is_cots_product": is_cots,
            "website_source": website_source,
            "false_positives_filtered": false_positives,
            "ict_analysis": ict_analysis,
            "ict_explanation": ict_analysis.get("explanation", ""),
            "matches_found": mention_analysis.get("matches_found", 0),
            "matches": mention_analysis.get("matches", []),
            "match_strength": compliance_analysis.get("match_strength", "0"),
            "vector_match_strength": mention_analysis.get("match_strength", "Low"),
            "key_standards": key_standards,
            "is_discussing_508": compliance_analysis.get("is_discussing_508", False),
            "compliance_explanation": compliance_explanation,
            "is_compliant": is_compliant,
            "compliance_details": compliance_details,
            "recommendations": recommendations,
            "file_quality_metrics": file_quality_metrics,
            "processing_stats": processing_stats,
            "match_summary_stats": match_summary_stats,
            "overall_compliance_score": overall_compliance_score,
            "full_text": text,
            "filtered_text": filtered_text
        }
        
        logger.info(f"Successfully processed file: {file_path} (compliant: {is_compliant}, source: {website_source}, COTS: {is_cots}, quality: {file_quality_metrics.get('average_match_quality', 0):.2f})")
        return analysis_result
        
    except Exception as e:
        logger.error(f"Critical error during analysis of {file_path}: {e}", exc_info=True)
        default_ict = client._default_ict_response() if client else {}
        default_rec = client._default_recommendations() if client else []
        return {
            **file_info, 
            "is_508_applicable": True, 
            "is_compliant": False, 
            "error": f"Critical analysis error: {str(e)}", 
           "matches_found": 0, 
           "matches": [], 
           "ict_analysis": default_ict, 
           "recommendations": default_rec,
           "website_source": "Unknown",
           "is_cots_product": False,
           "alternative_accessibility_regs": [],
           "false_positives_filtered": [],
           "file_quality_metrics": {"total_matches": 0, "average_match_quality": 0.0},
           "processing_stats": {"total_chunks_processed": 0, "processing_time_ms": 0}
       }
        
def process_multiple_solicitations(
    parent_folder: Path,
    client: BedrockClient,
    db,
    section_508_chunks,
    standards_text: str,
    csv_output: Path,
    model_ids: dict,
) -> int:
    """
    Process multiple solicitation folders, generating AI summary after each solicitation.
    Each solicitation folder should follow the pattern: {solicitation_id}_attachments
    """
    logger.info(f"🚀 Starting multiple solicitations processing in '{parent_folder}'.")
    logger.info(f"✍️  All results will be saved to: '{csv_output}'")

    # Find all solicitation folders (ending with _attachments)
    solicitation_folders = []
    for item in parent_folder.iterdir():
        if item.is_dir() and item.name.endswith('_attachments'):
            solicitation_folders.append(item)
    
    if not solicitation_folders:
        logger.error(f"No solicitation folders found ending with '_attachments' in {parent_folder}")
        return 0
    
    logger.info(f"Found {len(solicitation_folders)} solicitation folders to process")

    # Enhanced CSV fieldnames (reuse existing structure)
    fieldnames = [
        'solicitation_id', 'row_type',
        
        # Basic file information
        'file_name', 'file_path', 'file_size_mb', 'modification_date',
        'is_508_applicable', 'confidence_score', 'is_compliant',
        'has_explicit_508_mention', 'matches_found', 'match_strength', 'vector_match_strength',
        'is_discussing_508', 'is_physical_only', 'website_source', 'is_cots_product',
        'alternative_accessibility_regs', 'false_positives_filtered', 'document_type',
        'solicitation_primary_purpose', 'consistency_score', 'total_files_in_solicitation',
        'ict_complexity', 'accessibility_risk_level', 'confidence_level',
        'hardware_component', 'software_component', 'vendor_responsibility_level',
        'specific_508_standards_applicable', 'recommended_overall_applicability',
        'conflict_resolution_notes', 'applicable_ict_types', 'ict_explanation',
        'compliance_explanation', 'applicability_explanation', 'recommendations',
        'key_standards_matched', 'analysis_completeness', 'text_quality_score', 'analysis_version',
        
        # Enhanced conflict resolution fields
        'applicability_conflict_detected', 'applicability_resolution_method', 
        'applicability_override_reason', 'compliance_conflict_detected',
        'compliance_resolution_method', 'compliance_decision_reasoning',
        'meaningful_matches_count', 'high_quality_meaningful_matches_count',
        'explicit_accessibility_matches_count', 'compliance_language_matches_count',
        'original_is_508_applicable', 'original_applicability_explanation',
        
        # Enhanced match quality fields
        'match_quality_score', 'chunk_relevance_category', 'chunk_relevance_confidence',
        'is_meaningful_match', 'llm_validation_reasoning', 'false_positive_likelihood',
        
        # Enhanced similarity metrics
        'base_similarity_score', 'enhanced_similarity_score', 'similarity_boost_factor',
        'explicit_accessibility_mention', 'accessibility_terms_found', 'compliance_language_detected',
        
        # Standard classification
        'matched_standard_category', 'specific_508_section', 'wcag_level_mentioned',
        'compliance_relationship_type',
        
        # Enhanced explanations
        'explanation_quality_score', 'explanation_category', 'compliance_implication',
        'vendor_responsibility_level_detailed',
        
        # False positive analysis
        'false_positive_pattern_matched', 'kaspersky_clause_detected',
        'admin_language_detected', 'contract_boilerplate_detected',
        
        # Context-aware scoring
        'document_section_weight', 'ict_relevance_score', 'navy_parts_indicator_score',
        'cots_context_adjustment',
        
        # Processing metadata
        'chunk_processing_time_ms', 'total_chunks_processed', 'chunks_filtered_out',
        'filtering_efficiency_ratio',
        
        # File-level aggregated metrics
        'average_match_quality', 'high_quality_matches_count', 'meaningful_matches_ratio',
        'false_positive_matches_filtered', 'explicit_mentions_count', 'compliance_language_count',
        'average_ict_relevance', 'processing_time_ms', 'overall_compliance_score',
        'compliance_confidence', 'compliance_assessment',
        
        # Solicitation-level AI analysis fields
        'solicitation_applicable', 'solicitation_compliant', 'conflicts_detected',
        'conflict_resolution_summary', 'procurement_type', 'procurement_complexity',
        'primary_ict_types', 'has_cots_products', 'explicit_508_coverage',
        'solicitation_explanation', 'key_findings', 'priority_recommendations',
        'vendor_responsibilities', 'file_consistency_assessment', 'overall_risk_level',
        'recommended_actions',
        
        # Match details
        "match_index", "chunk_text", "matched_standard", "similarity_score",
        "match_explanation", "has_explicit_mention_in_chunk", "url"
    ]
    
    # Prepare the CSV file
    try:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
    except Exception as e:
        logger.error(f"Fatal error preparing CSV file at '{csv_output}'. Error: {e}")
        return 0

    processed_solicitations = 0
    
    # Process each solicitation folder
    for sol_folder in solicitation_folders:
        # Extract solicitation ID from folder name
        solicitation_id = sol_folder.name.replace('_attachments', '')
        
        logger.info(f"\n=== Processing Solicitation: {solicitation_id} ===")
        logger.info(f"📁 Folder: {sol_folder.name}")
        
        try:
            # Find all files in the solicitation folder
            all_files = (
                list(sol_folder.glob("**/*.pdf")) + 
                list(sol_folder.glob("**/*.txt")) +
                list(sol_folder.glob("**/*.docx")) +
                list(sol_folder.glob("**/*.xlsx")) +
                list(sol_folder.glob("**/*.xlsm")) +
                list(sol_folder.glob("**/*.xls"))
            )

            if not all_files:
                logger.warning(f"No supported files (PDF, TXT, DOCX, Excel) found in {sol_folder}")
                
                continue
            
            logger.info(f"📄 Found {len(all_files)} files to process")
            
            # Process each file in the solicitation
            individual_analyses = []
            for file_path in all_files:
                try:
                    logger.info(f"  Processing: {file_path.name}")
                    analysis = process_single_file(
                        str(file_path),
                        client,
                        db,
                        section_508_chunks,
                        standards_text,
                        model_ids=model_ids
                    )
                    
                    if analysis:
                        individual_analyses.append(analysis)
                        print(f"    ✅ {file_path.name} - Analysis complete")
                    else:
                        print(f"    ❌ {file_path.name} - Analysis failed")
                        
                except Exception as e:
                    logger.error(f"Error processing file {file_path}: {e}")
                    print(f"    ❌ {file_path.name} - Error: {e}")
                    continue
            
            if not individual_analyses:
                logger.warning(f"No valid analyses for solicitation {solicitation_id}")
                continue
            
            # Write file-level rows to CSV
            with open(csv_output, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                
                # Write individual file analysis rows
                for analysis in individual_analyses:
                    base_row_data = create_file_analysis_base_row(analysis, solicitation_id)
                    
                    matches = analysis.get("matches", [])
                    if not matches:
                        # No matches - write single row
                        row = base_row_data.copy()
                        row["row_type"] = "file_analysis"
                        row.update(get_empty_match_fields())
                        row.update(get_empty_solicitation_fields())
                        writer.writerow(row)
                    else:
                        # Write one row per match
                        for match in matches:
                            row = base_row_data.copy()
                            row["row_type"] = "file_analysis"
                            row.update(get_match_specific_fields(match))
                            row.update(get_empty_solicitation_fields())
                            writer.writerow(row)
                
                # Generate AI solicitation summary
                try:
                    logger.info(f"🤖 Generating AI summary for {solicitation_id}...")
                    ai_summary = client.generate_solicitation_summary_analysis(
                        individual_file_analyses=individual_analyses,
                        solicitation_id=solicitation_id,
                        model_id=model_ids.get('summary', DEFAULT_SUMMARY_MODEL_ID)
                    )
                    
                    # Write solicitation summary row
                    summary_row = create_solicitation_summary_row(ai_summary, individual_analyses, solicitation_id)
                    writer.writerow(summary_row)
                    
                    print(f"📊 AI SUMMARY: {solicitation_id} | "
                          f"Applicable: {ai_summary.get('solicitation_applicable', False)} | "
                          f"Compliant: {ai_summary.get('solicitation_compliant', False)}")
                    
                except Exception as e:
                    logger.error(f"Error generating AI summary for {solicitation_id}: {e}")
                    # Write error summary row
                    error_summary_row = create_error_summary_row(solicitation_id, individual_analyses, str(e))
                    writer.writerow(error_summary_row)
                    print(f"❌ AI SUMMARY FAILED for {solicitation_id}: {e}")
            
            processed_solicitations += 1
            logger.info(f"✅ Completed solicitation {solicitation_id} ({processed_solicitations}/{len(solicitation_folders)})")
            
        except Exception as e:
            logger.error(f"Error processing solicitation folder {sol_folder.name}: {e}")
            print(f"❌ SOLICITATION FAILED: {solicitation_id}: {e}")

    logger.info(f"✅ Multiple solicitations processing complete. Processed {processed_solicitations} solicitations.")
    return processed_solicitations

def export_file_analysis_to_csv(analysis_result: Dict[str, Any], csv_path: str) -> bool:
   """
   Export a single file analysis to a detailed CSV file with all enhanced fields.
   
   This function now exports 70+ fields including all the enhanced vector matching data.
   """
   try:
       import csv
       import os
       from pathlib import Path
       
       Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
       
       # Extract basic file info
       file_name = analysis_result.get("file_name", "")
       file_path = analysis_result.get("path", "")
       file_size = analysis_result.get("file_size_mb", "")
       last_modified = analysis_result.get("modification_date", "")
       is_508_applicable = analysis_result.get("is_508_applicable", False)
       has_explicit_mention = analysis_result.get("has_explicit_508_mention", False)
       
       # Enhanced compliance logic
       is_compliant = analysis_result.get("is_compliant", False)
       
       # Extract enhanced fields
       confidence_score = analysis_result.get("confidence_score", 0)
       match_strength = analysis_result.get("match_strength", "0")
       vector_match_strength = analysis_result.get("vector_match_strength", "Low")
       is_discussing_508 = analysis_result.get("is_discussing_508", False)
       is_physical_only = analysis_result.get("is_physical_only", False)
       applicability_explanation = analysis_result.get("applicability_explanation", "")
       compliance_explanation = analysis_result.get("compliance_explanation", "")
       key_standards = ", ".join(analysis_result.get("key_standards", []))
       matches_found = analysis_result.get("matches_found", 0)
       
       # Enhanced fields
       website_source = analysis_result.get("website_source", "Unknown")
       is_cots_product = analysis_result.get("is_cots_product", False)
       alternative_regs = ", ".join(analysis_result.get("alternative_accessibility_regs", []))
       false_positives = ", ".join(analysis_result.get("false_positives_filtered", []))
       
       # Get ICT types
       ict_analysis = analysis_result.get("ict_analysis", {})
       ict_types = ict_analysis.get("ict_types", {})
       ict_explanation = analysis_result.get("ict_explanation", "")
       applicable_ict_types = ", ".join([ict for ict, value in ict_types.items() if value])
       
       # Get recommendations
       recommendations = analysis_result.get("recommendations", [])
       recommendations_text = " | ".join(recommendations)
       
       # Get enhanced quality metrics
       file_quality_metrics = analysis_result.get("file_quality_metrics", {})
       processing_stats = analysis_result.get("processing_stats", {})
       overall_compliance_score = analysis_result.get("overall_compliance_score", {})
       
       # Process matches for enhanced CSV
       matches = analysis_result.get("matches", [])
       
       # Enhanced CSV headers with all new fields
       headers = [
           # Basic file information
           "file_name", "file_path", "file_size_mb", "modification_date", 
           "is_508_applicable", "confidence_score", "is_compliant",
           "has_explicit_508_mention", "matches_found", "match_strength",
           "vector_match_strength", "is_discussing_508", "is_physical_only",
           "key_standards_matched", "applicable_ict_types", "ict_explanation",
           "applicability_explanation", "compliance_explanation", "recommendations",
           
           # Enhanced context fields
           "website_source", "is_cots_product", "alternative_accessibility_regs",
           "false_positives_filtered",
           
           # Enhanced solicitation-level fields (will be added by enhance_individual_analysis)
           "document_type", "solicitation_primary_purpose", "consistency_score",
           "total_files_in_solicitation", "ict_complexity", "accessibility_risk_level",
           "confidence_level", "hardware_component", "software_component",
           "vendor_responsibility_level", "specific_508_standards_applicable",
           "recommended_overall_applicability", "conflict_resolution_notes",
           "applicable_ict_types_detailed", "ict_explanation_detailed",
           "compliance_explanation_detailed", "applicability_explanation_detailed",
           "recommendations_detailed", "key_standards_matched_detailed",
           "analysis_completeness", "text_quality_score", "analysis_version",
           
           # NEW: Enhanced match quality fields
           "match_quality_score", "chunk_relevance_category", "chunk_relevance_confidence",
           "is_meaningful_match", "false_positive_likelihood",
           
           # NEW: Enhanced similarity metrics
           "base_similarity_score", "enhanced_similarity_score", "similarity_boost_factor",
           "explicit_accessibility_mention", "accessibility_terms_found", "compliance_language_detected",
           
           # NEW: Standard classification
           "matched_standard_category", "specific_508_section", "wcag_level_mentioned",
           "compliance_relationship_type",
           
           # NEW: Enhanced explanations
           "explanation_quality_score", "explanation_category", "compliance_implication",
           "vendor_responsibility_level_detailed",
           
           # NEW: False positive analysis
           "false_positive_pattern_matched", "kaspersky_clause_detected",
           "admin_language_detected", "contract_boilerplate_detected",
           
           # NEW: Context-aware scoring
           "document_section_weight", "ict_relevance_score", "navy_parts_indicator_score",
           "cots_context_adjustment",
           
           # NEW: Processing metadata
           "chunk_processing_time_ms", "total_chunks_processed", "chunks_filtered_out",
           "filtering_efficiency_ratio",
           
           "applicability_conflict_detected",
            "applicability_resolution_method", 
            "applicability_override_reason",
            "compliance_conflict_detected",
            "compliance_resolution_method", 
            "compliance_decision_reasoning",
            "meaningful_matches_count",
            "high_quality_meaningful_matches_count",
            "explicit_accessibility_matches_count",
            "compliance_language_matches_count",
            "original_is_508_applicable",
            "original_applicability_explanation",
           
           # NEW: File-level aggregated metrics
           "average_match_quality", "high_quality_matches_count", "meaningful_matches_ratio",
           "false_positive_matches_filtered", "explicit_mentions_count", "compliance_language_count",
           "average_ict_relevance", "processing_time_ms", "overall_compliance_score",
           "compliance_confidence", "compliance_assessment",
           
           # Match details (audit trail) - one row per match
           "match_index", "chunk_text", "matched_standard", "similarity_score", 
           "match_explanation", "has_explicit_mention_in_chunk", "url"
       ]
       
       with open(csv_path, 'w', newline='', encoding='utf-8') as f:
           writer = csv.DictWriter(f, fieldnames=headers)
           writer.writeheader()
           
           # Create base row data that will be repeated for each match
           base_row_data = {
               # Basic file information
               "file_name": file_name,
               "file_path": file_path,
               "file_size_mb": file_size,
               "modification_date": last_modified,
               "is_508_applicable": is_508_applicable,
               "confidence_score": confidence_score,
               "is_compliant": is_compliant,
               "has_explicit_508_mention": has_explicit_mention,
               "matches_found": matches_found,
               "match_strength": match_strength,
               "vector_match_strength": vector_match_strength,
               "is_discussing_508": is_discussing_508,
               "is_physical_only": is_physical_only,
               "key_standards_matched": key_standards,
               "applicable_ict_types": applicable_ict_types,
               "ict_explanation": ict_explanation,
               "applicability_explanation": applicability_explanation,
               "compliance_explanation": compliance_explanation,
               "recommendations": recommendations_text,
               
               # Enhanced context fields
               "website_source": website_source,
               "is_cots_product": is_cots_product,
               "alternative_accessibility_regs": alternative_regs,
               "false_positives_filtered": false_positives,
               
               # Enhanced solicitation-level fields (these will be populated by enhance_individual_analysis)
               "document_type": analysis_result.get("document_type", "Unknown"),
               "solicitation_primary_purpose": analysis_result.get("solicitation_primary_purpose", "Unknown"),
               "consistency_score": analysis_result.get("consistency_score", 0.0),
               "total_files_in_solicitation": analysis_result.get("total_files_in_solicitation", 1),
               "ict_complexity": analysis_result.get("ict_complexity", "Simple"),
               "accessibility_risk_level": analysis_result.get("accessibility_risk_level", "Low"),
               "confidence_level": analysis_result.get("confidence_level", "Medium"),
               "hardware_component": analysis_result.get("hardware_component", "No"),
               "software_component": analysis_result.get("software_component", "No"),
               "vendor_responsibility_level": analysis_result.get("vendor_responsibility_level", "Standard"),
               "specific_508_standards_applicable": analysis_result.get("specific_508_standards_applicable", "None identified"),
               "recommended_overall_applicability": analysis_result.get("recommended_overall_applicability", False),
               "conflict_resolution_notes": analysis_result.get("conflict_resolution_notes", ""),
               "applicable_ict_types_detailed": applicable_ict_types,
               "ict_explanation_detailed": ict_explanation,
               "compliance_explanation_detailed": compliance_explanation,
               "applicability_explanation_detailed": applicability_explanation,
               "recommendations_detailed": recommendations_text,
               "key_standards_matched_detailed": key_standards,
               "analysis_completeness": analysis_result.get("analysis_completeness", "Complete"),
               "text_quality_score": analysis_result.get("text_quality_score", 1.0),
               "analysis_version": analysis_result.get("analysis_version", "2.0_enhanced"),
               
               # File-level aggregated metrics
               "average_match_quality": file_quality_metrics.get("average_match_quality", 0.0),
               "high_quality_matches_count": file_quality_metrics.get("high_quality_matches_count", 0),
               "meaningful_matches_ratio": file_quality_metrics.get("meaningful_matches_ratio", 0.0),
               "false_positive_matches_filtered": file_quality_metrics.get("false_positive_matches_filtered", 0),
               "explicit_mentions_count": file_quality_metrics.get("explicit_mentions_count", 0),
               "compliance_language_count": file_quality_metrics.get("compliance_language_count", 0),
               "average_ict_relevance": file_quality_metrics.get("average_ict_relevance", 0.0),
               "processing_time_ms": processing_stats.get("processing_time_ms", 0),
               "total_chunks_processed": processing_stats.get("total_chunks_processed", 0),
               "chunks_filtered_out": processing_stats.get("chunks_filtered_out", 0),
               "filtering_efficiency_ratio": processing_stats.get("filtering_efficiency_ratio", 0.0),
               "overall_compliance_score": overall_compliance_score.get("overall_score", 0.0),
               "compliance_confidence": overall_compliance_score.get("confidence", "low"),
               "compliance_assessment": overall_compliance_score.get("assessment", "no_matches"),
               "applicability_conflict_detected": compliance_details.get("applicability_conflict_detected", False),
    "applicability_resolution_method": compliance_details.get("applicability_resolution_method", "original_assessment"),
    "applicability_override_reason": compliance_details.get("applicability_override_reason", ""),
    "compliance_conflict_detected": compliance_details.get("compliance_conflict_detected", False),
    "compliance_resolution_method": compliance_details.get("compliance_resolution_method", "standard_logic"),
    "compliance_decision_reasoning": compliance_details.get("compliance_decision_reasoning", ""),
    "meaningful_matches_count": compliance_details.get("meaningful_matches_count", 0),
    "high_quality_meaningful_matches_count": compliance_details.get("high_quality_meaningful_matches_count", 0),
    "explicit_accessibility_matches_count": compliance_details.get("explicit_accessibility_matches_count", 0),
    "compliance_language_matches_count": compliance_details.get("compliance_language_matches_count", 0),
    "original_is_508_applicable": compliance_details.get("original_is_508_applicable", False),
    "original_applicability_explanation": compliance_details.get("original_applicability_explanation", ""),
    
               
               # URL field
               "url": analysis_result.get("url", "")
           }
           
           if not matches:
               # If no matches, write one row with empty match-specific fields
               row = base_row_data.copy()
               row.update({
                   # Enhanced match quality fields (empty for no matches)
                   "match_quality_score": "",
                   "chunk_relevance_category": "",
                   "chunk_relevance_confidence": "",
                   "is_meaningful_match": "",
                   "false_positive_likelihood": "",
                   
                   # Enhanced similarity metrics (empty)
                   "base_similarity_score": "",
                   "enhanced_similarity_score": "",
                   "similarity_boost_factor": "",
                   "explicit_accessibility_mention": "",
                   "accessibility_terms_found": "",
                   "compliance_language_detected": "",
                   
                   # Standard classification (empty)
                   "matched_standard_category": "",
                   "specific_508_section": "",
                   "wcag_level_mentioned": "",
                   "compliance_relationship_type": "",
                   
                   # Enhanced explanations (empty)
                   "explanation_quality_score": "",
                   "explanation_category": "",
                   "compliance_implication": "",
                   "vendor_responsibility_level_detailed": "",
                   
                   # False positive analysis (empty)
                   "false_positive_pattern_matched": "",
                   "kaspersky_clause_detected": "",
                   "admin_language_detected": "",
                   "contract_boilerplate_detected": "",
                   
                   # Context-aware scoring (empty)
                   "document_section_weight": "",
                   "ict_relevance_score": "",
                   "navy_parts_indicator_score": "",
                   "cots_context_adjustment": "",
                   
                   # Processing metadata (empty)
                   "chunk_processing_time_ms": "",
                   
                   # Match details (empty)
                   "match_index": "",
                   "chunk_text": "",
                   "matched_standard": "",
                   "similarity_score": "",
                   "match_explanation": "",
                   "has_explicit_mention_in_chunk": ""
               })
               writer.writerow(row)
           else:
               # Write one row per match (enhanced audit trail)
               for match in matches:
                   row = base_row_data.copy()
                   
                   # Add match-specific enhanced fields
                   row.update({
                       # Enhanced match quality fields
                       "match_quality_score": match.get("match_quality_score", ""),
                       "chunk_relevance_category": match.get("chunk_relevance_category", ""),
                       "chunk_relevance_confidence": match.get("chunk_relevance_confidence", ""),
                       "is_meaningful_match": match.get("is_meaningful_match", ""),
                       "false_positive_likelihood": match.get("false_positive_likelihood", ""),
                       
                       # Enhanced similarity metrics
                       "base_similarity_score": match.get("base_similarity_score", match.get("similarity_score", "")),
                       "enhanced_similarity_score": match.get("enhanced_similarity_score", ""),
                       "similarity_boost_factor": match.get("similarity_boost_factor", ""),
                       "explicit_accessibility_mention": match.get("explicit_accessibility_mention", ""),
                       "accessibility_terms_found": match.get("accessibility_terms_found", ""),
                       "compliance_language_detected": match.get("compliance_language_detected", ""),
                       
                       # Standard classification
                       "matched_standard_category": match.get("matched_standard_category", ""),
                       "specific_508_section": match.get("specific_508_section", ""),
                       "wcag_level_mentioned": match.get("wcag_level_mentioned", ""),
                       "compliance_relationship_type": match.get("compliance_relationship_type", ""),
                       
                       # Enhanced explanations
                       "explanation_quality_score": match.get("explanation_quality_score", ""),
                       "explanation_category": match.get("explanation_category", ""),
                       "compliance_implication": match.get("compliance_implication", ""),
                       "vendor_responsibility_level_detailed": match.get("vendor_responsibility_level", ""),
                       
                       # False positive analysis
                       "false_positive_pattern_matched": match.get("false_positive_pattern_matched", ""),
                       "kaspersky_clause_detected": match.get("kaspersky_clause_detected", ""),
                       "admin_language_detected": match.get("admin_language_detected", ""),
                       "contract_boilerplate_detected": match.get("contract_boilerplate_detected", ""),
                       
                       # Context-aware scoring
                       "document_section_weight": match.get("document_section_weight", ""),
                       "ict_relevance_score": match.get("ict_relevance_score", ""),
                       "navy_parts_indicator_score": match.get("navy_parts_indicator_score", ""),
                       "cots_context_adjustment": match.get("cots_context_adjustment", ""),
                       
                       # Processing metadata
                       "chunk_processing_time_ms": match.get("chunk_processing_time_ms", ""),
                       
                       # Match details (audit trail)
                       "match_index": match.get("chunk_index", ""),
                       "chunk_text": match.get("chunk_text", ""),
                       "matched_standard": match.get("matched_standard", ""),
                       "similarity_score": match.get("similarity_score", ""),
                       "match_explanation": match.get("explanation", ""),
                       "has_explicit_mention_in_chunk": match.get("has_explicit_mention", False)
                   })
                   writer.writerow(row)
           
       logging.info(f"Enhanced file analysis with 70+ fields exported to CSV: {csv_path}")
       return True
       
   except Exception as e:
       logging.error(f"Error exporting enhanced analysis to CSV: {e}", exc_info=True)
       return False

def process_solicitation_folder(
    solicitation_folder: Path, client: BedrockClient, db: Any,
    section_508_chunks: list, standards_text: str, output_dir: Path = None,
    model_ids: Dict[str, str] = None,
    enable_rag_database: bool = False, 
    database_connection_string: str = None 
) -> Dict[str, Any]:
    if not solicitation_folder.exists() or not solicitation_folder.is_dir():
        logger.error(f"Solicitation folder not found or is not a directory: {solicitation_folder}")
        return {}

    solicitation_id = solicitation_folder.name
    logger.info(f"Processing solicitation: {solicitation_id} using enhanced BedrockClient and vector matching")
    all_files = list(solicitation_folder.glob("**/*.pdf")) + list(solicitation_folder.glob("**/*.txt"))
    if not all_files:
        logger.warning(f"No PDF or TXT files found in {solicitation_folder}")
        return {"solicitation_id": solicitation_id, "files_processed": 0, "is_compliant": False, "error": "No analyzable files found"}

    file_analyses: List[Dict[str, Any]] = []
    for file_path_obj in all_files:
        file_path_str = str(file_path_obj)
        try:
            file_analysis = process_single_file(file_path_str, client, db, section_508_chunks, standards_text, model_ids)
            if file_analysis and isinstance(file_analysis, dict): 
                file_analyses.append(file_analysis)
            else:
                logger.warning(f"Skipping incomplete analysis for {file_path_str}")
                file_analyses.append({
                    "file_name": file_path_obj.name, 
                    "path": file_path_str, 
                    "is_508_applicable": False, 
                    "is_compliant": False, 
                    "error": "Analysis produced invalid results",
                    "website_source": "Unknown",
                    "is_cots_product": False,
                    "file_quality_metrics": {"average_match_quality": 0.0},
                    "processing_stats": {"processing_time_ms": 0}
                })
        except Exception as e:
            logger.error(f"Error processing file {file_path_str} in folder {solicitation_id}: {e}", exc_info=True)
            file_analyses.append({
                "file_name": file_path_obj.name, 
                "path": file_path_str, 
                "is_508_applicable": False, 
                "is_compliant": False, 
                "error": f"Processing error: {str(e)}",
                "website_source": "Unknown",
                "is_cots_product": False,
                "file_quality_metrics": {"average_match_quality": 0.0},
                "processing_stats": {"processing_time_ms": 0}
            })

    result = {}
    if enable_rag_database and RAG_DATABASE_AVAILABLE:
        try:
            logger.info("🗄️ Storing complete solicitation analysis in RAG database...")
            rag_writer = create_rag_data_writer(database_connection_string)

            ai_summary = None
            try:
                ai_summary = client.generate_solicitation_summary_analysis(
                    individual_file_analyses=file_analyses,
                    solicitation_id=solicitation_id,
                    model_id=model_ids.get('summary', DEFAULT_SUMMARY_MODEL_ID)
                )
                logger.info("✅ AI summary generated for RAG database")
            except Exception as e:
                logger.warning(f"Could not generate AI summary for RAG database: {e}")

            website_sources = {}
            for f in file_analyses:
                source = f.get("website_source", "Unknown")
                website_sources[source] = website_sources.get(source, 0) + 1

            rag_solicitation_uuid = rag_writer.store_solicitation_analysis(
                solicitation_id=solicitation_id,
                individual_analyses=file_analyses,
                ai_summary=ai_summary,
                metadata={
                    'website_source': max(website_sources, key=website_sources.get, default='UNKNOWN'),
                    'title': solicitation_id,
                    'agency': 'Unknown'
                }
            )

            rag_writer.close()
            result['rag_database'] = {
                'stored': True,
                'solicitation_uuid': rag_solicitation_uuid,
                'documents_stored': len(file_analyses),
                'ai_summary_included': ai_summary is not None
            }
            logger.info(f"✅ Solicitation {solicitation_id} stored in RAG database (UUID: {rag_solicitation_uuid})")

        except Exception as e:
            logger.error(f"Failed to store solicitation in RAG database: {e}", exc_info=True)
            result['rag_database'] = {
                'stored': False,
                'error': str(e)
            }
    else:
        result['rag_database'] = {
            'stored': False,
            'reason': 'RAG database disabled or not available'
        }

    if not file_analyses:
        logger.error(f"No valid file analyses for {solicitation_folder}")
        return {"solicitation_id": solicitation_id, "files_processed": 0, "error": "No valid file analyses"}

    global _last_file_analyses
    _last_file_analyses = file_analyses
    effective_output_dir = output_dir if output_dir else solicitation_folder
    effective_output_dir.mkdir(parents=True, exist_ok=True)

    # ENHANCED: Add solicitation-level consistency analysis
    logger.info(f"Performing enhanced solicitation-level consistency analysis for {len(file_analyses)} files")
    solicitation_context = resolve_solicitation_inconsistencies(file_analyses)
   
    # Enhance each individual analysis with solicitation context
    enhanced_file_analyses = []
    for analysis in file_analyses:
       enhanced_analysis = enhance_individual_analysis(analysis, solicitation_context)
       enhanced_file_analyses.append(enhanced_analysis)
   
   # Update the file_analyses list with enhanced versions
    file_analyses = enhanced_file_analyses

   # Generate individual PDF reports
    for analysis in file_analyses:
        try:
            if "error" not in analysis:
               file_name_stem = Path(analysis.get("file_name", "unknown_file")).stem
               report_file_name = f"{file_name_stem}_508_report.pdf"
               individual_report_path = effective_output_dir / report_file_name
               generate_individual_pdf_report(analysis, str(individual_report_path))
               analysis['report_path'] = str(individual_report_path)
        except Exception as e:
           logger.error(f"Error generating individual PDF for {analysis.get('file_name', 'unknown')}: {e}", exc_info=True)
           analysis['report_path'] = "Individual report generation failed"

   # Generate consolidated report
    try:
       consolidated_report_path_obj = effective_output_dir / f"{solicitation_id}_consolidated_508_report.pdf"
       report_generated = generate_consolidated_pdf_report(
           solicitation_id,
           file_analyses,
           str(consolidated_report_path_obj),
           client
       )
       final_report_path = str(consolidated_report_path_obj) if report_generated else "Consolidated report generation failed"
    except Exception as e:
       logger.error(f"Error generating consolidated report for {solicitation_id}: {e}", exc_info=True)
       final_report_path = "Error generating consolidated report"

   # Calculate enhanced overall statistics
    try:
       files_processed_count = len(file_analyses)
       applicable_count = sum(1 for f in file_analyses if f.get("is_508_applicable", False))
       compliant_count = sum(1 for f in file_analyses if f.get("is_508_applicable", False) and f.get("is_compliant", False))
       total_matches_count = sum(f.get("matches_found", 0) for f in file_analyses)
       
       # Enhanced statistics with new features
       cots_count = sum(1 for f in file_analyses if f.get("is_cots_product", False))
       alternative_regs_count = sum(1 for f in file_analyses if f.get("alternative_accessibility_regs", []))
       false_positives_count = sum(1 for f in file_analyses if f.get("false_positives_filtered", []))
       
       # Enhanced quality metrics
       avg_quality_scores = [f.get("file_quality_metrics", {}).get("average_match_quality", 0) for f in file_analyses]
       overall_avg_quality = sum(avg_quality_scores) / max(len(avg_quality_scores), 1)
       
       high_quality_files = sum(1 for f in file_analyses if f.get("file_quality_metrics", {}).get("average_match_quality", 0) >= 0.8)
       
       # Processing efficiency metrics
       total_processing_time = sum(f.get("processing_stats", {}).get("processing_time_ms", 0) for f in file_analyses)
       avg_processing_time = total_processing_time / max(files_processed_count, 1)
       
       # Enhanced consistency metrics
       consistency_conflicts = solicitation_context.get('consistency_conflicts', False)
       avg_consistency_score = sum(f.get('consistency_score', 0) for f in file_analyses) / len(file_analyses) if file_analyses else 0
       
       # Website source breakdown
       website_sources = {}
       document_types = {}
       for f in file_analyses:
           source = f.get("website_source", "Unknown")
           website_sources[source] = website_sources.get(source, 0) + 1
           
           doc_type = f.get("document_type", "Unknown")
           document_types[doc_type] = document_types.get(doc_type, 0) + 1

       # Enhanced compliance status determination
       overall_compliance_status = "N/A"
       is_overall_compliant = False

       if applicable_count > 0:
           # Check for any non-compliant applicable files
           if any(f.get("is_508_applicable", False) and not f.get("is_compliant", False) for f in file_analyses):
               overall_compliance_status = "NON-COMPLIANT"
               is_overall_compliant = False
           elif compliant_count == applicable_count:
               overall_compliance_status = "COMPLIANT"
               is_overall_compliant = True
           elif compliant_count > 0:
               overall_compliance_status = "PARTIALLY COMPLIANT"
               is_overall_compliant = False
           else:
               overall_compliance_status = "NON-COMPLIANT"
               is_overall_compliant = False
       else:
           overall_compliance_status = "N/A"
           is_overall_compliant = False

       return {
           "solicitation_id": solicitation_id,
           "files_processed": files_processed_count,
           "applicable_count": applicable_count,
           "compliant_count": compliant_count,
           "total_matches": total_matches_count,
           "is_compliant": is_overall_compliant,
           "compliance_status": overall_compliance_status,
           "consolidated_report_path": final_report_path,
           
           # Enhanced statistics
           "cots_products_count": cots_count,
           "alternative_regs_count": alternative_regs_count,
           "false_positives_filtered_count": false_positives_count,
           "website_source_breakdown": website_sources,
           "document_type_breakdown": document_types,
           
           # Enhanced quality metrics
           "overall_average_quality": round(overall_avg_quality, 3),
           "high_quality_files_count": high_quality_files,
           "average_processing_time_ms": round(avg_processing_time, 2),
           "total_processing_time_ms": total_processing_time,
           
           # Solicitation-level consistency analysis
           "solicitation_context": solicitation_context,
           "consistency_conflicts": consistency_conflicts,
           "average_consistency_score": round(avg_consistency_score, 2),
           
           "individual_file_analyses": file_analyses
       }
    except Exception as e:
       logger.error(f"Error calculating enhanced summary statistics for {solicitation_id}: {e}", exc_info=True)
       return {"solicitation_id": solicitation_id, "files_processed": len(file_analyses), "error": f"Error calculating statistics: {str(e)}"}

def process_batch_folders(
   root_folder: Path, client: BedrockClient, db: Any,
   section_508_chunks: list, standards_text: str, csv_output: Path,
   model_ids: Dict[str, str] = None
) -> int:
   global _last_file_analyses
   root_path = Path(root_folder)
   if not root_path.is_dir():
       logger.error(f"Root folder not found: {root_folder}")
       return 0
   
   solicitation_folders: List[Path] = []
   month_pattern = re.compile(r"new_[a-z]{3}_attachments", re.IGNORECASE)
   month_folders = [d for d in root_path.iterdir() if d.is_dir() and month_pattern.search(d.name)]

   if month_folders:
       logger.info(f"Found month-based subfolders: {[mf.name for mf in month_folders]}. Processing solicitations within these.")
       for month_folder in month_folders:
           solicitation_folders.extend([d for d in month_folder.iterdir() if d.is_dir()])
   else:
       logger.info(f"No month-based subfolders found in {root_path}. Processing direct subfolders as solicitations.")
       solicitation_folders.extend([d for d in root_path.iterdir() if d.is_dir()])

   if not solicitation_folders:
       logger.warning(f"No solicitation folders found in {root_folder}")
       return 0
       
   logger.info(f"Found {len(solicitation_folders)} solicitation folders to process with enhanced analysis.")

   # Enhanced CSV fieldnames with all new features
   csv_fieldnames = [
       "solicitation_id", "files_processed", "applicable_count", "compliant_count", 
       "total_matches", "compliance_status", "is_compliant", "consolidated_report_path",
       
       # Enhanced statistics
       "cots_products_count", "alternative_regs_count", "false_positives_filtered_count",
       "website_source_breakdown", "document_type_breakdown",
       
       # Enhanced quality metrics
       "overall_average_quality", "high_quality_files_count", "average_processing_time_ms",
       "total_processing_time_ms", "consistency_conflicts", "average_consistency_score"
   ]
   
   csv_output.parent.mkdir(parents=True, exist_ok=True)
   write_header = not csv_output.exists() or csv_output.stat().st_size == 0

   with open(csv_output, "w", newline="", encoding="utf-8") as f:
       writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
       if write_header:
           writer.writeheader()
       total_solicitations_processed_successfully = 0
       for sol_folder in solicitation_folders:
           try:
               _last_file_analyses = []
               logger.info(f"Starting enhanced batch processing for solicitation folder: {sol_folder.name}")
               result = process_solicitation_folder(
                   sol_folder, client, db, section_508_chunks, standards_text, 
                   output_dir=sol_folder, model_ids=model_ids,enable_rag_database=args.save_to_database,database_connection_string=args.database_url
               )
               if result and "error" not in result:
                   csv_row = {
                       "solicitation_id": result.get("solicitation_id", ""),
                       "files_processed": result.get("files_processed", 0),
                       "applicable_count": result.get("applicable_count", 0),
                       "compliant_count": result.get("compliant_count", 0),
                       "total_matches": result.get("total_matches", 0),
                       "compliance_status": result.get("compliance_status", ""),
                       "is_compliant": result.get("is_compliant", False),
                       "consolidated_report_path": result.get("consolidated_report_path", ""),
                       
                       # Enhanced fields
                       "cots_products_count": result.get("cots_products_count", 0),
                       "alternative_regs_count": result.get("alternative_regs_count", 0),
                       "false_positives_filtered_count": result.get("false_positives_filtered_count", 0),
                       "website_source_breakdown": str(result.get("website_source_breakdown", {})),
                       "document_type_breakdown": str(result.get("document_type_breakdown", {})),
                       
                       # Enhanced quality metrics
                       "overall_average_quality": result.get("overall_average_quality", 0.0),
                       "high_quality_files_count": result.get("high_quality_files_count", 0),
                       "average_processing_time_ms": result.get("average_processing_time_ms", 0.0),
                       "total_processing_time_ms": result.get("total_processing_time_ms", 0),
                       "consistency_conflicts": result.get("consistency_conflicts", False),
                       "average_consistency_score": result.get("average_consistency_score", 0.0)
                   }
                   writer.writerow(csv_row)
                   total_solicitations_processed_successfully += 1
               elif result and "error" in result:
                   logger.error(f"Skipping CSV write for {sol_folder.name} due to processing error: {result['error']}")
                   writer.writerow({
                       "solicitation_id": sol_folder.name,
                       "files_processed": result.get("files_processed", 0),
                       "compliance_status": "ERROR",
                       "website_source_breakdown": "ERROR: " + result.get("error", "Unknown error")
                   })
               else:
                   logger.warning(f"No result or empty result for {sol_folder.name}, skipping CSV write.")
           except Exception as e:
               logger.error(f"Critical error processing solicitation folder {sol_folder.name} in batch: {e}", exc_info=True)
               writer.writerow({
                   "solicitation_id": sol_folder.name,
                   "compliance_status": "CRITICAL_ERROR",
                   "website_source_breakdown": "CRITICAL_ERROR: " + str(e)
               })
   
   logger.info(f"✅ Total solicitations processed with enhanced analysis: {total_solicitations_processed_successfully} out of {len(solicitation_folders)}")
   logger.info(f"✅ Enhanced batch results summary saved to: {csv_output}")
   return total_solicitations_processed_successfully

def create_file_analysis_base_row(analysis: Dict[str, Any], solicitation_id: str) -> Dict[str, Any]:
    """Create base row data for individual file analysis."""
    # Get compliance details for conflict resolution fields
    compliance_details = analysis.get("compliance_details", {})
    
    # Get quality metrics
    file_quality_metrics = analysis.get("file_quality_metrics", {})
    processing_stats = analysis.get("processing_stats", {})
    overall_compliance_score = analysis.get("overall_compliance_score", {})
    
    return {
        'solicitation_id': solicitation_id,
        'file_name': analysis.get('file_name', ''),
        'file_path': analysis.get('path', ''),
        'file_size_mb': analysis.get('file_size_mb', ''),
        'modification_date': analysis.get('modification_date', ''),
        'is_508_applicable': analysis.get('is_508_applicable', False),
        'confidence_score': analysis.get('confidence_score', 0),
        'is_compliant': analysis.get('is_compliant', False),
        'has_explicit_508_mention': analysis.get('has_explicit_508_mention', False),
        'matches_found': analysis.get('matches_found', 0),
        'match_strength': analysis.get('match_strength', ''),
        'vector_match_strength': analysis.get('vector_match_strength', ''),
        'is_discussing_508': analysis.get('is_discussing_508', False),
        'is_physical_only': analysis.get('is_physical_only', False),
        'website_source': analysis.get('website_source', 'Unknown'),
        'is_cots_product': analysis.get('is_cots_product', False),
        'alternative_accessibility_regs': ', '.join(analysis.get('alternative_accessibility_regs', [])),
        'false_positives_filtered': ', '.join(analysis.get('false_positives_filtered', [])),
        'document_type': analysis.get('document_type', 'Unknown'),
        'solicitation_primary_purpose': analysis.get('solicitation_primary_purpose', 'Unknown'),
        'consistency_score': analysis.get('consistency_score', 0.0),
        'total_files_in_solicitation': analysis.get('total_files_in_solicitation', 1),
        'ict_complexity': analysis.get('ict_complexity', 'Simple'),
        'accessibility_risk_level': analysis.get('accessibility_risk_level', 'Low'),
        'confidence_level': analysis.get('confidence_level', 'Low'),
        'hardware_component': analysis.get('hardware_component', 'No'),
        'software_component': analysis.get('software_component', 'No'),
        'vendor_responsibility_level': analysis.get('vendor_responsibility_level', 'Standard'),
        'specific_508_standards_applicable': analysis.get('specific_508_standards_applicable', 'None identified'),
        'recommended_overall_applicability': analysis.get('recommended_overall_applicability', False),
        'conflict_resolution_notes': analysis.get('conflict_resolution_notes', ''),
        'applicable_ict_types': ", ".join([ict for ict, value in analysis.get("ict_analysis", {}).get("ict_types", {}).items() if value]),
        'ict_explanation': analysis.get('ict_explanation', ''),
        'compliance_explanation': analysis.get('compliance_explanation', ''),
        'applicability_explanation': analysis.get('applicability_explanation', ''),
        'recommendations': ' | '.join(analysis.get('recommendations', [])),
        'key_standards_matched': ', '.join(analysis.get('key_standards', [])),
        'analysis_completeness': analysis.get('analysis_completeness', 'Complete'),
        'text_quality_score': analysis.get('text_quality_score', 0.0),
        'analysis_version': analysis.get('analysis_version', '2.0_enhanced'),
        
        # Enhanced conflict resolution fields
        'applicability_conflict_detected': compliance_details.get('applicability_conflict_detected', False),
        'applicability_resolution_method': compliance_details.get('applicability_resolution_method', 'original_assessment'),
        'applicability_override_reason': compliance_details.get('applicability_override_reason', ''),
        'compliance_conflict_detected': compliance_details.get('compliance_conflict_detected', False),
        'compliance_resolution_method': compliance_details.get('compliance_resolution_method', 'standard_logic'),
        'compliance_decision_reasoning': compliance_details.get('compliance_decision_reasoning', ''),
        'meaningful_matches_count': compliance_details.get('meaningful_matches_count', 0),
        'high_quality_meaningful_matches_count': compliance_details.get('high_quality_meaningful_matches_count', 0),
        'explicit_accessibility_matches_count': compliance_details.get('explicit_accessibility_matches_count', 0),
        'compliance_language_matches_count': compliance_details.get('compliance_language_matches_count', 0),
        'original_is_508_applicable': compliance_details.get('original_is_508_applicable', False),
        'original_applicability_explanation': compliance_details.get('original_applicability_explanation', ''),
        
        # Enhanced quality metrics
        'average_match_quality': file_quality_metrics.get('average_match_quality', 0.0),
        'high_quality_matches_count': file_quality_metrics.get('high_quality_matches_count', 0),
        'meaningful_matches_ratio': file_quality_metrics.get('meaningful_matches_ratio', 0.0),
        'false_positive_matches_filtered': file_quality_metrics.get('false_positive_matches_filtered', 0),
        'explicit_mentions_count': file_quality_metrics.get('explicit_mentions_count', 0),
        'compliance_language_count': file_quality_metrics.get('compliance_language_count', 0),
        'average_ict_relevance': file_quality_metrics.get('average_ict_relevance', 0.0),
        'processing_time_ms': processing_stats.get('processing_time_ms', 0),
        'total_chunks_processed': processing_stats.get('total_chunks_processed', 0),
        'chunks_filtered_out': processing_stats.get('chunks_filtered_out', 0),
        'filtering_efficiency_ratio': processing_stats.get('filtering_efficiency_ratio', 0.0),
        'overall_compliance_score': overall_compliance_score.get('overall_score', 0.0),
        'compliance_confidence': overall_compliance_score.get('confidence', 'low'),
        'compliance_assessment': overall_compliance_score.get('assessment', 'no_matches'),
        'url': analysis.get('url', '')
    }

def get_match_specific_fields(match: Dict[str, Any]) -> Dict[str, Any]:
    """Get match-specific fields for individual file rows."""
    return {
        # Enhanced match quality fields
        'match_quality_score': match.get('match_quality_score', ''),
        'chunk_relevance_category': match.get('chunk_relevance_category', ''),
        'chunk_relevance_confidence': match.get('chunk_relevance_confidence', ''),
        'is_meaningful_match': match.get('is_meaningful_match', ''),
        'llm_validation_reasoning': match.get('llm_validation_reasoning', ''),
        'false_positive_likelihood': match.get('false_positive_likelihood', ''),
        
        # Enhanced similarity metrics
        'base_similarity_score': match.get('base_similarity_score', match.get('similarity_score', '')),
        'enhanced_similarity_score': match.get('enhanced_similarity_score', ''),
        'similarity_boost_factor': match.get('similarity_boost_factor', ''),
        'explicit_accessibility_mention': match.get('explicit_accessibility_mention', ''),
        'accessibility_terms_found': match.get('accessibility_terms_found', ''),
        'compliance_language_detected': match.get('compliance_language_detected', ''),
        
        # Standard classification
        'matched_standard_category': match.get('matched_standard_category', ''),
        'specific_508_section': match.get('specific_508_section', ''),
        'wcag_level_mentioned': match.get('wcag_level_mentioned', ''),
        'compliance_relationship_type': match.get('compliance_relationship_type', ''),
        
        # Enhanced explanations
        'explanation_quality_score': match.get('explanation_quality_score', ''),
        'explanation_category': match.get('explanation_category', ''),
        'compliance_implication': match.get('compliance_implication', ''),
        'vendor_responsibility_level_detailed': match.get('vendor_responsibility_level', ''),
        
        # False positive analysis
        'false_positive_pattern_matched': match.get('false_positive_pattern_matched', ''),
        'kaspersky_clause_detected': match.get('kaspersky_clause_detected', ''),
        'admin_language_detected': match.get('admin_language_detected', ''),
        'contract_boilerplate_detected': match.get('contract_boilerplate_detected', ''),
        
        # Context-aware scoring
        'document_section_weight': match.get('document_section_weight', ''),
        'ict_relevance_score': match.get('ict_relevance_score', ''),
        'navy_parts_indicator_score': match.get('navy_parts_indicator_score', ''),
        'cots_context_adjustment': match.get('cots_context_adjustment', ''),
        
        # Processing metadata
        'chunk_processing_time_ms': match.get('chunk_processing_time_ms', ''),
        
        # Match details (audit trail)
        "match_index": match.get("chunk_index", ""),
        "chunk_text": match.get("chunk_text", ""),
        "matched_standard": match.get("matched_standard", ""),
        "similarity_score": match.get("similarity_score", ""),
        "match_explanation": match.get("explanation", ""),
        "has_explicit_mention_in_chunk": match.get("has_explicit_mention", False)
    }

def get_empty_match_fields() -> Dict[str, Any]:
    """Get empty match fields for files with no matches."""
    return {
        # Enhanced match quality fields (empty)
        'match_quality_score': '', 'chunk_relevance_category': '', 'chunk_relevance_confidence': '',
        'is_meaningful_match': '', 'llm_validation_reasoning': '', 'false_positive_likelihood': '',
        
        # Enhanced similarity metrics (empty)
        'base_similarity_score': '', 'enhanced_similarity_score': '', 'similarity_boost_factor': '',
        'explicit_accessibility_mention': '', 'accessibility_terms_found': '', 'compliance_language_detected': '',
        
        # Standard classification (empty)
        'matched_standard_category': '', 'specific_508_section': '', 'wcag_level_mentioned': '',
        'compliance_relationship_type': '',
        
        # Enhanced explanations (empty)
        'explanation_quality_score': '', 'explanation_category': '', 'compliance_implication': '',
        'vendor_responsibility_level_detailed': '',
        
        # False positive analysis (empty)
        'false_positive_pattern_matched': '', 'kaspersky_clause_detected': '',
        'admin_language_detected': '', 'contract_boilerplate_detected': '',
        
        # Context-aware scoring (empty)
        'document_section_weight': '', 'ict_relevance_score': '', 'navy_parts_indicator_score': '',
        'cots_context_adjustment': '',
        
        # Processing metadata (empty)
        'chunk_processing_time_ms': '',
        
        # Match details (empty)
        "match_index": "", "chunk_text": "NO MATCHES", "matched_standard": "",
        "similarity_score": "", "match_explanation": "", "has_explicit_mention_in_chunk": ""
    }

def get_empty_solicitation_fields() -> Dict[str, Any]:
    """Get empty solicitation fields for individual file rows."""
    return {
        'solicitation_applicable': '', 'solicitation_compliant': '', 'conflicts_detected': '',
        'conflict_resolution_summary': '', 'procurement_type': '', 'procurement_complexity': '',
        'primary_ict_types': '', 'has_cots_products': '', 'explicit_508_coverage': '',
        'solicitation_explanation': '', 'key_findings': '', 'priority_recommendations': '',
        'vendor_responsibilities': '', 'file_consistency_assessment': '', 'overall_risk_level': '',
        'recommended_actions': ''
    }

def create_solicitation_summary_row(ai_summary: Dict[str, Any], 
                                   individual_analyses: List[Dict[str, Any]], 
                                   solicitation_id: str) -> Dict[str, Any]:
    """Create solicitation summary row from AI analysis."""
    
    # Business rules override AI decisions
    any_applicable = any(f.get('is_508_applicable', False) for f in individual_analyses)
    any_compliant = any(f.get('is_compliant', False) for f in individual_analyses)
    
    # Aggregate file-level results
    any_hardware = any(f.get('hardware_component') == 'Yes' for f in individual_analyses)
    any_software = any(f.get('software_component') == 'Yes' for f in individual_analyses)
    any_cots = any(f.get('is_cots_product', False) for f in individual_analyses)
    any_explicit_mention = any(f.get('has_explicit_508_mention', False) for f in individual_analyses)
    
    # Calculate accurate statistics from file data
    unique_files = len(set(f.get('file_name', '') for f in individual_analyses if f.get('file_name')))
    total_matches = sum(f.get('matches_found', 0) for f in individual_analyses)
    total_size = sum(float(f.get('file_size_mb', 0) or 0) for f in individual_analyses)
    
    # Aggregate website sources
    website_sources = [f.get('website_source', 'Unknown') for f in individual_analyses]
    primary_website = max(set(website_sources), key=website_sources.count) if website_sources else 'Unknown'
    
    # Aggregate ICT types from file-level analysis
    all_ict_types = set()
    for analysis in individual_analyses:
        ict_analysis = analysis.get("ict_analysis", {})
        ict_types = ict_analysis.get("ict_types", {})
        for ict_type, is_applicable in ict_types.items():
            if is_applicable:
                all_ict_types.add(ict_type)
    
    # Aggregate alternative regs
    all_alt_regs = set()
    for analysis in individual_analyses:
        alt_regs = analysis.get('alternative_accessibility_regs', [])
        if isinstance(alt_regs, list):
            all_alt_regs.update(alt_regs)
        elif isinstance(alt_regs, str) and alt_regs:
            all_alt_regs.update([alt_regs])
    
    # Calculate compliance statistics
    applicable_files = [f for f in individual_analyses if f.get('is_508_applicable', False)]
    compliant_files = [f for f in applicable_files if f.get('is_compliant', False)]
    
    # Create field-specific explanations
    if all_ict_types:
        ict_explanation = f"Solicitation-wide ICT analysis identified: {', '.join(sorted(all_ict_types))}. Components detected: Hardware ({any_hardware}), Software ({any_software}), COTS products ({any_cots}). Analysis based on {unique_files} files."
    else:
        ict_explanation = f"No ICT components identified across {unique_files} files. Hardware: {any_hardware}, Software: {any_software}, COTS: {any_cots}."
    
    if not any_applicable:
        compliance_explanation = f"Not applicable - No Electronic Information Technology (EIT) requirements identified across {unique_files} files."
    elif any_compliant:
        compliance_explanation = f"Compliant - {len(compliant_files)} out of {len(applicable_files)} applicable files meet Section 508 requirements. Total matches found: {total_matches}."
        if any_explicit_mention:
            compliance_explanation += " Explicit Section 508 requirements identified."
        if all_alt_regs:
            compliance_explanation += f" Alternative accessibility regulations found: {', '.join(sorted(all_alt_regs))}."
    else:
        compliance_explanation = f"Non-compliant - {len(applicable_files)} files are applicable but none meet Section 508 requirements. Missing accessibility specifications for EIT procurement."
    
    if any_applicable:
        applicability_explanation = f"Section 508 applicable - {len(applicable_files)} out of {unique_files} files contain Electronic & Information Technology requirements. ICT types: {', '.join(sorted(all_ict_types)) if all_ict_types else 'Mixed components'}."
        if any_software:
            applicability_explanation += " Software components identified requiring accessibility compliance."
        if any_cots:
            applicability_explanation += " COTS products requiring vendor accessibility responsibilities."
    else:
        applicability_explanation = f"Section 508 not applicable - Analysis of {unique_files} files found no Electronic & Information Technology (EIT) components requiring accessibility compliance. Procurement appears to be for {ai_summary.get('procurement_type', 'non-ICT items')}."

    return {
        'solicitation_id': solicitation_id,
        'row_type': 'solicitation_summary',
        'file_name': f"🤖 AI SOLICITATION ANALYSIS: {solicitation_id} ({unique_files} files)",
        'file_path': f"AI_SUMMARY/{solicitation_id}",
        'file_size_mb': f"{total_size:.1f}",
        'modification_date': time.strftime('%Y-%m-%d'),
        
        # Business rules (override AI decisions)
        'is_508_applicable': any_applicable,
        'is_compliant': any_compliant,
        'confidence_score': 10,  # AI analysis is always high confidence
        
        # Aggregated file results
        'has_explicit_508_mention': any_explicit_mention,
        'matches_found': total_matches,
        'total_files_in_solicitation': unique_files,
        'hardware_component': 'Yes' if any_hardware else 'No',
        'software_component': 'Yes' if any_software else 'No',
        'is_cots_product': any_cots,
        'website_source': primary_website,
        'alternative_accessibility_regs': ', '.join(sorted(all_alt_regs)) if all_alt_regs else '',
        
        'match_strength': 'AI_SOLICITATION_ASSESSMENT',
        'vector_match_strength': f"AI Analysis: {total_matches} total matches across {unique_files} files",
        'is_discussing_508': any_explicit_mention,
        'is_physical_only': False,
        'false_positives_filtered': '',
        'document_type': 'AI Solicitation Summary',
        'solicitation_primary_purpose': ai_summary.get('procurement_type', 'Unknown'),
        'consistency_score': 1.0 if not ai_summary.get('conflicts_detected', False) else 0.5,
        'ict_complexity': ai_summary.get('procurement_complexity', 'Unknown'),
        'accessibility_risk_level': ai_summary.get('overall_risk_level', 'Unknown'),
        'confidence_level': 'AI_High',
        
        # Aggregated ICT types
        'applicable_ict_types': ', '.join(sorted(all_ict_types)) if all_ict_types else '',
        'specific_508_standards_applicable': ', '.join(sorted(all_ict_types)) if all_ict_types else 'None identified',
        
        'vendor_responsibility_level': 'High' if any_cots else 'Standard',
        'recommended_overall_applicability': any_applicable,
        'conflict_resolution_notes': ai_summary.get('conflict_resolution_summary', ''),
        
        # Field-specific explanations
        'ict_explanation': ict_explanation,
        'compliance_explanation': compliance_explanation,
        'applicability_explanation': applicability_explanation,
        
        'recommendations': ' | '.join(ai_summary.get('priority_recommendations', [])),
        'key_standards_matched': ', '.join(sorted(all_ict_types)) if all_ict_types else '',
        'analysis_completeness': 'AI Complete',
        'text_quality_score': 1.0,
        'analysis_version': ai_summary.get('analysis_version', '2.0_AI_summary'),
        
        # Empty conflict resolution fields for summary rows
        'applicability_conflict_detected': '', 'applicability_resolution_method': '',
        'applicability_override_reason': '', 'compliance_conflict_detected': '',
        'compliance_resolution_method': '', 'compliance_decision_reasoning': '',
        'meaningful_matches_count': '', 'high_quality_meaningful_matches_count': '',
        'explicit_accessibility_matches_count': '', 'compliance_language_matches_count': '',
        'original_is_508_applicable': '', 'original_applicability_explanation': '',
        
        # Empty match quality fields for summary rows
        'match_quality_score': '', 'chunk_relevance_category': '', 'chunk_relevance_confidence': '',
        'is_meaningful_match': any_applicable, 'llm_validation_reasoning': '',
        'false_positive_likelihood': '', 'base_similarity_score': '', 'enhanced_similarity_score': '',
        'similarity_boost_factor': '', 'explicit_accessibility_mention': '', 'accessibility_terms_found': '',
        'compliance_language_detected': '', 'matched_standard_category': '', 'specific_508_section': '',
        'wcag_level_mentioned': '', 'compliance_relationship_type': '', 'explanation_quality_score': '',
        'explanation_category': '', 'compliance_implication': '', 'vendor_responsibility_level_detailed': '',
        'false_positive_pattern_matched': '', 'kaspersky_clause_detected': '', 'admin_language_detected': '',
        'contract_boilerplate_detected': '', 'document_section_weight': '', 'ict_relevance_score': '',
        'navy_parts_indicator_score': '', 'cots_context_adjustment': '', 'chunk_processing_time_ms': '',
        'total_chunks_processed': '', 'chunks_filtered_out': '', 'filtering_efficiency_ratio': '',
        'average_match_quality': '', 'high_quality_matches_count': '', 'meaningful_matches_ratio': '',
        'false_positive_matches_filtered': '', 'explicit_mentions_count': '', 'compliance_language_count': '',
        'average_ict_relevance': '', 'processing_time_ms': '', 'overall_compliance_score': '',
        'compliance_confidence': '', 'compliance_assessment': '',
        
        # Business rules for solicitation-specific fields
        'solicitation_applicable': any_applicable,
        'solicitation_compliant': any_compliant,
        
        # Keep AI insights for analysis and recommendations
        'conflicts_detected': ai_summary.get('conflicts_detected', False),
        'conflict_resolution_summary': ai_summary.get('conflict_resolution_summary', ''),
        'procurement_type': ai_summary.get('procurement_type', ''),
        'procurement_complexity': ai_summary.get('procurement_complexity', ''),
        'primary_ict_types': ', '.join(sorted(all_ict_types)) if all_ict_types else '',
        'has_cots_products': any_cots,
        'explicit_508_coverage': any_explicit_mention,
        'solicitation_explanation': ai_summary.get('solicitation_explanation', ''),
        'key_findings': ' | '.join(ai_summary.get('key_findings', [])),
        'priority_recommendations': ' | '.join(ai_summary.get('priority_recommendations', [])),
        'vendor_responsibilities': ' | '.join(ai_summary.get('vendor_responsibilities', [])),
        'file_consistency_assessment': ai_summary.get('file_consistency_assessment', ''),
        'overall_risk_level': ai_summary.get('overall_risk_level', ''),
        'recommended_actions': ' | '.join(ai_summary.get('recommended_actions', [])),
        
        # Match fields for summary rows
        "match_index": "SOLICITATION_SUMMARY",
        "chunk_text": f"AI SOLICITATION SUMMARY: {total_matches} total matches across {unique_files} files",
        "matched_standard": "Solicitation-wide Section 508 analysis",
        "similarity_score": f"AI_Confidence: 1.0",
        "match_explanation": ai_summary.get('solicitation_explanation', ''),
        "has_explicit_mention_in_chunk": any_explicit_mention,
        "url": ""
    }

def create_error_summary_row(solicitation_id: str, individual_analyses: List[Dict[str, Any]], error_msg: str) -> Dict[str, Any]:
    """Create error summary row when AI analysis fails."""
    total_files = len(individual_analyses)
    total_size = sum(float(f.get('file_size_mb', 0) or 0) for f in individual_analyses)
    
    return {
        'solicitation_id': solicitation_id,
        'row_type': 'solicitation_summary',
        'file_name': f"❌ AI SUMMARY ERROR: {solicitation_id} ({total_files} files)",
        'file_path': f"AI_ERROR/{solicitation_id}",
        'file_size_mb': f"{total_size:.1f}",
        'modification_date': time.strftime('%Y-%m-%d'),
        'is_508_applicable': any(f.get('is_508_applicable', False) for f in individual_analyses),
        'is_compliant': any(f.get('is_compliant', False) for f in individual_analyses if f.get('is_508_applicable', False)),
        'solicitation_explanation': f"AI analysis failed: {error_msg}. Manual review required.",
        'conflict_resolution_summary': f"AI_ERROR: {error_msg}",
        'analysis_version': '2.0_AI_summary_ERROR',
        # Fill other fields with empty/default values
        **{field: '' for field in get_empty_solicitation_fields().keys()},
        **{field: '' for field in get_empty_match_fields().keys()}
    }

# Enhanced helper functions for processing

def pre_process_text_for_compliance(document_text: str) -> Tuple[str, Dict[str, Any]]:
   """
   Pre-process document text to identify context and filter false positives.
   
   Args:
       document_text: Raw document content
       
   Returns:
       Tuple[str, Dict[str, Any]]: (processed_text, preprocessing_metadata)
   """
   metadata = {
       "original_length": len(document_text),
       "website_source": "Unknown",
       "is_cots_product": False,
       "alternative_regs_found": [],
       "false_positives_removed": [],
       "navy_parts_indicators": 0
   }
   
   # Detect website source
   metadata["website_source"] = detect_website_source("", document_text)
   
   # Detect COTS product
   metadata["is_cots_product"] = is_cots_product(document_text)
   
   # Find alternative accessibility regulations
   metadata["alternative_regs_found"] = check_alternative_accessibility_regs(document_text)
   
   # Filter false positives
   processed_text, false_positives = filter_false_positive_triggers(document_text)
   metadata["false_positives_removed"] = false_positives
   
   # Count Navy parts indicators
   for pattern in NAVY_PARTS_INDICATORS:
       metadata["navy_parts_indicators"] += len(re.findall(pattern, document_text, re.IGNORECASE))
   
   metadata["processed_length"] = len(processed_text)
   
   logger.debug(f"Pre-processing complete: {metadata}")
   return processed_text, metadata

def resolve_solicitation_inconsistencies(file_analyses: List[Dict]) -> Dict:
   """
   Enhanced version: Resolve inconsistencies across files in the same solicitation.
   Now includes enhanced quality metrics and vector matching insights.
   
   Args:
       file_analyses: List of individual file analysis results
       
   Returns:
       Dictionary with solicitation-level consistency analysis
   """
   if not file_analyses:
       return {
           'solicitation_primary_purpose': 'Unknown',
           'consistency_conflicts': False,
           'recommended_overall_applicability': False,
           'conflict_resolution_notes': 'No files to analyze',
           'quality_consistency': 'N/A',
           'processing_efficiency': 0.0
       }
   
   # Collect all determinations
   applicability_votes = [f.get('is_508_applicable', False) for f in file_analyses]
   compliance_votes = [f.get('is_compliant', False) for f in file_analyses if f.get('is_508_applicable')]
   
   # Enhanced analysis with quality metrics
   hardware_mentions = 0
   software_mentions = 0
   interface_mentions = 0
   cots_count = 0
   
   # Collect quality metrics
   quality_scores = []
   processing_times = []
   match_counts = []
   
   for analysis in file_analyses:
       file_name = analysis.get('file_name', '').lower()
       explanation = analysis.get('applicability_explanation', '').lower()
       
       # Count hardware indicators
       if any(hw in file_name for hw in ['headset', 'hardware', 'device', 'equipment']):
           hardware_mentions += 1
       
       # Count software/interface indicators  
       if analysis.get('matches_found', 0) > 0 or 'software' in explanation:
           software_mentions += 1
           
       if 'interface' in explanation or 'digital' in explanation:
           interface_mentions += 1
           
       if analysis.get('is_cots_product', False):
           cots_count += 1
       
       # Collect enhanced metrics
       file_quality = analysis.get('file_quality_metrics', {})
       quality_scores.append(file_quality.get('average_match_quality', 0))
       
       processing_stats = analysis.get('processing_stats', {})
       processing_times.append(processing_stats.get('processing_time_ms', 0))
       
       match_counts.append(analysis.get('matches_found', 0))
   
   # Determine primary purpose based on evidence
   total_files = len(file_analyses)
   hardware_ratio = hardware_mentions / total_files if total_files > 0 else 0
   software_ratio = software_mentions / total_files if total_files > 0 else 0
   
   # Enhanced purpose determination using quality metrics
   avg_quality = sum(quality_scores) / max(len(quality_scores), 1)
   avg_matches = sum(match_counts) / max(len(match_counts), 1)
   
   if hardware_ratio > 0.7 and software_ratio < 0.3 and avg_matches < 1:
       primary_purpose = "Physical Hardware with Basic Digital Interface"
       recommended_applicability = interface_mentions > 0 and software_mentions > hardware_mentions
   elif software_ratio > 0.7 or avg_matches >= 3:
       primary_purpose = "ICT System/Software"
       recommended_applicability = True
   elif cots_count > 0:
       primary_purpose = "COTS Product with Mixed Components"
       recommended_applicability = True
   elif avg_quality >= 0.6:
       primary_purpose = "ICT Components with Accessibility Requirements"
       recommended_applicability = True
   else:
       primary_purpose = "Mixed ICT Components"
       recommended_applicability = any(applicability_votes)
   
   # Enhanced conflict detection
   has_conflicts = len(set(applicability_votes)) > 1
   quality_variance = max(quality_scores) - min(quality_scores) if quality_scores else 0
   has_quality_conflicts = quality_variance > 0.5
   
   # Generate enhanced resolution notes
   if has_conflicts:
       conflict_notes = f"Resolved conflicts: {applicability_votes.count(True)} files applicable, {applicability_votes.count(False)} not applicable. "
       conflict_notes += f"Primary purpose: {primary_purpose}. "
       conflict_notes += f"Average match quality: {avg_quality:.2f}. "
       if recommended_applicability:
           conflict_notes += "Recommended applicable due to digital interface requirements and quality analysis."
       else:
           conflict_notes += "Recommended not applicable - basic hardware with minimal digital interface."
   else:
       conflict_notes = f"Consistent determination across all files. Primary purpose: {primary_purpose}. Quality score: {avg_quality:.2f}."
   
   # Quality consistency assessment
   if has_quality_conflicts:
       quality_consistency = "Inconsistent"
   elif avg_quality >= 0.7:
       quality_consistency = "High"
   elif avg_quality >= 0.4:
       quality_consistency = "Medium"
   else:
       quality_consistency = "Low"
   
   # Processing efficiency
   avg_processing_time = sum(processing_times) / max(len(processing_times), 1)
   processing_efficiency = 1.0 / (1.0 + avg_processing_time / 1000.0)  # Normalized efficiency score
   
   return {
       'solicitation_primary_purpose': primary_purpose,
       'consistency_conflicts': has_conflicts,
       'recommended_overall_applicability': recommended_applicability,
       'conflict_resolution_notes': conflict_notes,
       'hardware_ratio': hardware_ratio,
       'software_ratio': software_ratio,
       'cots_products_count': cots_count,
       'total_files_analyzed': total_files,
       
       # Enhanced metrics
       'average_quality_score': avg_quality,
       'quality_variance': quality_variance,
       'quality_consistency': quality_consistency,
       'average_matches_per_file': avg_matches,
       'processing_efficiency': processing_efficiency,
       'has_quality_conflicts': has_quality_conflicts
   }

def calculate_consistency_score(analysis: Dict, solicitation_context: Dict) -> float:
   """
   Enhanced version: Calculate how consistent this file's analysis is with the overall solicitation.
   Now includes quality and processing metrics.
   
   Returns:
       Float between 0.0 and 1.0 (1.0 = perfectly consistent)
   """
   individual_applicable = analysis.get('is_508_applicable', False)
   recommended_applicable = solicitation_context.get('recommended_overall_applicability', False)
   
   # Base consistency score
   if individual_applicable == recommended_applicable:
       base_score = 1.0
   else:
       base_score = 0.0
   
   # Adjust based on confidence and evidence
   confidence = analysis.get('confidence_score', 5) / 10.0  # Normalize to 0-1
   matches = min(analysis.get('matches_found', 0) / 5.0, 1.0)  # Cap at 5 matches
   
   # Enhanced: Include quality metrics
   file_quality = analysis.get('file_quality_metrics', {})
   quality_score = file_quality.get('average_match_quality', 0)
   
   # Enhanced: Include solicitation context quality
   solicitation_avg_quality = solicitation_context.get('average_quality_score', 0)
   quality_consistency = 1.0 - abs(quality_score - solicitation_avg_quality)
   
   # Weight the consistency score with enhanced factors
   final_score = (
       base_score * 0.5 +           # Applicability consistency
       confidence * 0.15 +          # Individual confidence
       matches * 0.1 +              # Match evidence
       quality_score * 0.15 +       # Individual quality
       quality_consistency * 0.1    # Quality consistency with solicitation
   )
   
   return round(final_score, 2)

def enhance_individual_analysis(analysis: Dict, solicitation_context: Dict) -> Dict:
   """
   Enhanced version: Enhance individual file analysis with solicitation-level context
   and all new quality metrics.
   """
   # Add enhanced context from compliance_patterns (if available)
   try:
       from compliance_patterns import get_enhanced_compliance_context
       
       file_path = analysis.get('path', '')
       enhanced_context = get_enhanced_compliance_context(
           analysis.get('full_text', ''), 
           file_path
       )
       
       analysis.update({
           'document_type': enhanced_context.get('document_type', 'Unknown'),
           'ict_complexity': enhanced_context.get('ict_complexity', 'Simple'),
           'accessibility_risk_level': enhanced_context.get('accessibility_risk_level', 'Low')
       })
   except ImportError:
       # Fallback if compliance_patterns not available
       analysis.update({
           'document_type': 'Unknown',
           'ict_complexity': 'Simple', 
           'accessibility_risk_level': 'Low'
       })
   
   # Enhanced file quality assessment
   file_quality = analysis.get('file_quality_metrics', {})
   avg_quality = file_quality.get('average_match_quality', 0)
   
   # Determine confidence level based on multiple factors
   confidence_score = analysis.get('confidence_score', 0)
   matches_found = analysis.get('matches_found', 0)
   
   if avg_quality >= 0.8 and confidence_score >= 7:
       confidence_level = 'High'
   elif avg_quality >= 0.6 and confidence_score >= 5:
       confidence_level = 'Medium'
   elif avg_quality >= 0.4 or confidence_score >= 3:
       confidence_level = 'Medium-Low'
   else:
       confidence_level = 'Low'
   
   # Enhanced component detection
   file_name_lower = analysis.get('file_name', '').lower()
   explanation_lower = analysis.get('applicability_explanation', '').lower()
   
   hardware_indicators = ['headset', 'hardware', 'device', 'equipment', 'gauge', 'sensor']
   software_indicators = ['software', 'application', 'system', 'platform', 'interface']
   
   hardware_detected = any(hw in file_name_lower for hw in hardware_indicators)
   software_detected = matches_found > 0 or any(sw in explanation_lower for sw in software_indicators)
   
   # Enhanced vendor responsibility assessment
   is_cots = analysis.get('is_cots_product', False)
   has_compliance_requirements = analysis.get('has_explicit_508_mention', False)
   
   if is_cots and has_compliance_requirements:
       vendor_responsibility = 'High'
   elif is_cots or has_compliance_requirements:
       vendor_responsibility = 'Medium'
   else:
       vendor_responsibility = 'Standard'
   
   # Add enhanced solicitation-level context
   analysis.update({
       'solicitation_primary_purpose': solicitation_context.get('solicitation_primary_purpose', 'Unknown'),
       'consistency_score': calculate_consistency_score(analysis, solicitation_context),
       'total_files_in_solicitation': solicitation_context.get('total_files_analyzed', 1),
       'recommended_overall_applicability': solicitation_context.get('recommended_overall_applicability', False),
       'conflict_resolution_notes': solicitation_context.get('conflict_resolution_notes', ''),
       
       # Enhanced analysis quality metrics
       'analysis_completeness': 'Complete' if matches_found >= 0 else 'Incomplete',
       'confidence_level': confidence_level,
       'text_quality_score': min(len(analysis.get('applicability_explanation', '')) / 100, 1.0),
       
       # Enhanced pattern detection
       'hardware_component': 'Yes' if hardware_detected else 'No',
       'software_component': 'Yes' if software_detected else 'No',
       'user_interface_complexity': analysis.get('ict_complexity', 'Simple'),
       
       # Enhanced compliance specifics
       'specific_508_standards_applicable': ', '.join(analysis.get('key_standards', [])) or 'None identified',
       'vendor_responsibility_level': vendor_responsibility,
       
       # Enhanced quality context
       'quality_vs_solicitation_avg': avg_quality - solicitation_context.get('average_quality_score', 0),
       'processing_efficiency_vs_avg': (
           analysis.get('processing_stats', {}).get('processing_time_ms', 0) - 
           solicitation_context.get('processing_efficiency', 0)
       ),
       
       # Enhanced metadata
       'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
       'analysis_version': '2.0_enhanced_vector_matching'
   })
   
   return analysis

def generate_comprehensive_compliance_summary(file_analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
   """
   Enhanced version: Generate a comprehensive compliance summary for a solicitation
   with all new quality and processing metrics.
   
   Args:
       file_analyses: List of individual file analysis results
       
   Returns:
       Dict[str, Any]: Comprehensive compliance summary
   """
   total_files = len(file_analyses)
   if total_files == 0:
       return {"error": "No file analyses provided"}
   
   # Basic counts
   applicable_files = [f for f in file_analyses if f.get("is_508_applicable", False)]
   compliant_files = [f for f in applicable_files if f.get("is_compliant", False)]
   
   # Enhanced analysis
   cots_files = [f for f in file_analyses if f.get("is_cots_product", False)]
   alt_reg_files = [f for f in file_analyses if f.get("alternative_accessibility_regs", [])]
   false_positive_files = [f for f in file_analyses if f.get("false_positives_filtered", [])]
   
   # Enhanced quality metrics
   quality_scores = [f.get('file_quality_metrics', {}).get('average_match_quality', 0) for f in file_analyses]
   high_quality_files = [f for f in file_analyses if f.get('file_quality_metrics', {}).get('average_match_quality', 0) >= 0.8]
   
   # Processing metrics
   processing_times = [f.get('processing_stats', {}).get('processing_time_ms', 0) for f in file_analyses]
   total_matches = sum(f.get('matches_found', 0) for f in file_analyses)
   
   # Website source breakdown
   source_breakdown = {}
   for analysis in file_analyses:
       source = analysis.get("website_source", "Unknown")
       source_breakdown[source] = source_breakdown.get(source, 0) + 1
   
   # Compliance patterns
   explicit_508_count = sum(1 for f in file_analyses if f.get("has_explicit_508_mention", False))
   alternative_reg_compliance = sum(1 for f in alt_reg_files if f.get("is_compliant", False))
   
   summary = {
       "total_files": total_files,
       "applicable_files": len(applicable_files),
       "compliant_files": len(compliant_files),
       "compliance_rate": len(compliant_files) / len(applicable_files) if applicable_files else 0,
       
       # Enhanced metrics
       "cots_files": len(cots_files),
       "alternative_reg_files": len(alt_reg_files),
       "false_positive_files": len(false_positive_files),
       "explicit_508_mentions": explicit_508_count,
       "alternative_reg_compliance": alternative_reg_compliance,
       "website_source_breakdown": source_breakdown,
       
       # Enhanced quality metrics
       "average_quality_score": sum(quality_scores) / max(len(quality_scores), 1),
       "high_quality_files": len(high_quality_files),
       "quality_variance": max(quality_scores) - min(quality_scores) if quality_scores else 0,
       "total_matches": total_matches,
       "average_matches_per_file": total_matches / max(total_files, 1),
       
       # Processing metrics
       "total_processing_time_ms": sum(processing_times),
       "average_processing_time_ms": sum(processing_times) / max(len(processing_times), 1),
       "processing_efficiency": len(file_analyses) / max(sum(processing_times) / 1000.0, 0.1),  # files per second
       
       # Recommendations
       "primary_website_source": max(source_breakdown.items(), key=lambda x: x[1])[0] if source_breakdown else "Unknown",
       "needs_cots_guidance": len(cots_files) > 0,
       "has_false_positives": len(false_positive_files) > 0,
       "quality_assessment": "High" if sum(quality_scores) / max(len(quality_scores), 1) >= 0.7 else "Medium" if sum(quality_scores) / max(len(quality_scores), 1) >= 0.4 else "Low"
   }
   
   return summary

# Additional utility functions for enhanced processing
def validate_enhanced_analysis_result(analysis: Dict[str, Any]) -> Tuple[bool, List[str]]:
   """
   Validate that an enhanced analysis result contains all expected fields.
   
   Returns:
       Tuple[bool, List[str]]: (is_valid, list_of_missing_fields)
   """
   required_fields = [
       'file_name', 'is_508_applicable', 'is_compliant', 'matches_found',
       'website_source', 'is_cots_product', 'file_quality_metrics', 'processing_stats'
   ]
   
   missing_fields = []
   for field in required_fields:
       if field not in analysis:
           missing_fields.append(field)
   
   return len(missing_fields) == 0, missing_fields

def log_enhanced_processing_summary(solicitation_result: Dict[str, Any]) -> None:
   """
   Log a comprehensive summary of enhanced processing results.
   """
   logger.info("=== ENHANCED PROCESSING SUMMARY ===")
   logger.info(f"Solicitation: {solicitation_result.get('solicitation_id', 'Unknown')}")
   logger.info(f"Files processed: {solicitation_result.get('files_processed', 0)}")
   logger.info(f"Overall compliance: {solicitation_result.get('compliance_status', 'Unknown')}")
   logger.info(f"Average quality score: {solicitation_result.get('overall_average_quality', 0):.3f}")
   logger.info(f"Processing time: {solicitation_result.get('total_processing_time_ms', 0)}ms")
   logger.info(f"False positives filtered: {solicitation_result.get('false_positives_filtered_count', 0)}")
   logger.info(f"COTS products: {solicitation_result.get('cots_products_count', 0)}")
   logger.info("========================================")