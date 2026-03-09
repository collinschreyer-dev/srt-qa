#!/usr/bin/env python3
"""
Enhanced Vector matching functions for Section 508 Compliance Analyzer.

This module handles:
- Setting up the vector database for Section 508 standards
- Enhanced matching with false positive filtering and quality assessment
- Multi-layered scoring and compliance pattern detection
- Analyzing the matches for meaningful compliance insights

ENHANCED FEATURES:
- False positive filtering (Kaspersky clauses, administrative language)
- Chunk relevance classification (requirement vs instruction vs background)
- Explicit accessibility mention detection and boosting
- Multi-factor quality scoring
- 508 standard categorization
- Context-aware processing
"""

import os
import re
import time
import logging
from typing import List, Dict, Any, Tuple

# Vector matching imports
try:
   from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
   logging.warning("langchain_huggingface not found, falling back to langchain_community.embeddings")
   from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Import BedrockClient for type hinting
try:
   from src.core.bedrock_client import BedrockClient
except ImportError:
   BedrockClient = Any

logger = logging.getLogger(__name__)

# ========== ENHANCED CONFIGURATION ==========

# False positive patterns to filter out before processing
FALSE_POSITIVE_PATTERNS = [
   r'kaspersky\s+lab',
   r'52\.204-19',
   r'prohibition\s+on\s+contracting.*kaspersky',
   r'hardware.*software.*services.*kaspersky',
   r'word.*excel.*pdf.*format',
   r'quote\s+submission\s+format',
   r'electronic\s+submission\s+of\s+offers',
   r'proposal\s+submission\s+instructions',
   r'technical\s+volume.*administrative\s+volume',
   r'past\s+performance\s+volume'
]

# Accessibility and Section 508 related terms
ACCESSIBILITY_TERMS = [
   'section 508', '508 compliance', 'accessibility', 'accessible',
   'wcag', 'web content accessibility guidelines', 
   'assistive technology', 'screen reader', 'keyboard navigation',
   'color contrast', 'alt text', 'alternative text', 'captions',
   'vpat', 'voluntary product accessibility template',
   'acr', 'accessibility conformance report',
   'rehabilitation act', 'ada compliance',
   'usability', 'universal design', 'inclusive design'
]

# Compliance language patterns
COMPLIANCE_PATTERNS = [
   r'\b(shall|must|will|require[ds]?)\s+.*\b(comply|conform|meet|adhere)\b',
   r'\b(vendor|contractor|offeror)\s+(shall|must|will)\s+.*\b(accessible|accessibility|508)\b',
   r'\bensure.*\b(accessible|accessibility|compliance)\b',
   r'\bdemonstrate.*\b(compliance|conformance)\b',
   r'\bprovide.*\b(accessibility|508)\s+(documentation|statement|report)\b'
]

# ICT relevance indicators
ICT_INDICATORS = [
   'software', 'application', 'system', 'platform', 'portal', 'website',
   'interface', 'digital', 'electronic', 'technology', 'computer',
   'mobile', 'web', 'online', 'internet', 'network', 'database',
   'multimedia', 'video', 'audio', 'interactive', 'user interface'
]

# Navy parts vs IT system indicators
NAVY_PARTS_INDICATORS = [
   'gauge', 'sensor', 'component', 'spare part', 'replacement part',
   'navy stock number', 'nsn', 'part number', 'hardware component',
   'display unit', 'meter', 'valve', 'connector', 'cable'
]

# 508 Standard categories mapping
STANDARD_CATEGORIES = {
   'E205': 'electronic_content',
   'E206': 'hardware', 
   'E207': 'software',
   'E208': 'authoring_tools',
   'C201': 'hardware_requirements',
   'C301': 'software_requirements',
   'C302': 'web_requirements',
   'C401': 'ict_with_two_way_voice',
   'C402': 'ict_with_video',
   'C403': 'electromechanical',
   'C404': 'biometric',
   'C405': 'voice_communication',
   'C406': 'caller_id',
   'C407': 'video_communication',
   'C408': 'display_screens',
   'C409': 'status_indicators',
   'C410': 'color_coding',
   'C411': 'auditory_output',
   'C412': 'ict_with_closed_functionality',
   'C413': 'closed_captions',
   'C414': 'audio_description'
}

# Quality thresholds
QUALITY_THRESHOLDS = {
   'minimum_match_quality': 0.6,
   'false_positive_threshold': 0.8,
   'explicit_mention_boost': 2.0,
   'compliance_language_boost': 1.5,
   'ict_relevance_minimum': 0.3
}

# ========== ENHANCED HELPER FUNCTIONS ==========

def filter_false_positive_chunks(chunks: List[str]) -> List[Tuple[str, bool, str]]:
   """
   Filter chunks for false positive patterns.
   
   Returns:
       List[Tuple[str, bool, str]]: (chunk, is_valid, false_positive_pattern)
   """
   filtered_chunks = []
   
   for chunk in chunks:
       is_valid = True
       fp_pattern = ""
       
       # Check against false positive patterns
       for pattern in FALSE_POSITIVE_PATTERNS:
           if re.search(pattern, chunk, re.IGNORECASE):
               is_valid = False
               fp_pattern = pattern
               logger.debug(f"Filtered false positive chunk: {pattern}")
               break
       
       # Additional context-based filtering
       if is_valid:
           # Filter out very short chunks
           if len(chunk.strip()) < 50:
               is_valid = False
               fp_pattern = "too_short"
           
           # Filter out chunks that are mostly numbers/codes
           elif len(re.sub(r'[0-9\-\.\s]', '', chunk)) < 20:
               is_valid = False
               fp_pattern = "mostly_numeric"
       
       filtered_chunks.append((chunk, is_valid, fp_pattern))
   
   return filtered_chunks

def classify_chunk_relevance(chunk: str) -> Tuple[str, float]:
   """
   Classify chunk relevance for Section 508 compliance.
   
   Returns:
       Tuple[str, float]: (category, confidence_score)
       Categories: 'requirement', 'instruction', 'background', 'false_positive'
   """
   chunk_lower = chunk.lower()
   
   # Check for false positive indicators first
   for pattern in FALSE_POSITIVE_PATTERNS:
       if re.search(pattern, chunk, re.IGNORECASE):
           return "false_positive", 0.95
   
   # Check for requirement language
   requirement_score = 0
   for pattern in COMPLIANCE_PATTERNS:
       if re.search(pattern, chunk, re.IGNORECASE):
           requirement_score += 0.3
   
   # Boost for explicit accessibility mentions
   accessibility_score = 0
   for term in ACCESSIBILITY_TERMS:
       if term.lower() in chunk_lower:
           accessibility_score += 0.2
   
   # Check for instruction/administrative language
   instruction_patterns = [
       r'submit.*proposal', r'provide.*documentation', r'include.*attachment',
       r'format.*requirements', r'deadline.*submission', r'evaluation.*criteria'
   ]
   instruction_score = 0
   for pattern in instruction_patterns:
       if re.search(pattern, chunk, re.IGNORECASE):
           instruction_score += 0.3
   
   # Determine category based on scores
   total_req_score = requirement_score + accessibility_score
   
   if total_req_score >= 0.4:
       return "requirement", min(total_req_score, 1.0)
   elif instruction_score >= 0.3:
       return "instruction", min(instruction_score, 1.0)
   elif accessibility_score > 0:
       return "background", max(accessibility_score, 0.3)
   else:
       return "background", 0.2

def detect_explicit_accessibility_mentions(chunk: str) -> Dict[str, Any]:
   """
   Detect explicit accessibility and Section 508 mentions.
   
   Returns:
       Dict with mention details and boost factor
   """
   chunk_lower = chunk.lower()
   found_terms = []
   boost_factor = 1.0
   
   # Check for explicit terms
   for term in ACCESSIBILITY_TERMS:
       if term.lower() in chunk_lower:
           found_terms.append(term)
           # Different boost factors for different terms
           if 'section 508' in term.lower() or '508 compliance' in term.lower():
               boost_factor = max(boost_factor, QUALITY_THRESHOLDS['explicit_mention_boost'])
           elif 'wcag' in term.lower() or 'accessibility' in term.lower():
               boost_factor = max(boost_factor, 1.8)
           elif 'vpat' in term.lower() or 'acr' in term.lower():
               boost_factor = max(boost_factor, 1.6)
           else:
               boost_factor = max(boost_factor, 1.3)
   
   has_explicit_mention = len(found_terms) > 0
   
   return {
       "has_explicit_mention": has_explicit_mention,
       "found_terms": found_terms,
       "boost_factor": boost_factor,
       "term_count": len(found_terms)
   }

def assess_ict_relevance(chunk: str, document_context: Dict = None) -> float:
   """
   Assess how ICT-relevant a chunk is.
   
   Returns:
       Float 0.0-1.0 indicating ICT relevance
   """
   chunk_lower = chunk.lower()
   ict_score = 0.0
   
   # Check for ICT indicators
   for indicator in ICT_INDICATORS:
       if indicator in chunk_lower:
           ict_score += 0.1
   
   # Check for Navy parts indicators (reduces ICT relevance)
   navy_parts_score = 0.0
   for indicator in NAVY_PARTS_INDICATORS:
       if indicator in chunk_lower:
           navy_parts_score += 0.15
   
   # Adjust based on document context
   if document_context:
       website_source = document_context.get('website_source', 'Unknown')
       if website_source == 'DIBBS':
           # DIBBS is often Navy parts, reduce ICT relevance
           ict_score *= 0.7
       elif website_source == 'SAM':
           # SAM is general federal, standard scoring
           pass
       
       # COTS products are typically ICT-relevant
       if document_context.get('is_cots', False):
           ict_score += 0.2
   
   # Navy parts reduce overall ICT relevance
   final_score = max(0.0, min(1.0, ict_score - (navy_parts_score * 0.5)))
   
   return final_score

def categorize_508_standard(matched_standard: str) -> str:
   """
   Categorize which type of 508 requirement the matched standard relates to.
   
   Returns:
       String category
   """
   standard_upper = matched_standard.upper()
   
   # Check for specific standard IDs
   for standard_id, category in STANDARD_CATEGORIES.items():
       if standard_id in standard_upper:
           return category
   
   # Fallback to content-based categorization
   standard_lower = matched_standard.lower()
   
   if any(term in standard_lower for term in ['web', 'website', 'online', 'internet']):
       return 'web_requirements'
   elif any(term in standard_lower for term in ['software', 'application', 'program']):
       return 'software_requirements'
   elif any(term in standard_lower for term in ['hardware', 'device', 'equipment']):
       return 'hardware_requirements'
   elif any(term in standard_lower for term in ['document', 'content', 'file']):
       return 'electronic_content'
   else:
       return 'general_requirements'

def detect_compliance_language(chunk: str) -> bool:
   """
   Detect if chunk contains compliance-specific language.
   """
   for pattern in COMPLIANCE_PATTERNS:
       if re.search(pattern, chunk, re.IGNORECASE):
           return True
   return False

def extract_wcag_level(text: str) -> str:
   """
   Extract WCAG conformance level from text.
   """
   wcag_pattern = r'wcag\s+2\.[01]?\s*level\s+([a]{1,3})'
   match = re.search(wcag_pattern, text, re.IGNORECASE)
   if match:
       return match.group(1).upper()
   
   # Check for standalone level mentions near WCAG
   level_pattern = r'level\s+([a]{1,3})'
   if 'wcag' in text.lower():
       match = re.search(level_pattern, text, re.IGNORECASE)
       if match:
           return match.group(1).upper()
   
   return "None"

def detect_compliance_relationship_type(chunk: str) -> str:
   """
   Determine how the chunk relates to compliance requirements.
   """
   chunk_lower = chunk.lower()
   
   if re.search(r'\b(shall|must|will|require[ds]?)\b.*\b(comply|conform|meet)\b', chunk_lower):
       return "mandates"
   elif re.search(r'\b(vendor|contractor)\s+(shall|must|will)\b', chunk_lower):
       return "assigns_responsibility"
   elif re.search(r'\b(evaluat|assess|review|test)\b.*\b(compliance|accessibility)\b', chunk_lower):
       return "evaluates"
   elif re.search(r'\b(reference|mention|cite)\b.*\b(508|accessibility)\b', chunk_lower):
       return "references"
   else:
       return "unclear"

def calculate_enhanced_similarity_score(
   original_score: float,
   chunk: str,
   matched_standard: str,
   chunk_category: str,
   document_context: Dict = None
) -> Dict[str, Any]:
   """
   Calculate enhanced similarity score with multiple factors.
   
   Returns:
       Dict with enhanced scoring details
   """
   # Start with inverted similarity score (lower FAISS distance = higher similarity)
   base_score = 1.0 - min(original_score, 1.0)
   
   # Factor 1: Explicit accessibility mentions
   explicit_info = detect_explicit_accessibility_mentions(chunk)
   explicit_boost = explicit_info["boost_factor"]
   
   # Factor 2: Compliance language detection
   has_compliance_lang = detect_compliance_language(chunk)
   compliance_boost = QUALITY_THRESHOLDS['compliance_language_boost'] if has_compliance_lang else 1.0
   
   # Factor 3: ICT relevance
   ict_relevance = assess_ict_relevance(chunk, document_context)
   ict_boost = 1.0 + (ict_relevance * 0.5)  # Up to 1.5x boost
   
   # Factor 4: Chunk category relevance
   category_weights = {
       'requirement': 1.5,
       'background': 1.0,
       'instruction': 0.5,
       'false_positive': 0.1
   }
   category_weight = category_weights.get(chunk_category, 1.0)
   
   # Factor 5: Standard specificity
   standard_category = categorize_508_standard(matched_standard)
   specificity_boost = 1.3 if standard_category != 'general_requirements' else 1.0
   
   # Calculate final enhanced score
   enhanced_score = (
       base_score * 
       explicit_boost * 
       compliance_boost * 
       ict_boost * 
       category_weight * 
       specificity_boost
   )
   
   # Cap at 1.0
   final_score = min(enhanced_score, 1.0)
   
   return {
       "base_similarity_score": original_score,
       "enhanced_similarity_score": final_score,
       "similarity_boost_factor": final_score / max(base_score, 0.001),  # Avoid division by zero
       "explicit_accessibility_mention": explicit_info["has_explicit_mention"],
       "accessibility_terms_found": explicit_info["found_terms"],
       "compliance_language_detected": has_compliance_lang,
       "ict_relevance_score": ict_relevance,
       "chunk_category": chunk_category,
       "standard_category": standard_category
   }

def detect_specific_508_section(matched_standard: str) -> str:
   """
   Extract specific 508 section identifiers.
   """
   # Pattern for section identifiers like E205.4, C301.1, etc.
   section_pattern = r'[CE]\d{3}\.\d{1,2}(?:\.\d{1,2})?'
   match = re.search(section_pattern, matched_standard)
   if match:
       return match.group(0)
   
   # Check for chapter references
   chapter_pattern = r'Chapter\s+([3-7])'
   match = re.search(chapter_pattern, matched_standard, re.IGNORECASE)
   if match:
       return f"Chapter {match.group(1)}"
   
   return "None identified"

# ========== MAIN ENHANCED FUNCTIONS ==========

def setup_vector_database(standards_path: str) -> Tuple[FAISS, List[str]]:
   """
   Sets up a vector database for Section 508 standards.
   Returns both the FAISS database and the list of standard chunks.
   """
   try:
       # Load standards text
       with open(standards_path, 'r', encoding='utf-8') as f:
           standards_text = f.read()

       # Split into chunks
       text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
       section_508_chunks = text_splitter.split_text(standards_text)
       logging.info(f"Loaded Section 508 standards in {len(section_508_chunks)} chunks.")

       # Create or load vector database
       db_path = "section_508_db"
       embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

       if not os.path.exists(db_path):
           logging.info("Creating vector database...")
           documents = [Document(page_content=chunk) for chunk in section_508_chunks]
           db = FAISS.from_documents(documents, embeddings)
           db.save_local(db_path)
           logging.info(f"Vector database created and saved to {db_path}")
       else:
           logging.info(f"Loading existing vector database from {db_path}")
           try:
               db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
           except Exception as e:
               logging.error(f"Error loading FAISS index: {e}. Recreating index.")
               documents = [Document(page_content=chunk) for chunk in section_508_chunks]
               db = FAISS.from_documents(documents, embeddings)
               db.save_local(db_path)
               logging.info(f"Created new vector database due to loading error")

       return db, section_508_chunks
   except Exception as e:
       logging.error(f"Error setting up vector database: {e}")
       raise

def analyze_508_mentions(
   solicitation_text: str,
   db: FAISS,
   section_508_chunks: list,
   bedrock_client: BedrockClient,
   explanation_model_id: str,
   validation_model_id: str, # ADDED: Model ID for the new validation step
   threshold: float = 0.54,
   document_context: Dict = None
) -> dict:
   """
   Enhanced version: Splits solicitation text into chunks and performs enhanced
   similarity search with false positive filtering and quality assessment.
   """
   start_time = time.time()
   logging.info("Starting enhanced vector similarity matching for the solicitation.")
   
   if document_context is None:
       document_context = {}
   
   text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
   solicitation_chunks = text_splitter.split_text(solicitation_text)
   logging.info("Solicitation text split into %d chunks.", len(solicitation_chunks))
   
   filtered_chunk_data = filter_false_positive_chunks(solicitation_chunks)
   valid_chunks = [(chunk, i) for i, (chunk, is_valid, _) in enumerate(filtered_chunk_data) if is_valid]
   filtered_out_count = len(solicitation_chunks) - len(valid_chunks)
   
   logging.info(f"Filtered out {filtered_out_count} false positive chunks, processing {len(valid_chunks)} valid chunks.")
   
   matches = []
   explicit_mention_count = 0
   total_quality_score = 0
   high_quality_matches = 0
   
   for chunk, original_index in valid_chunks:
       chunk_start_time = time.time()
       
       chunk_category, category_confidence = classify_chunk_relevance(chunk)
       
       if chunk_category == "instruction":
           explicit_info = detect_explicit_accessibility_mentions(chunk)
           if not explicit_info["has_explicit_mention"]:
               continue
       
       if chunk_category == "false_positive":
           continue
       
       try:
           similar_docs = db.similarity_search_with_score(chunk, k=1)
       except Exception as e:
           logging.error(f"Error during similarity search for chunk {original_index}: {e}")
           continue
       
       if not similar_docs:
           continue
       
       best_match_doc, similarity_score = similar_docs[0]
       
       effective_threshold = threshold
       if document_context.get('website_source') == 'DIBBS':
           effective_threshold *= 0.9
       elif document_context.get('is_cots', False):
           effective_threshold *= 0.95
       
       if similarity_score < effective_threshold:
           standard_text_content = best_match_doc.page_content
           
           enhanced_scoring = calculate_enhanced_similarity_score(
               similarity_score, chunk, standard_text_content, chunk_category, document_context
           )
           
           match_quality_score = enhanced_scoring["enhanced_similarity_score"]
           is_high_quality_match = match_quality_score >= QUALITY_THRESHOLDS['minimum_match_quality']
           
           if is_high_quality_match:
               explanation = "Explanation generation failed or skipped."
               explanation_quality_score = 0.0
               explanation_category = "error"
               compliance_implication = ""
               vendor_responsibility = "unknown"
               
               try:
                   explanation_result = bedrock_client.explain_matched_section(
                       chunk_text=chunk,
                       standard_text=standard_text_content,
                       model_id=explanation_model_id
                   )
                   
                   if isinstance(explanation_result, str):
                       explanation = explanation_result
                       if len(explanation) > 200 and "accessibility" in explanation.lower():
                           explanation_quality_score = 0.8
                           explanation_category = "detailed"
                       elif len(explanation) > 100:
                           explanation_quality_score = 0.6
                           explanation_category = "basic"
                       else:
                           explanation_quality_score = 0.3
                           explanation_category = "brief"
                       
                       if "vendor" in explanation.lower() or "contractor" in explanation.lower():
                           vendor_responsibility = "high"
                       elif "comply" in explanation.lower() or "conformance" in explanation.lower():
                           vendor_responsibility = "medium"
                       else:
                           vendor_responsibility = "low"
                       
                       compliance_implication = explanation[:100] + "..." if len(explanation) > 100 else explanation
                       
                   elif isinstance(explanation_result, dict) and 'error' in explanation_result:
                       explanation = f"Explanation Error: {explanation_result['error']}"
               
               except Exception as e_explain:
                   logging.error(f"Error calling explain_matched_section for chunk {original_index}: {e_explain}")
                   explanation = f"Explanation Error: {str(e_explain)}"
               
               # NEW: Validate the explanation for meaningfulness
               llm_validation_result = bedrock_client.validate_match_explanation(
                   match_explanation=explanation,
                   model_id=validation_model_id
               )
               is_meaningful = llm_validation_result.get("is_meaningful_match", False)
               validation_reasoning = llm_validation_result.get("reasoning", "No reasoning provided.")
               
               explicit_info = detect_explicit_accessibility_mentions(chunk)
               if explicit_info["has_explicit_mention"]:
                   explicit_mention_count += 1
               
               specific_section = detect_specific_508_section(standard_text_content)
               wcag_level = extract_wcag_level(chunk + " " + standard_text_content)
               relationship_type = detect_compliance_relationship_type(chunk)
               
               fp_pattern_matched = ""
               kaspersky_detected = bool(re.search(r'kaspersky', chunk, re.IGNORECASE))
               admin_detected = bool(re.search(r'word.*excel.*pdf|submission.*format', chunk, re.IGNORECASE))
               boilerplate_detected = bool(re.search(r'52\.204|far\s+clause', chunk, re.IGNORECASE))
               
               for pattern in FALSE_POSITIVE_PATTERNS:
                   if re.search(pattern, chunk, re.IGNORECASE):
                       fp_pattern_matched = pattern
                       break
               
               chunk_processing_time = int((time.time() - chunk_start_time) * 1000)
               
               match_record = {
                   "chunk_index": original_index,
                   "chunk_text": chunk,
                   "similarity_score": similarity_score,
                   "matched_standard": standard_text_content,
                   "explanation": explanation,
                   "has_explicit_mention": explicit_info["has_explicit_mention"],
                   "match_quality_score": match_quality_score,
                   "chunk_relevance_category": chunk_category,
                   "chunk_relevance_confidence": category_confidence,
                   "is_meaningful_match": is_meaningful, # REPLACED with LLM validation result
                   "llm_validation_reasoning": validation_reasoning, # ADDED
                   "false_positive_likelihood": 1.0 - match_quality_score,
                   "base_similarity_score": similarity_score,
                   "enhanced_similarity_score": enhanced_scoring["enhanced_similarity_score"],
                   "similarity_boost_factor": enhanced_scoring["similarity_boost_factor"],
                   "explicit_accessibility_mention": enhanced_scoring["explicit_accessibility_mention"],
                   "accessibility_terms_found": ", ".join(enhanced_scoring["accessibility_terms_found"]),
                   "compliance_language_detected": enhanced_scoring["compliance_language_detected"],
                   "matched_standard_category": enhanced_scoring["standard_category"],
                   "specific_508_section": specific_section,
                   "wcag_level_mentioned": wcag_level,
                   "compliance_relationship_type": relationship_type,
                   "explanation_quality_score": explanation_quality_score,
                   "explanation_category": explanation_category,
                   "compliance_implication": compliance_implication,
                   "vendor_responsibility_level": vendor_responsibility,
                   "false_positive_pattern_matched": fp_pattern_matched,
                   "kaspersky_clause_detected": kaspersky_detected,
                   "admin_language_detected": admin_detected,
                   "contract_boilerplate_detected": boilerplate_detected,
                   "document_section_weight": 1.0,
                   "ict_relevance_score": enhanced_scoring["ict_relevance_score"],
                   "navy_parts_indicator_score": 1.0 - enhanced_scoring["ict_relevance_score"],
                   "cots_context_adjustment": 1.1 if document_context.get('is_cots', False) else 1.0,
                   "chunk_processing_time_ms": chunk_processing_time
               }
               
               matches.append(match_record)
               total_quality_score += match_quality_score
               
               if match_quality_score >= 0.8:
                   high_quality_matches += 1
               
               logging.info(f"Chunk {original_index}: High-quality match found (quality: {match_quality_score:.2f}, "
                          f"LLM Validated: {is_meaningful}, category: {chunk_category})")
   
   processing_time = int((time.time() - start_time) * 1000)
   match_count = len(matches)
   avg_quality = total_quality_score / max(match_count, 1)
   meaningful_ratio = len([m for m in matches if m.get("is_meaningful_match", False)]) / max(match_count, 1)
   
   if high_quality_matches >= 3:
       match_strength = "High"
   elif match_count >= 2 and avg_quality >= 0.7:
       match_strength = "Medium-High"
   elif match_count >= 1 and avg_quality >= 0.5:
       match_strength = "Medium"
   elif match_count >= 1:
       match_strength = "Low-Medium"
   else:
       match_strength = "Low"
   
   logging.info(f"Enhanced vector similarity matching completed: {match_count} matches found "
               f"(Match strength: {match_strength}, Quality: {avg_quality:.2f}, "
               f"Explicit mentions: {explicit_mention_count}, Processing time: {processing_time}ms)")
   
   return {
       "total_chunks": len(solicitation_chunks),
       "matches_found": match_count,
       "match_strength": match_strength,
       "explicit_mentions": explicit_mention_count,
       "matches": matches,
       "processing_stats": {
           "total_chunks_processed": len(valid_chunks),
           "chunks_filtered_out": filtered_out_count,
           "filtering_efficiency_ratio": len(valid_chunks) / max(len(solicitation_chunks), 1),
           "average_match_quality": avg_quality,
           "high_quality_matches_count": high_quality_matches,
           "meaningful_matches_ratio": meaningful_ratio,
           "processing_time_ms": processing_time
       }
   }

def extract_key_standards(matches: List[Dict[str, Any]]) -> List[str]:
   """
   Enhanced extraction of key Section 508 standards identifiers from matched sections.
   Now includes enhanced match data and better pattern recognition.
   """
   # Enhanced patterns for standard identifiers
   standard_patterns = [
       r"WCAG\s+2\.[01](?:\s+Level\s+[AA]{1,3})?",  # WCAG 2.0, WCAG 2.1, Level A, AA, AAA
       r"[CE]\d{3}\.\d{1,2}(?:\.\d{1,2})?",         # E.g., E207.2, C408.1, E205.4.1
       r"Section\s+508",                            # Explicit mention
       r"Chapter\s+[3-7]",                          # References to Chapters 3-7
       r"\b(?:VPAT|Voluntary\s+Product\s+Accessibility\s+Template)\b",  # VPAT
       r"\b(?:ACR|Accessibility\s+Conformance\s+Report)\b",            # ACR
       r"Rehabilitation\s+Act",                     # Rehabilitation Act
       r"ADA\s+(?:Compliance|Standards)",           # ADA references
       r"Universal\s+Design",                       # Universal Design
       r"Assistive\s+Technology"                    # Assistive Technology
   ]

   found_standards_set = set()
   standard_categories_found = set()

   for match in matches:
       # Get enhanced match data if available
       match_quality = match.get("match_quality_score", 0)
       standard_category = match.get("matched_standard_category", "")
       specific_section = match.get("specific_508_section", "")
       wcag_level = match.get("wcag_level_mentioned", "")
       
       # Only process high-quality matches
       if match_quality < 0.5:
           continue
           
       # Collect text to search from multiple sources
       texts_to_search = [
           match.get("chunk_text", ""),
           match.get("matched_standard", ""),
           match.get("explanation", ""),
           match.get("compliance_implication", "")
       ]
       
       combined_text = " ".join(texts_to_search)
       
       # Add specific section if identified
       if specific_section and specific_section != "None identified":
           found_standards_set.add(specific_section)
       
       # Add WCAG level if identified
       if wcag_level and wcag_level != "None":
           wcag_standard = f"WCAG 2.0 Level {wcag_level}" if wcag_level in ["A", "AA", "AAA"] else wcag_level
           found_standards_set.add(wcag_standard)
       
       # Add standard category
       if standard_category and standard_category != "general_requirements":
           # Convert category to readable format
           category_readable = standard_category.replace("_", " ").title()
           standard_categories_found.add(f"508 {category_readable}")
       
       # Search for explicit standard patterns
       for pattern in standard_patterns:
           found = re.findall(pattern, combined_text, re.IGNORECASE)
           for item in found:
               # Normalize the found standard
               normalized_item = item.strip()
               
               # Special handling for different types
               if "wcag" in normalized_item.lower():
                   normalized_item = normalized_item.upper()
               elif re.match(r"Chapter\s+\d", normalized_item, re.IGNORECASE):
                   normalized_item = f"{normalized_item.title()} (508 Standards)"
               elif "section 508" in normalized_item.lower():
                   normalized_item = "Section 508"
               elif "vpat" in normalized_item.lower():
                   normalized_item = "VPAT (Voluntary Product Accessibility Template)"
               elif "acr" in normalized_item.lower():
                   normalized_item = "ACR (Accessibility Conformance Report)"
               
               found_standards_set.add(normalized_item)
   
   # Combine explicit standards with categories
   all_standards = list(found_standards_set) + list(standard_categories_found)
   
   # Remove duplicates and sort
   unique_standards = sorted(list(set(all_standards)))
   
   # Enhance with compliance context
   enhanced_standards = []
   for standard in unique_standards:
       # Add context for better understanding
       if "E205" in standard:
           enhanced_standards.append(f"{standard} (Electronic Content)")
       elif "E207" in standard:
           enhanced_standards.append(f"{standard} (Software)")
       elif "C301" in standard or "C302" in standard:
           enhanced_standards.append(f"{standard} (Functional Performance)")
       elif "C4" in standard:
           enhanced_standards.append(f"{standard} (Hardware)")
       else:
           enhanced_standards.append(standard)
   
   logging.info(f"Enhanced key standards extraction found: {enhanced_standards}")
   return enhanced_standards

def find_original_508_text(doc_content: str, section_508_chunks: list) -> str:
   """
   Enhanced version: Finds the full context of a Section 508 standard from a matched chunk.
   Now includes better matching and context preservation.
   """
   # Try exact match first
   for chunk in section_508_chunks:
       if doc_content in chunk:
           return chunk
   
   # Try fuzzy matching for better context
   best_match = ""
   best_match_score = 0
   
   # Simple word overlap scoring
   doc_words = set(doc_content.lower().split())
   
   for chunk in section_508_chunks:
       chunk_words = set(chunk.lower().split())
       overlap_score = len(doc_words.intersection(chunk_words)) / max(len(doc_words), 1)
       
       if overlap_score > best_match_score and overlap_score > 0.3:
           best_match = chunk
           best_match_score = overlap_score
   
   if best_match:
       logging.debug(f"Found fuzzy match with score {best_match_score:.2f}")
       return best_match
   
   # Fallback to original content
   logging.warning(f"Could not find enhanced context for: {doc_content[:100]}...")
   return doc_content

def calculate_overall_compliance_score(matches: List[Dict[str, Any]]) -> Dict[str, Any]:
   """
   Calculate an overall compliance score based on enhanced match analysis.
   
   Returns:
       Dict with overall compliance assessment
   """
   if not matches:
       return {
           "overall_score": 0.0,
           "confidence": "low",
           "assessment": "no_matches_found"
       }
   
   # Weight different factors
   quality_scores = [m.get("match_quality_score", 0) for m in matches]
   explicit_mentions = sum(1 for m in matches if m.get("explicit_accessibility_mention", False))
   requirement_matches = sum(1 for m in matches if m.get("chunk_relevance_category") == "requirement")
   
   # Calculate weighted score
   avg_quality = sum(quality_scores) / len(quality_scores)
   explicit_bonus = min(explicit_mentions * 0.1, 0.3)  # Up to 30% bonus
   requirement_bonus = min(requirement_matches * 0.05, 0.2)  # Up to 20% bonus
   
   overall_score = min(avg_quality + explicit_bonus + requirement_bonus, 1.0)
   
   # Determine confidence and assessment
   if overall_score >= 0.8 and explicit_mentions >= 2:
       confidence = "high"
       assessment = "strong_compliance_indicators"
   elif overall_score >= 0.6 and requirement_matches >= 1:
       confidence = "medium"
       assessment = "moderate_compliance_indicators"
   elif overall_score >= 0.4:
       confidence = "medium"
       assessment = "weak_compliance_indicators"
   else:
       confidence = "low"
       assessment = "insufficient_compliance_indicators"
   
   return {
       "overall_score": round(overall_score, 3),
       "confidence": confidence,
       "assessment": assessment,
       "contributing_factors": {
           "average_quality": round(avg_quality, 3),
           "explicit_mentions": explicit_mentions,
           "requirement_matches": requirement_matches,
           "total_matches": len(matches)
       }
   }

def generate_match_summary_stats(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
   """
   Generate comprehensive summary statistics for the enhanced matching results.
   
   Returns:
       Dict with detailed statistics
   """
   matches = analysis_result.get("matches", [])
   processing_stats = analysis_result.get("processing_stats", {})
   
   if not matches:
       return {
           "total_matches": 0,
           "quality_distribution": {},
           "category_distribution": {},
           "false_positive_analysis": {},
           "processing_efficiency": processing_stats
       }
   
   # Quality distribution
   quality_ranges = {"high": 0, "medium": 0, "low": 0}
   for match in matches:
       quality = match.get("match_quality_score", 0)
       if quality >= 0.7:
           quality_ranges["high"] += 1
       elif quality >= 0.4:
           quality_ranges["medium"] += 1
       else:
           quality_ranges["low"] += 1
   
   # Category distribution
   categories = {}
   for match in matches:
       category = match.get("chunk_relevance_category", "unknown")
       categories[category] = categories.get(category, 0) + 1
   
   # False positive analysis
   fp_indicators = {
       "kaspersky_clauses": sum(1 for m in matches if m.get("kaspersky_clause_detected", False)),
       "admin_language": sum(1 for m in matches if m.get("admin_language_detected", False)),
       "contract_boilerplate": sum(1 for m in matches if m.get("contract_boilerplate_detected", False)),
       "high_fp_likelihood": sum(1 for m in matches if m.get("false_positive_likelihood", 0) > 0.7)
   }
   
   # Accessibility terms analysis
   all_terms = []
   for match in matches:
       terms_str = match.get("accessibility_terms_found", "")
       if terms_str:
           all_terms.extend([term.strip() for term in terms_str.split(",") if term.strip()])
   
   term_frequency = {}
   for term in all_terms:
       term_frequency[term] = term_frequency.get(term, 0) + 1
   
   return {
       "total_matches": len(matches),
       "quality_distribution": quality_ranges,
       "category_distribution": categories,
       "false_positive_analysis": fp_indicators,
       "accessibility_terms_frequency": dict(sorted(term_frequency.items(), key=lambda x: x[1], reverse=True)[:10]),
       "processing_efficiency": processing_stats,
       "overall_compliance": calculate_overall_compliance_score(matches)
   }