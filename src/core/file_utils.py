#!/usr/bin/env python3
"""
File loading and metadata extraction utilities for Section 508 Compliance Analyzer.

This module handles:
- Loading text from PDF and text files
- Extracting metadata from files
- Extracting solicitation IDs and other information from file content
"""

import os
import re
import logging
import datetime
from pathlib import Path
from typing import Dict, Any

# PDF text extraction
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts text from a PDF file."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        logging.error(f"Error extracting text from PDF {pdf_path}: {e}")
        return ""

def load_text_file(file_path: str) -> str:
    """Loads text from a .txt file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logging.error(f"Error reading text file {file_path}: {e}")
        return ""

def load_document_text(file_path: str) -> str:
    """Loads solicitation text from a PDF or .txt file."""
    if file_path.lower().endswith(".pdf"):
        return extract_text_from_pdf(file_path)
    elif file_path.lower().endswith(".txt"):
        return load_text_file(file_path)
    else:
        logging.error("Unsupported file type. Must be .pdf or .txt")
        return ""

def extract_month_from_path(path: str) -> str:
    """Extract month from folder path containing patterns like 'new_oct_attachments'"""
    path_str = str(path)
    month_patterns = {
        "jan": "January", "feb": "February", "mar": "March", "apr": "April",
        "may": "May", "jun": "June", "jul": "July", "aug": "August",
        "sep": "September", "oct": "October", "nov": "November", "dec": "December"
    }
    for month_abbr, month_name in month_patterns.items():
        if f"new_{month_abbr}_attachments" in path_str.lower():
            return month_name
    return "Unknown"

def get_file_metadata(file_path: str) -> Dict[str, Any]:
    """
    Extracts metadata from a file including:
    - File name
    - File size
    - Creation date
    - Last modification date
    """
    try:
        file_stats = os.stat(file_path)
        file_name = os.path.basename(file_path)
        file_size = file_stats.st_size / (1024 * 1024)  # Convert to MB
        creation_time = datetime.datetime.fromtimestamp(file_stats.st_ctime).strftime('%Y-%m-%d')
        modification_time = datetime.datetime.fromtimestamp(file_stats.st_mtime).strftime('%Y-%m-%d')
        
        return {
            "file_name": file_name,
            "file_size_mb": round(file_size, 2),
            "creation_date": creation_time,
            "modification_date": modification_time,
            "path": file_path
        }
    except Exception as e:
        logging.error(f"Error extracting metadata from {file_path}: {e}")
        return {
            "file_name": os.path.basename(file_path),
            "file_size_mb": 0,
            "creation_date": "Unknown",
            "modification_date": "Unknown",
            "path": file_path
        }

def extract_solicitation_id(file_path: str) -> str:
    """
    Attempts to extract a solicitation ID from file content or name
    """
    # First try to extract from file content
    text = load_document_text(file_path)
    
    # Common solicitation ID patterns
    patterns = [
        r'Solicitation(?:\s+Number|ID|#|):?\s*([A-Z0-9-]+)',
        r'RFP(?:\s+Number|ID|#|):?\s*([A-Z0-9-]+)',
        r'RFQ(?:\s+Number|ID|#|):?\s*([A-Z0-9-]+)', 
        r'Contract(?:\s+Number|ID|#|):?\s*([A-Z0-9-]+)',
        r'(?:FA|N00|W91|HC|GS)[A-Z0-9-]{5,20}'
    ]
    
    for pattern in patterns:
        matches = re.search(pattern, text, re.IGNORECASE)
        if matches:
            return matches.group(1)
    
    # If we couldn't find it in the content, try the filename
    filename = os.path.basename(file_path)
    for pattern in patterns:
        matches = re.search(pattern, filename, re.IGNORECASE)
        if matches:
            return matches.group(1)
            
    # Try extracting from parent folder name as a last resort
    parent_folder = os.path.basename(os.path.dirname(file_path))
    if re.search(r'[A-Z0-9-]{5,20}', parent_folder):
        return parent_folder
    
    return "Unknown"