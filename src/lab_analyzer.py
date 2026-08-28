"""
Laboratory Report Biomarker Analyzer & Longitudinal Trajectory Module.
Starts clean with zero pre-populated records. Only displays data extracted from uploaded reports.
"""

from datetime import datetime
import re
from typing import Any, Dict, List, Optional

LAB_TIME_SERIES_STORE: List[Dict[str, Any]] = []


def extract_biomarkers_from_text(raw_text: str) -> Dict[str, Optional[float]]:
    """Extracts lipid and glycemic values from unstructured lab report text."""
    text = raw_text.lower()
    extracted = {
        "total_cholesterol": None,
        "ldl": None,
        "hdl": None,
        "triglycerides": None,
        "glucose": None
    }

    chol_match = re.search(r"(?:total\s+cholesterol|total\s+chol|cholesterol)[\s:\-—=]+([0-9]{2,3})", text)
    if chol_match: extracted["total_cholesterol"] = float(chol_match.group(1))

    ldl_match = re.search(r"(?:ldl[\s\-]?c|ldl\s+cholesterol|ldl)[\s:\-—=]+([0-9]{2,3})", text)
    if ldl_match: extracted["ldl"] = float(ldl_match.group(1))

    hdl_match = re.search(r"(?:hdl[\s\-]?c|hdl\s+cholesterol|hdl)[\s:\-—=]+([0-9]{2,3})", text)
    if hdl_match: extracted["hdl"] = float(hdl_match.group(1))

    tg_match = re.search(r"(?:triglycerides|triglyceride|trig|tg)[\s:\-—=]+([0-9]{2,3})", text)
    if tg_match: extracted["triglycerides"] = float(tg_match.group(1))

    glu_match = re.search(r"(?:fasting\s+glucose|glucose|blood\s+sugar|fbs)[\s:\-—=]+([0-9]{2,3})", text)
    if glu_match: extracted["glucose"] = float(glu_match.group(1))

    return extracted


def add_lab_record_to_history(
    date_str: str,
    total_cholesterol: Optional[float] = None,
    ldl: Optional[float] = None,
    hdl: Optional[float] = None,
    triglycerides: Optional[float] = None,
    glucose: Optional[float] = None,
    source: str = "Uploaded Lab Report"
) -> Dict[str, Any]:
    """Appends an extracted lab entry to the longitudinal trajectory store."""
    record = {
        "date": date_str,
        "total_cholesterol": total_cholesterol,
        "ldl": ldl,
        "hdl": hdl,
        "triglycerides": triglycerides,
        "glucose": glucose,
        "source": source
    }
    LAB_TIME_SERIES_STORE.append(record)
    return record


def get_lab_time_series() -> List[Dict[str, Any]]:
    """Returns the full historical sequence of lab records."""
    return sorted(LAB_TIME_SERIES_STORE, key=lambda x: x["date"])
