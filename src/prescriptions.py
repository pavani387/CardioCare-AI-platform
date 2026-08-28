"""
Nurse Prescription & Medication Timing Schedule System.
Enables Cardiac Nurses to prescribe medications with exact morning, afternoon, and night timing slots.
Starts clean with zero pre-populated dummy records.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

PATIENT_PRESCRIPTIONS_STORE: List[Dict[str, Any]] = []


def add_nurse_prescription(
    nurse_username: str,
    nurse_name: str,
    patient_username: str,
    patient_name: str,
    medicine_name: str,
    dosage: str,
    timing_morning: bool,
    timing_afternoon: bool,
    timing_night: bool,
    morning_time: str = "08:00 AM",
    afternoon_time: str = "01:00 PM",
    night_time: str = "08:00 PM",
    instructions: str = "",
    prescribing_doctor: str = "Dr. Sarah Jenkins, MD, FACC"
) -> Dict[str, Any]:
    """Issues a new verified prescription from the Nurse Station."""
    rx_id = f"RX-{500 + len(PATIENT_PRESCRIPTIONS_STORE) + 1}"
    record = {
        "id": rx_id,
        "patient_username": patient_username.strip().lower(),
        "patient_name": patient_name.strip(),
        "nurse_username": nurse_username.strip(),
        "nurse_name": nurse_name.strip() or "Nurse Clara Vance, RN, BSN",
        "prescribing_doctor": prescribing_doctor.strip(),
        "medicine_name": medicine_name.strip(),
        "dosage": dosage.strip(),
        "timing_morning": bool(timing_morning),
        "timing_afternoon": bool(timing_afternoon),
        "timing_night": bool(timing_night),
        "morning_time": morning_time,
        "afternoon_time": afternoon_time,
        "night_time": night_time,
        "instructions": instructions.strip(),
        "issued_date": datetime.now().strftime("%Y-%m-%d"),
        "status": "Active"
    }
    PATIENT_PRESCRIPTIONS_STORE.insert(0, record)
    return {
        "success": True,
        "message": f"Prescription for '{medicine_name}' ({dosage}) successfully issued to patient '{patient_name}'!",
        "prescription": record
    }


def get_patient_prescriptions(patient_username: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves active prescriptions for a patient or all if staff."""
    if not patient_username:
        return PATIENT_PRESCRIPTIONS_STORE
    uname = patient_username.strip().lower()
    return [rx for rx in PATIENT_PRESCRIPTIONS_STORE if rx.get("patient_username") == uname]


def delete_prescription(rx_id: str) -> bool:
    """Removes a prescription by ID."""
    global PATIENT_PRESCRIPTIONS_STORE
    orig_len = len(PATIENT_PRESCRIPTIONS_STORE)
    PATIENT_PRESCRIPTIONS_STORE = [rx for rx in PATIENT_PRESCRIPTIONS_STORE if rx.get("id") != rx_id]
    return len(PATIENT_PRESCRIPTIONS_STORE) < orig_len
