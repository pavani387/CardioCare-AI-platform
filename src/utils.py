"""
Helper visualizers and sample clinical profiles.
"""

from typing import Any, Dict


def get_sample_clinical_profiles() -> Dict[str, Dict[str, Any]]:
    """Returns pre-configured clinical presets."""
    return {
        "high_risk": {
            "age": 62, "sex": "Male", "bmi": 31.4, "smoking": 1, "diabetes": 1,
            "family_history": 1, "resting_bp": 158, "cholesterol": 275, "ldl": 178,
            "hdl": 34, "triglycerides": 240, "fasting_blood_sugar": 1,
            "chest_pain_type": "typical_angina", "resting_ecg": "st_t_abnormality",
            "max_heart_rate": 118, "exercise_angina": 1, "st_depression": 2.6,
            "st_slope": "flat", "major_vessels": 2, "thallium_stress_test": "reversible_defect",
            "ejection_fraction": 48.0
        },
        "healthy": {
            "age": 38, "sex": "Female", "bmi": 22.1, "smoking": 0, "diabetes": 0,
            "family_history": 0, "resting_bp": 112, "cholesterol": 165, "ldl": 82,
            "hdl": 62, "triglycerides": 95, "fasting_blood_sugar": 0,
            "chest_pain_type": "asymptomatic", "resting_ecg": "normal",
            "max_heart_rate": 172, "exercise_angina": 0, "st_depression": 0.1,
            "st_slope": "upsloping", "major_vessels": 0, "thallium_stress_test": "normal",
            "ejection_fraction": 64.0
        }
    }
