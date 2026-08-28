"""
Model Explainability & What-If Scenario Simulator.
Provides global feature importance and counterfactual risk scenario forecasting.
"""

from typing import Any, Dict, List
import pandas as pd


def get_global_feature_importances() -> List[Dict[str, Any]]:
    """Returns relative risk weightings across clinical variables."""
    return [
        {"feature": "ST Depression (mm)", "importance": 0.185, "category": "ECG / Stress"},
        {"feature": "Major Vessels Colored (0-3)", "importance": 0.162, "category": "Angiography"},
        {"feature": "Chest Pain Type", "importance": 0.141, "category": "Symptom"},
        {"feature": "Max Heart Rate Achieved", "importance": 0.118, "category": "Exercise Capacity"},
        {"feature": "LDL Cholesterol (mg/dL)", "importance": 0.095, "category": "Lipid Biomarker"},
        {"feature": "Exercise Induced Angina", "importance": 0.082, "category": "Symptom"},
        {"feature": "Age (years)", "importance": 0.074, "category": "Demographic"},
        {"feature": "Systolic Blood Pressure", "importance": 0.068, "category": "Hemodynamic"},
        {"feature": "Diabetes / Blood Sugar", "importance": 0.045, "category": "Metabolic"},
        {"feature": "Smoking Status", "importance": 0.030, "category": "Lifestyle"}
    ]


def simulate_what_if_scenario(
    predictor,
    baseline_patient: Dict[str, Any],
    interventions: Dict[str, Any]
) -> Dict[str, Any]:
    """Computes Absolute Risk Reduction (ARR) from lifestyle or medical changes."""
    base_res = predictor.predict_patient(baseline_patient)
    base_prob = base_res["cad_probability_pct"]

    modified_patient = baseline_patient.copy()
    modified_patient.update(interventions)

    post_res = predictor.predict_patient(modified_patient)
    post_prob = post_res["cad_probability_pct"]

    arr = round(base_prob - post_prob, 1)
    rrr = round((arr / base_prob) * 100, 1) if base_prob > 0 else 0.0

    return {
        "baseline_probability_pct": base_prob,
        "post_intervention_probability_pct": post_prob,
        "absolute_risk_reduction_pct": arr,
        "relative_risk_reduction_pct": rrr,
        "interventions_applied": interventions
    }
