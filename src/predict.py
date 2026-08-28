"""
CAD Prediction Engine.
Computes precise coronary artery disease probability percentage,
parameter-level clinical attribution, and actionable cardiological recommendations.
"""

from pathlib import Path
from typing import Any, Dict, List, Union
import joblib
import numpy as np
import pandas as pd

from src.dataset import get_or_create_dataset
from src.models import MODELS_DIR, train_and_benchmark


class CADPredictor:
    """Production CAD inference and clinical recommendation engine."""

    def __init__(self, model_path: Union[str, Path] = None):
        self.model_path = Path(model_path) if model_path else (MODELS_DIR / "best_cad_pipeline.joblib")
        self.pipeline = self._load_or_train_model()

    def _load_or_train_model(self):
        if self.model_path.exists():
            return joblib.load(self.model_path)
        print("Model file not found. Auto-training baseline models...")
        df = get_or_create_dataset()
        _, _, pipeline = train_and_benchmark(df, save_best=True)
        return pipeline

    def predict_patient(self, patient_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Predicts CAD probability and generates detailed clinical assessment for a single patient."""
        df = pd.DataFrame([patient_dict])
        prob = float(self.pipeline.predict_proba(df)[0, 1])
        prob_pct = round(prob * 100, 1)

        # Detailed clinical summary tailored to patient specific probability and findings
        if prob_pct >= 70.0:
            color = "#f43f5e"
            status_badge = f"{prob_pct}% Estimated CAD Probability"
            summary = (
                f"Evaluation indicates an estimated {prob_pct}% probability of coronary artery disease. "
                "The combination of hemodynamics, lipid biomarkers, and exertion symptoms suggests significant "
                "myocardial oxygen demand-supply mismatch and potential coronary arterial narrowing. "
                "Recommended Clinical Next Steps: Formal cardiology consultation, 12-lead ECG review, "
                "Coronary Computed Tomography Angiography (CCTA) or Stress Echocardiogram, and comprehensive lipid optimization."
            )
            recommendations = [
                "Schedule a formal outpatient cardiology consultation for non-invasive ischemia imaging.",
                "Assess baseline 12-lead ECG for resting ST-T wave changes and pathological Q-waves.",
                "Target LDL-C reduction through lifestyle intervention and clinician-guided lipid management.",
                "Maintain blood pressure monitoring targeting < 130/80 mmHg."
            ]
        elif prob_pct >= 35.0:
            color = "#f59e0b"
            status_badge = f"{prob_pct}% Estimated CAD Probability"
            summary = (
                f"Evaluation indicates an estimated {prob_pct}% probability of coronary artery disease. "
                "Certain cardiovascular parameters show borderline or intermediate elevation. "
                "Recommended Clinical Next Steps: Periodic cardiovascular screening, ambulatory blood pressure monitoring, "
                "fasting lipid panel re-evaluation within 3-6 months, and adoption of Mediterranean dietary patterns."
            )
            recommendations = [
                "Re-check fasting lipid panel (Total Chol, LDL, HDL, Triglycerides) in 3 to 6 months.",
                "Initiate daily 30-45 minutes of moderate aerobic exercise (Zone-2 brisk walking).",
                "Follow a sodium-restricted (< 2,000 mg/day) and Mediterranean-style diet.",
                "Ensure consistent 7-9 hours of nightly restorative sleep."
            ]
        else:
            color = "#10b981"
            status_badge = f"{prob_pct}% Estimated CAD Probability"
            summary = (
                f"Evaluation indicates an estimated {prob_pct}% probability of coronary artery disease. "
                "The patient demonstrates a favorable baseline cardiovascular and metabolic profile. "
                "Recommended Clinical Next Steps: Continue routine preventive health screenings, maintain daily physical activity, "
                "and sustain cardioprotective lifestyle habits."
            )
            recommendations = [
                "Continue annual routine health wellness checks and periodic lipid monitoring.",
                "Maintain daily physical activity target of 8,000-10,000 steps.",
                "Keep systolic blood pressure in the optimal 110-120 mmHg range.",
                "Sustain a balanced whole-food diet rich in dietary fiber and omega-3 fatty acids."
            ]

        factors = self._extract_risk_factors(patient_dict, prob_pct)

        return {
            "cad_probability_pct": prob_pct,
            "status_badge": status_badge,
            "status_color": color,
            "clinical_summary": summary,
            "clinical_recommendations": recommendations,
            "risk_factors_breakdown": factors,
            "patient_input": patient_dict,
            "medical_disclaimer": (
                "Notice: This prediction is generated by statistical machine learning models (trained on clinical benchmarks) "
                "for educational and clinical workflow support. It does not replace formal physician examination or clinical diagnostic imaging."
            )
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Runs batch inference over a cohort of patients."""
        probs = self.pipeline.predict_proba(df)[:, 1]
        results_df = df.copy()
        results_df["cad_probability_pct"] = (probs * 100).round(1)
        return results_df

    def _extract_risk_factors(self, p: Dict[str, Any], prob_pct: float) -> List[Dict[str, Any]]:
        factors = []
        
        # Systolic BP
        sbp = float(p.get("resting_bp", 120))
        if sbp >= 140:
            factors.append({"factor": "Systolic Blood Pressure", "value": f"{int(sbp)} mmHg", "category": "Hemodynamic Parameter", "clinical_rationale": "Elevated pressure increases arterial wall shear stress and accelerates endothelial dysfunction."})
        elif sbp <= 120:
            factors.append({"factor": "Systolic Blood Pressure", "value": f"{int(sbp)} mmHg", "category": "Optimal Hemodynamic", "clinical_rationale": "Blood pressure is within optimal physiological range (< 120 mmHg)."})

        # LDL Cholesterol
        ldl_val = float(p.get("ldl", 100))
        if ldl_val >= 130:
            factors.append({"factor": "LDL Cholesterol", "value": f"{int(ldl_val)} mg/dL", "category": "Atherogenic Lipid", "clinical_rationale": "Atherogenic lipoprotein that traverses endothelial barrier and initiates intimal plaque formation."})
        elif ldl_val < 100:
            factors.append({"factor": "LDL Cholesterol", "value": f"{int(ldl_val)} mg/dL", "category": "Optimal Lipid Target", "clinical_rationale": "LDL-C is at target level, minimizing atherogenic plaque deposition."})

        # HDL Cholesterol
        hdl_val = float(p.get("hdl", 50))
        if hdl_val >= 50:
            factors.append({"factor": "HDL Cholesterol", "value": f"{int(hdl_val)} mg/dL", "category": "Cardioprotective Biomarker", "clinical_rationale": "Facilitates reverse cholesterol transport, clearing excess sterols from vascular walls."})
        elif hdl_val < 40:
            factors.append({"factor": "HDL Cholesterol", "value": f"{int(hdl_val)} mg/dL", "category": "Reduced HDL", "clinical_rationale": "Suboptimal HDL reduces reverse cholesterol transport efficiency."})

        # ST Depression
        st_val = float(p.get("st_depression", 0.0))
        if st_val >= 1.0:
            factors.append({"factor": "ST Segment Depression", "value": f"{st_val} mm", "category": "Electrocardiographic Finding", "clinical_rationale": "Horizontal or downsloping ST deviation during exertion indicates subendocardial ischemia."})

        # Chest Pain Type
        cp = str(p.get("chest_pain_type", "asymptomatic"))
        if cp == "typical_angina":
            factors.append({"factor": "Chest Discomfort Characteristic", "value": "Typical Angina", "category": "Symptom Presentation", "clinical_rationale": "Substernal chest pressure brought on by exertion and relieved by rest or nitroglycerin."})
        elif cp == "atypical_angina":
            factors.append({"factor": "Chest Discomfort Characteristic", "value": "Atypical Angina", "category": "Symptom Presentation", "clinical_rationale": "Presents with 2 of the 3 classic Diamond-Forrester angina criteria."})

        # Tobacco Smoking
        if int(p.get("smoking", 0)) == 1:
            factors.append({"factor": "Active Tobacco Use", "value": "Present", "category": "Lifestyle Factor", "clinical_rationale": "Nicotine and combustion oxidants accelerate coronary vasoconstriction and platelet aggregation."})

        # Diabetes
        if int(p.get("diabetes", 0)) == 1:
            factors.append({"factor": "Glycemic Status (Diabetes)", "value": "Positive", "category": "Metabolic Factor", "clinical_rationale": "Chronic hyperglycemia and insulin resistance accelerate microvascular and macrovascular disease."})

        # Major Vessels
        mv = int(p.get("major_vessels", 0))
        if mv > 0:
            factors.append({"factor": "Coronary Vessel Involvement", "value": f"{mv} Vessels", "category": "Fluoroscopic Finding", "clinical_rationale": f"{mv} major coronary arteries demonstrate significant (>50%) luminal obstruction."})

        # Age
        age_val = int(p.get("age", 50))
        if age_val >= 55:
            factors.append({"factor": "Age Variable", "value": f"{age_val} Years", "category": "Demographic Profile", "clinical_rationale": "Age-related arterial stiffening and cumulative lifetime biomarker exposure."})

        if not factors:
            factors.append({"factor": "Clinical Parameter Profile", "value": "Evaluated", "category": "Baseline Metrics", "clinical_rationale": "Biomarkers and electrocardiographic inputs analyzed across all model features."})

        return factors
