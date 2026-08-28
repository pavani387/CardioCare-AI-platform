"""
CardioCare AI Command-Line Interface.
Evaluate CAD patient risk directly from the terminal.
"""

import argparse
from src.predict import CADPredictor
from src.utils import get_sample_clinical_profiles

def main():
    parser = argparse.ArgumentParser(description="CardioCare AI CAD Risk Evaluator")
    parser.add_argument("--preset", choices=["high_risk", "healthy"], help="Load pre-configured sample profile")
    args = parser.parse_args()

    predictor = CADPredictor()
    presets = get_sample_clinical_profiles()

    profile = presets.get(args.preset or "high_risk")
    print("\n=== Evaluating Clinical Profile ===")
    res = predictor.predict_patient(profile)
    print(f"CAD Probability: {res['cad_probability_pct']}%")
    print(f"Risk Tier: {res['risk_badge']}")
    print(f"Clinical Summary: {res['risk_summary']}\n")

if __name__ == "__main__":
    main()
