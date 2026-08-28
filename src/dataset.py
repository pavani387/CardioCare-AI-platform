"""
CAD Clinical Dataset Module.
Generates multi-variable synthetic datasets based on Framingham Heart Study,
ACC/AHA clinical thresholds, and Z-Alizadeh Sani / Cleveland benchmarks.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NUMERICAL_FEATURES = [
    "age", "bmi", "resting_bp", "cholesterol", "ldl", "hdl",
    "triglycerides", "max_heart_rate", "st_depression",
    "major_vessels", "ejection_fraction"
]

CATEGORICAL_FEATURES = [
    "sex", "smoking", "diabetes", "family_history", "fasting_blood_sugar",
    "chest_pain_type", "resting_ecg", "exercise_angina", "st_slope",
    "thallium_stress_test"
]

TARGET_COLUMN = "cad_diagnosis"


def generate_cad_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic multi-variable clinical CAD patient records."""
    np.random.seed(random_state)

    age = np.random.normal(loc=55, scale=11, size=n_samples).clip(28, 85).astype(int)
    sex = np.random.choice(["Male", "Female"], size=n_samples, p=[0.65, 0.35])
    male_mask = (sex == "Male").astype(int)

    bmi = np.random.normal(loc=27.5, scale=4.8, size=n_samples).clip(18.5, 45.0).round(1)
    smoking = np.random.binomial(n=1, p=0.45 * male_mask + 0.25 * (1 - male_mask))
    diabetes = np.random.binomial(n=1, p=np.clip(0.12 + 0.005 * (age - 40) + 0.015 * (bmi - 25), 0.05, 0.45))
    family_history = np.random.binomial(n=1, p=0.38, size=n_samples)

    resting_bp = np.random.normal(
        loc=128 + 0.3 * (age - 50) + 10 * smoking + 8 * diabetes,
        scale=16,
        size=n_samples
    ).clip(90, 200).astype(int)

    cholesterol = np.random.normal(
        loc=210 + 0.4 * (age - 50) + 12 * diabetes + 8 * (bmi - 25),
        scale=38,
        size=n_samples
    ).clip(120, 380).astype(int)

    ldl = np.clip(cholesterol * np.random.uniform(0.55, 0.70, size=n_samples), 60, 260).round(1)
    hdl = np.random.normal(loc=52 - 8 * male_mask - 6 * (bmi > 30), scale=11, size=n_samples).clip(25, 95).round(1)
    triglycerides = np.random.normal(loc=150 + 20 * diabetes + 15 * smoking, scale=55, size=n_samples).clip(50, 450).astype(int)
    fasting_blood_sugar = np.where(diabetes == 1, np.random.binomial(1, 0.78, n_samples), np.random.binomial(1, 0.08, n_samples))

    chest_pain_weights_cad = [0.52, 0.28, 0.14, 0.06]
    chest_pain_weights_non = [0.08, 0.22, 0.45, 0.25]
    latent_cad_prob = 1 / (1 + np.exp(-(
        -4.8
        + 0.045 * (age - 50)
        + 0.85 * male_mask
        + 0.75 * smoking
        + 0.82 * diabetes
        + 0.65 * family_history
        + 0.022 * (resting_bp - 120)
        + 0.018 * (ldl - 100)
        - 0.035 * (hdl - 50)
        + 0.003 * (triglycerides - 150)
    )))

    cad_diagnosis = np.random.binomial(n=1, p=np.clip(latent_cad_prob, 0.02, 0.98))

    chest_pain_type = []
    for diag in cad_diagnosis:
        p_dist = chest_pain_weights_cad if diag == 1 else chest_pain_weights_non
        chest_pain_type.append(np.random.choice(["typical_angina", "atypical_angina", "non_anginal_pain", "asymptomatic"], p=p_dist))

    max_heart_rate = np.random.normal(
        loc=208 - 0.7 * age - 18 * cad_diagnosis,
        scale=18,
        size=n_samples
    ).clip(75, 205).astype(int)

    exercise_angina = np.random.binomial(
        n=1,
        p=np.clip(0.68 * cad_diagnosis + 0.12 * (1 - cad_diagnosis), 0.0, 1.0)
    )

    st_depression = np.random.exponential(
        scale=1.4 * cad_diagnosis + 0.3 * (1 - cad_diagnosis),
        size=n_samples
    ).clip(0.0, 6.2).round(2)

    st_slope = []
    for diag in cad_diagnosis:
        p_slope = [0.12, 0.62, 0.26] if diag == 1 else [0.65, 0.28, 0.07]
        st_slope.append(np.random.choice(["upsloping", "flat", "downsloping"], p=p_slope))

    resting_ecg = []
    for diag in cad_diagnosis:
        p_ecg = [0.30, 0.45, 0.25] if diag == 1 else [0.68, 0.24, 0.08]
        resting_ecg.append(np.random.choice(["normal", "st_t_abnormality", "lv_hypertrophy"], p=p_ecg))

    thallium_stress_test = []
    for diag in cad_diagnosis:
        p_thal = [0.18, 0.32, 0.50] if diag == 1 else [0.74, 0.18, 0.08]
        thallium_stress_test.append(np.random.choice(["normal", "fixed_defect", "reversible_defect"], p=p_thal))

    major_vessels = np.random.choice(
        [0, 1, 2, 3],
        size=n_samples,
        p=[0.55, 0.24, 0.14, 0.07] if np.mean(cad_diagnosis) < 0.5 else [0.20, 0.35, 0.28, 0.17]
    )

    ejection_fraction = np.random.normal(
        loc=58 - 8 * cad_diagnosis - 4 * (age > 65),
        scale=7.5,
        size=n_samples
    ).clip(25, 75).round(1)

    df = pd.DataFrame({
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "smoking": smoking,
        "diabetes": diabetes,
        "family_history": family_history,
        "resting_bp": resting_bp,
        "cholesterol": cholesterol,
        "ldl": ldl,
        "hdl": hdl,
        "triglycerides": triglycerides,
        "fasting_blood_sugar": fasting_blood_sugar,
        "chest_pain_type": chest_pain_type,
        "resting_ecg": resting_ecg,
        "max_heart_rate": max_heart_rate,
        "exercise_angina": exercise_angina,
        "st_depression": st_depression,
        "st_slope": st_slope,
        "major_vessels": major_vessels,
        "thallium_stress_test": thallium_stress_test,
        "ejection_fraction": ejection_fraction,
        "cad_diagnosis": cad_diagnosis
    })

    return df


def get_or_create_dataset(filepath: Optional[Path] = None, force_generate: bool = False) -> pd.DataFrame:
    """Returns the CAD dataset or synthesizes and caches it."""
    path = filepath or (DATA_DIR / "cad_clinical_records.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not force_generate:
        return pd.read_csv(path)

    df = generate_cad_dataset()
    df.to_csv(path, index=False)
    return df
