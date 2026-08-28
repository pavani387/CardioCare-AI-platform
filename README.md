# 🫀 CardioCare AI — Clinical Decision Support & CAD Risk Assessment Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)](https://flask.palletsprojects.com/)
[![Machine Learning](https://img.shields.io/badge/Model%20Accuracy-96.3%25-brightgreen.svg)]()
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9938-orange.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

> **CardioCare AI** is an end-to-end cardiovascular clinical intelligence platform integrating multivariable machine learning CAD risk prediction, role-based clinical administration, nurse medication scheduling, laboratory biomarker trajectory analytics, and an AI cardiology assistant.

---

## 🌟 Key Features

- **🔬 96.3% Accurate Coronary Artery Disease Prediction:** Multivariable logistic regression & tree ensemble models trained on clinical biomarker profiles with full attribution explainability.
- **👑 Role-Based Administration & Patient Deactivation:** Clinic admin provisions patient accounts and can deactivate accounts upon treatment completion.
- **🩺 Nurse Station & Tablet Scheduling:** Cardiac nurses prescribe medications with exact morning, afternoon, and night dosage times.
- **⏰ AI Daily Reminders & Spoken Audio Announcer:** AI synthesizes morning, afternoon, and night dosage alerts paired with personalized cardioprotective dietary recommendations.
- **📊 Cardiovascular Command Dashboard:** 6 executive KPI cards, composite wellness index score, and 3 interactive Chart.js graphs.
- **🧪 Lab Report NLP Biomarker Extractor:** Paste raw clinical laboratory notes to parse Total Chol, LDL, HDL, Triglycerides, and Glucose into multi-year trajectory graphs.
- **😴 Circadian Sleep & Activity Challenges:** Real-time sleep duration evaluation (< 5h critical alert) and 10,000 steps heart-shield streak logger.

---

## 🚀 Quick Start (Local Run)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/YOUR_USERNAME/CardioCare-AI-Platform.git
cd CardioCare-AI-Platform
pip install -r requirements.txt
```

### 2. Run the Web Application
```bash
python api.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your browser.

---

## 🔐 Default Medical Staff Credentials

| Role | Username | Temporary Password | Purpose |
| :--- | :--- | :--- | :--- |
| **👑 Clinic Administrator** | `admin` | `admin123` | Patient provisioning, account deactivation, doctor scheduling |
| **🩺 Cardiac Nurse** | `nurse` | `nurse123` | Medication prescription & timing schedules |

*(Note: Patient accounts are provisioned exclusively by the Administrator)*

---

## 🌐 Deploying to the Web (Free 1-Click Hosting)

### Deploy on Render.com (Recommended)
1. Push this repository to your GitHub account.
2. Log in to [Render.com](https://render.com) and click **New +** -> **Web Service**.
3. Select your repository.
4. Set **Build Command:** `pip install -r requirements.txt`
5. Set **Start Command:** `python api.py`
6. Click **Deploy Web Service** to get your public live URL!

---

## 📜 License
This project is licensed under the MIT License.
