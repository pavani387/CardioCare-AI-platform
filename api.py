"""
Production REST API & Full-Stack Web Server for CardioCare AI.
Provides CORS-enabled endpoints for CAD prediction, nurse prescriptions,
admin provisioning, sleep tracking, lab extraction, and serves index.html.
"""

import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import pandas as pd

from src.auth import (
    authenticate_user,
    create_patient_user,
    change_user_password,
    admin_reset_password,
    list_all_users,
    toggle_patient_status,
    delete_patient_user,
    USERS_DATABASE
)
from src.dataset import get_or_create_dataset
from src.explainability import (
    get_global_feature_importances,
    simulate_what_if_scenario,
)
from src.food_advisor import evaluate_food_item
from src.lab_analyzer import (
    add_lab_record_to_history,
    extract_biomarkers_from_text,
    get_lab_time_series,
)
from src.models import MODELS_DIR
from src.predict import CADPredictor
from src.prescriptions import (
    add_nurse_prescription,
    get_patient_prescriptions,
    delete_prescription
)
from src.sleep_activity import (
    get_activity_data,
    get_sleep_analytics,
    log_daily_steps,
    log_sleep,
    evaluate_sleep_entry,
)
from src.utils import get_sample_clinical_profiles

app = Flask(__name__, template_folder="templates")
CORS(app)

_predictor_instance = None

def get_predictor() -> CADPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CADPredictor()
    return _predictor_instance


DOCTORS_DATABASE = [
    {
        "id": "DOC-1",
        "name": "Dr. Sarah Jenkins, MD, FACC",
        "specialty": "Interventional Cardiology & Coronary Angioplasty",
        "hospital": "CardioCare Heart Institute",
        "experience": "18 Years",
        "rating": 4.9,
        "avatar": "👩‍⚕️",
        "timings": "09:00 AM - 01:00 PM",
        "available_days": "Mon, Wed, Fri"
    },
    {
        "id": "DOC-2",
        "name": "Dr. Robert Vance, MD, FSCAI",
        "specialty": "Preventive Cardiology & Lipidology",
        "hospital": "Metropolitan Cardiac Center",
        "experience": "22 Years",
        "rating": 4.95,
        "avatar": "👨‍⚕️",
        "timings": "02:00 PM - 06:00 PM",
        "available_days": "Tue, Thu, Sat"
    },
    {
        "id": "DOC-3",
        "name": "Dr. Elena Rostova, MD, PhD",
        "specialty": "Non-Invasive Imaging & Cardiac MRI/CT",
        "hospital": "Advanced Heart Diagnostics",
        "experience": "15 Years",
        "rating": 4.88,
        "avatar": "👩‍⚕️",
        "timings": "10:00 AM - 03:00 PM",
        "available_days": "Mon - Fri"
    }
]

APPOINTMENTS_STORE = []

MEDICINES_REFERENCE = [
    {"category": "Statins (HMG-CoA Reductase Inhibitors)", "common_examples": ["Atorvastatin (Lipitor)", "Rosuvastatin (Crestor)"], "purpose": "Lowers LDL cholesterol synthesis and stabilizes atheromatous plaques."},
    {"category": "Antiplatelet Agents", "common_examples": ["Aspirin (81mg)", "Clopidogrel (Plavix)"], "purpose": "Inhibits platelet aggregation, preventing coronary thrombosis."},
    {"category": "Beta-Blockers", "common_examples": ["Metoprolol", "Carvedilol", "Bisoprolol"], "purpose": "Reduces heart rate, myocardial oxygen demand, and blood pressure."},
    {"category": "ACE Inhibitors / ARBs", "common_examples": ["Ramipril", "Lisinopril", "Losartan"], "purpose": "Lowers blood pressure and halts adverse left ventricular remodeling."}
]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "CardioCare AI API",
        "timestamp": datetime.now().isoformat()
    }), 200


@app.route("/predict", methods=["POST"])
def predict_single():
    try:
        data = request.get_json(force=True)
        pred = get_predictor()
        result = pred.predict_patient(data)
        return jsonify({"success": True, "data": result}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/batch-predict", methods=["POST"])
def predict_batch():
    try:
        data = request.get_json(force=True)
        patients = data.get("patients", [])
        if not patients:
            return jsonify({"error": "No patient records provided"}), 400
        df = pd.DataFrame(patients)
        pred = get_predictor()
        scored_df = pred.predict_batch(df)
        return jsonify({
            "success": True,
            "total_scored": len(scored_df),
            "results": scored_df.to_dict(orient="records")
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/metrics", methods=["GET"])
def get_metrics():
    metrics_path = MODELS_DIR / "model_metrics.json"
    if not metrics_path.exists():
        return jsonify({"error": "Model metrics not found. Train models first."}), 404
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return jsonify({"success": True, "metrics": metrics}), 200


@app.route("/sample-patients", methods=["GET"])
def get_sample_patients():
    return jsonify({"success": True, "sample_profiles": get_sample_clinical_profiles()}), 200


@app.route("/api/food-check", methods=["POST"])
def check_food():
    try:
        req = request.get_json(force=True) or {}
        food_query = req.get("food", "")
        patient_profile = req.get("patient_profile", None)
        result = evaluate_food_item(food_query, patient_profile)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# =========================================================================
# AUTHENTICATION & USER MANAGEMENT
# =========================================================================
@app.route("/api/auth/login", methods=["POST"])
def api_login():
    try:
        data = request.get_json(force=True) or {}
        username = data.get("username", "")
        password = data.get("password", "")
        auth_result = authenticate_user(username, password)
        if not auth_result.get("authenticated"):
            error_msg = auth_result.get("error", "Invalid username or password.")
            status_code = 403 if auth_result.get("is_deactivated") else 401
            return jsonify({"success": False, "error": error_msg, "is_deactivated": auth_result.get("is_deactivated", False)}), status_code
        
        user = auth_result["user"]
        return jsonify({
            "success": True,
            "message": f"Welcome back, {user['full_name']}!",
            "user": user
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/auth/create-user", methods=["POST"])
def api_create_user():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        new_username = data.get("username", "")
        new_password = data.get("password", "")
        full_name = data.get("full_name", "")
        email = data.get("email", "")
        phone = data.get("phone", "")
        age = data.get("age", 50)
        assigned_doctor = data.get("assigned_doctor", "Dr. Sarah Jenkins, MD, FACC")

        result = create_patient_user(
            admin_username=admin_username,
            new_username=new_username,
            new_password=new_password,
            full_name=full_name,
            email=email,
            phone=phone,
            age=age,
            assigned_doctor=assigned_doctor
        )
        status_code = 201 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/auth/change-password", methods=["POST"])
def api_change_password():
    try:
        data = request.get_json(force=True) or {}
        username = data.get("username", "")
        old_password = data.get("old_password", "")
        new_password = data.get("new_password", "")

        result = change_user_password(username, old_password, new_password)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/auth/admin-reset-password", methods=["POST"])
def api_admin_reset_password():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        target_username = data.get("target_username", "")
        new_password = data.get("new_password", "")

        result = admin_reset_password(admin_username, target_username, new_password)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500



@app.route("/api/auth/toggle-patient-status", methods=["POST"])
def api_toggle_patient_status():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        target_username = data.get("target_username", "")
        active = data.get("active", True)

        from src.auth import toggle_patient_status
        result = toggle_patient_status(admin_username, target_username, active)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/auth/delete-patient", methods=["POST"])
def api_delete_patient():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        target_username = data.get("target_username", "")

        from src.auth import delete_patient_user
        result = delete_patient_user(admin_username, target_username)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/dashboard/stats", methods=["GET"])
def api_dashboard_stats():
    try:
        from src.sleep_activity import SLEEP_RECORDS, ACTIVITY_STORE
        from src.lab_analyzer import LAB_TIME_SERIES_STORE

        has_sleep = len(SLEEP_RECORDS) > 0
        has_activity = len(ACTIVITY_STORE.get("daily_logs", [])) > 0
        has_labs = len(LAB_TIME_SERIES_STORE) > 0

        has_any_data = has_sleep or has_activity or has_labs

        latest_sleep = SLEEP_RECORDS[-1] if has_sleep else None
        latest_lab = LAB_TIME_SERIES_STORE[-1] if has_labs else None

        return jsonify({
            "success": True,
            "has_data": has_any_data,
            "latest_bp": latest_sleep.get("resting_bp") if latest_sleep else None,
            "latest_hr": latest_sleep.get("resting_hr") if latest_sleep else None,
            "total_steps": ACTIVITY_STORE.get("total_steps_this_week", 0),
            "current_streak": ACTIVITY_STORE.get("current_streak_days", 0),
            "latest_lab": latest_lab,
            "sleep_records_count": len(SLEEP_RECORDS),
            "lab_records_count": len(LAB_TIME_SERIES_STORE),
            "activity_logs_count": len(ACTIVITY_STORE.get("daily_logs", []))
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/auth/users", methods=["GET"])
def api_list_users():
    try:
        admin_username = request.args.get("admin_username", "")
        result = list_all_users(admin_username)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# =========================================================================
# LAB REPORT & TIME SERIES
# =========================================================================
@app.route("/api/lab-report/extract", methods=["POST"])
def api_extract_lab():
    try:
        data = request.get_json(force=True) or {}
        raw_text = data.get("report_text", "")
        date_str = data.get("date", datetime.now().strftime("%Y-%m-%d"))
        source = data.get("source", "Uploaded Clinical Report")

        extracted = extract_biomarkers_from_text(raw_text)
        add_lab_record_to_history(
            date_str=date_str,
            total_cholesterol=extracted.get("total_cholesterol"),
            ldl=extracted.get("ldl"),
            hdl=extracted.get("hdl"),
            triglycerides=extracted.get("triglycerides"),
            glucose=extracted.get("glucose"),
            source=source
        )
        return jsonify({
            "success": True,
            "message": "Biomarkers extracted and trajectory updated!",
            "extracted": extracted,
            "time_series": get_lab_time_series()
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/lab-report/time-series", methods=["GET"])
def api_lab_time_series():
    return jsonify({"success": True, "records": get_lab_time_series()}), 200


# =========================================================================
# SLEEP TRACKING & REAL-TIME EVALUATION
# =========================================================================
@app.route("/api/sleep/analytics", methods=["GET"])
def api_sleep_analytics():
    return jsonify(get_sleep_analytics()), 200


@app.route("/api/sleep/evaluate", methods=["POST"])
def api_evaluate_sleep():
    try:
        data = request.get_json(force=True) or {}
        dur = float(data.get("duration_hours", 7.5))
        qual = data.get("quality", "Good")
        bp = int(data.get("resting_bp", 130))
        result = evaluate_sleep_entry(dur, qual, bp)
        return jsonify({"success": True, "evaluation": result}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/sleep/log", methods=["POST"])
def api_log_sleep():
    try:
        data = request.get_json(force=True) or {}
        dur = float(data.get("duration_hours", 7.5))
        qual = data.get("quality", "Good")
        deep = int(data.get("deep_sleep_pct", 20))
        bp = int(data.get("resting_bp", 130))
        hr = int(data.get("resting_hr", 72))
        glu = int(data.get("fasting_glucose", 95))
        dt = data.get("date")

        res = log_sleep(
            duration_hours=dur,
            quality=qual,
            deep_sleep_pct=deep,
            resting_bp=bp,
            resting_hr=hr,
            fasting_glucose=glu,
            date_str=dt
        )
        return jsonify({
            "success": True,
            "message": "Sleep record logged successfully!",
            "record": res.get("record"),
            "evaluation": res.get("evaluation"),
            "analytics": get_sleep_analytics()
        }), 201
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# =========================================================================
# ACTIVITY CHALLENGES & BADGES
# =========================================================================
@app.route("/api/activity/dashboard", methods=["GET"])
def api_activity_dashboard():
    return jsonify(get_activity_data()), 200


@app.route("/api/activity/log-steps", methods=["POST"])
def api_log_steps():
    try:
        data = request.get_json(force=True) or {}
        steps = int(data.get("steps", 0))
        active_mins = int(data.get("active_minutes", 30))
        res = log_daily_steps(steps, active_mins)
        return jsonify(res), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# =========================================================================
# DOCTORS & APPOINTMENTS
# =========================================================================
@app.route("/api/doctors", methods=["GET"])
def get_doctors():
    return jsonify({"success": True, "doctors": DOCTORS_DATABASE}), 200


@app.route("/api/appointments", methods=["GET", "POST"])
def handle_appointments():
    if request.method == "GET":
        return jsonify({"success": True, "appointments": APPOINTMENTS_STORE}), 200

    try:
        data = request.get_json(force=True)
        if not data.get("patient_name") or not data.get("doctor_name"):
            return jsonify({"error": "Patient name and Doctor selection required"}), 400

        apt_id = f"APT-{1000 + len(APPOINTMENTS_STORE) + 1}"
        new_apt = {
            "id": apt_id,
            "patient_name": data.get("patient_name"),
            "patient_email": data.get("patient_email", "patient@cardiocare.com"),
            "patient_phone": data.get("patient_phone", "+1 (555) 000-0000"),
            "patient_age": data.get("patient_age", 50),
            "doctor_name": data.get("doctor_name"),
            "doctor_specialty": data.get("doctor_specialty", "Cardiology"),
            "date": data.get("date", str(datetime.now().date())),
            "time": data.get("time", "10:00 AM"),
            "mode": data.get("mode", "Online Video Consultation"),
            "reason": data.get("reason", "Cardiology Consultation"),
            "status": "Pending Admin Approval",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
        }
        APPOINTMENTS_STORE.insert(0, new_apt)
        return jsonify({
            "success": True,
            "message": "Appointment requested! Awaiting clinic admin approval.",
            "appointment": new_apt
        }), 201
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/appointments/action", methods=["POST"])
def handle_appointment_action():
    try:
        data = request.get_json(force=True)
        admin_username = data.get("admin_username", "")
        apt_id = data.get("appointment_id", "")
        action = data.get("action", "").upper()

        admin_u = USERS_DATABASE.get(admin_username.strip().lower())
        if not admin_u or admin_u.get("role") != "ADMIN":
            return jsonify({"success": False, "error": "Unauthorized: Only Admin can approve/reject appointments."}), 403

        for apt in APPOINTMENTS_STORE:
            if apt["id"] == apt_id:
                apt["status"] = "Approved" if action == "APPROVE" else "Rejected"
                return jsonify({
                    "success": True,
                    "message": f"Appointment {apt_id} status updated to {apt['status']}!",
                    "appointment": apt
                }), 200

        return jsonify({"success": False, "error": "Appointment not found"}), 404
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/medicines-info", methods=["GET"])
def get_medicines_info():
    return jsonify({"success": True, "medicines": MEDICINES_REFERENCE}), 200


# =========================================================================
# NURSE PRESCRIPTIONS & PATIENT SCHEDULE API
# =========================================================================
@app.route("/api/prescriptions", methods=["GET"])
def api_get_prescriptions():
    patient_username = request.args.get("patient_username", "")
    prescriptions = get_patient_prescriptions(patient_username)
    return jsonify({"success": True, "prescriptions": prescriptions}), 200


@app.route("/api/prescriptions/nurse-issue", methods=["POST"])
def api_nurse_issue_prescription():
    try:
        data = request.get_json(force=True) or {}
        nurse_username = data.get("nurse_username", "")
        nurse_name = data.get("nurse_name", "Nurse Clara Vance, RN, BSN")
        patient_username = data.get("patient_username", "")
        patient_name = data.get("patient_name", "")
        med_name = data.get("medicine_name", "")
        dosage = data.get("dosage", "")
        t_morn = data.get("timing_morning", False)
        t_aft = data.get("timing_afternoon", False)
        t_night = data.get("timing_night", False)
        morning_time = data.get("morning_time", "08:00 AM")
        afternoon_time = data.get("afternoon_time", "01:00 PM")
        night_time = data.get("night_time", "08:00 PM")
        instructions = data.get("instructions", "")
        doc = data.get("prescribing_doctor", "Dr. Sarah Jenkins, MD, FACC")

        res = add_nurse_prescription(
            nurse_username=nurse_username,
            nurse_name=nurse_name,
            patient_username=patient_username,
            patient_name=patient_name,
            medicine_name=med_name,
            dosage=dosage,
            timing_morning=t_morn,
            timing_afternoon=t_aft,
            timing_night=t_night,
            morning_time=morning_time,
            afternoon_time=afternoon_time,
            night_time=night_time,
            instructions=instructions,
            prescribing_doctor=doc
        )
        return jsonify(res), 201
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/prescriptions/<rx_id>", methods=["DELETE"])
def api_delete_prescription(rx_id):
    try:
        deleted = delete_prescription(rx_id)
        if deleted:
            return jsonify({"success": True, "message": f"Prescription {rx_id} discontinued."}), 200
        return jsonify({"success": False, "error": "Prescription not found."}), 404
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500



# =========================================================================
# ADMIN DOCTOR AVAILABILITY & TIMINGS MANAGEMENT
# =========================================================================

@app.route("/api/doctors/template", methods=["GET"])
def download_doctors_template():
    csv_data = (
        "name,specialty,hospital,timings,available_days,experience,rating,status\n"
        "Dr. Marcus Brody MD,Electrophysiology & Arrhythmia,CardioCare Heart Institute,08:00 AM - 12:00 PM,Mon Wed Fri,16 Years,4.92,Available\n"
        "Dr. Kimberly Chen MD,Heart Failure & Transplant,Metro Cardiac Center,01:00 PM - 05:00 PM,Tue Thu Sat,14 Years,4.89,Available\n"
        "Dr. James Alistair MD,Pediatric & Adult Congenital,Advanced Heart Diagnostics,09:00 AM - 02:00 PM,Mon - Thu,20 Years,4.95,Available\n"
    )
    return csv_data, 200, {
        "Content-Type": "text/csv",
        "Content-Disposition": "attachment; filename=doctors_schedule_template.csv"
    }


@app.route("/api/doctors/upload", methods=["POST"])
def upload_available_doctors():
    try:
        from src.auth import USERS_DATABASE
        admin_username = ""
        csv_text = ""
        doctors_to_add = []

        # Check if multipart file upload
        if "file" in request.files:
            uploaded_file = request.files["file"]
            admin_username = request.form.get("admin_username", "admin")
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            csv_text = content
        else:
            data = request.get_json(force=True) or {}
            admin_username = data.get("admin_username", "")
            csv_text = data.get("csv_text", "")
            doctors_to_add = data.get("doctors", [])

        admin_u = USERS_DATABASE.get(admin_username.strip().lower())
        if not admin_u or admin_u.get("role") != "ADMIN":
            return jsonify({"success": False, "error": "Unauthorized: Only Admin can upload doctors."}), 403

        added_count = 0
        updated_count = 0

        # If CSV text was provided
        if csv_text.strip():
            reader = csv.DictReader(io.StringIO(csv_text.strip()))
            for row in reader:
                name = row.get("name", "").strip()
                if not name: continue

                specialty = row.get("specialty", "Cardiologist").strip()
                hospital = row.get("hospital", "CardioCare Heart Center").strip()
                timings = row.get("timings", "09:00 AM - 01:00 PM").strip()
                available_days = row.get("available_days", "Mon - Fri").strip()
                experience = row.get("experience", "10+ Years").strip()
                rating = float(row.get("rating", 4.9)) if row.get("rating") else 4.9
                status = row.get("status", "Available").strip()
                avatar = row.get("avatar", "👨‍⚕️" if "dr." in name.lower() and not ("sarah" in name.lower() or "kimberly" in name.lower() or "elena" in name.lower() or "clara" in name.lower()) else "👩‍⚕️")

                # Check if doctor already exists (update if so)
                existing = next((d for d in DOCTORS_DATABASE if d["name"].lower() == name.lower()), None)
                if existing:
                    existing["specialty"] = specialty
                    existing["hospital"] = hospital
                    existing["timings"] = timings
                    existing["available_days"] = available_days
                    existing["experience"] = experience
                    existing["rating"] = rating
                    existing["status"] = status
                    updated_count += 1
                else:
                    new_id = f"DOC-{len(DOCTORS_DATABASE) + 1}"
                    DOCTORS_DATABASE.append({
                        "id": new_id,
                        "name": name,
                        "specialty": specialty,
                        "hospital": hospital,
                        "timings": timings,
                        "available_days": available_days,
                        "experience": experience,
                        "rating": rating,
                        "avatar": avatar,
                        "status": status
                    })
                    added_count += 1

        elif doctors_to_add:
            for doc in doctors_to_add:
                name = doc.get("name", "").strip()
                if not name: continue
                new_id = f"DOC-{len(DOCTORS_DATABASE) + 1}"
                DOCTORS_DATABASE.append({
                    "id": new_id,
                    "name": name,
                    "specialty": doc.get("specialty", "Cardiology"),
                    "hospital": doc.get("hospital", "CardioCare Center"),
                    "timings": doc.get("timings", "09:00 AM - 01:00 PM"),
                    "available_days": doc.get("available_days", "Mon - Fri"),
                    "experience": doc.get("experience", "10+ Years"),
                    "rating": float(doc.get("rating", 4.9)),
                    "avatar": doc.get("avatar", "👨‍⚕️"),
                    "status": doc.get("status", "Available")
                })
                added_count += 1

        return jsonify({
            "success": True,
            "message": f"Successfully processed doctor roster! Registered: {added_count} new doctors, Updated: {updated_count} existing doctors.",
            "total_doctors": len(DOCTORS_DATABASE),
            "doctors": DOCTORS_DATABASE
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/doctors/update", methods=["POST"])
def update_doctor_schedule():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        doc_id = data.get("doctor_id", "")
        new_timings = data.get("timings", "")
        new_days = data.get("available_days", "")
        new_hospital = data.get("hospital", "")
        status = data.get("status", "Available")

        admin_u = USERS_DATABASE.get(admin_username.strip().lower())
        if not admin_u or admin_u.get("role") != "ADMIN":
            return jsonify({"success": False, "error": "Unauthorized: Only Admin can update doctor availability."}), 403

        for doc in DOCTORS_DATABASE:
            if doc["id"] == doc_id:
                if new_timings: doc["timings"] = new_timings
                if new_days: doc["available_days"] = new_days
                if new_hospital: doc["hospital"] = new_hospital
                doc["status"] = status
                return jsonify({
                    "success": True,
                    "message": f"Schedule and timings for {doc['name']} updated successfully!",
                    "doctor": doc
                }), 200

        return jsonify({"success": False, "error": f"Doctor {doc_id} not found"}), 404
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/doctors/add", methods=["POST"])
def add_new_doctor():
    try:
        data = request.get_json(force=True) or {}
        admin_username = data.get("admin_username", "")
        name = data.get("name", "")
        specialty = data.get("specialty", "Cardiologist")
        hospital = data.get("hospital", "CardioCare Heart Center")
        timings = data.get("timings", "09:00 AM - 02:00 PM")
        days = data.get("available_days", "Mon - Fri")
        experience = data.get("experience", "10+ Years")
        avatar = data.get("avatar", "👨‍⚕️")

        admin_u = USERS_DATABASE.get(admin_username.strip().lower())
        if not admin_u or admin_u.get("role") != "ADMIN":
            return jsonify({"success": False, "error": "Unauthorized: Only Admin can add doctors."}), 403

        if not name:
            return jsonify({"success": False, "error": "Doctor name is required."}), 400

        new_id = f"DOC-{len(DOCTORS_DATABASE) + 1}"
        new_doc = {
            "id": new_id,
            "name": name,
            "specialty": specialty,
            "hospital": hospital,
            "timings": timings,
            "available_days": days,
            "experience": experience,
            "rating": 4.9,
            "avatar": avatar,
            "status": "Available"
        }
        DOCTORS_DATABASE.append(new_doc)
        return jsonify({
            "success": True,
            "message": f"Dr. {name} added to the clinic directory with timings: {timings} ({days})!",
            "doctor": new_doc
        }), 201
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# =========================================================================
# AI ASSISTANT SMART REMINDERS (MEDICINE TIMINGS + DIET SCHEDULE)
# =========================================================================
@app.route("/api/ai/daily-reminders", methods=["GET"])
def get_ai_daily_reminders():
    try:
        patient_username = request.args.get("patient_username", "johndoe")
        prescriptions = get_patient_prescriptions(patient_username)

        morning_rxs = [rx for rx in prescriptions if rx.get("timing_morning")]
        afternoon_rxs = [rx for rx in prescriptions if rx.get("timing_afternoon")]
        night_rxs = [rx for rx in prescriptions if rx.get("timing_night")]

        # AI Medication Alerts
        ai_medication_alerts = []
        if morning_rxs:
            meds_str = ", ".join([f"{r['medicine_name']} ({r['dosage']})" for r in morning_rxs])
            ai_medication_alerts.append({
                "slot": "Morning",
                "time": morning_rxs[0].get("morning_time", "08:00 AM"),
                "icon": "🌅",
                "badge_color": "#f59e0b",
                "medicines": meds_str,
                "ai_voice_message": f"Good morning! At {morning_rxs[0].get('morning_time', '08:00 AM')}, please take your morning dosage: {meds_str}.",
                "instructions": "Take with breakfast and a full glass of water. Do not skip morning doses.",
                "diet_pairing": "Pair with warm oatmeal, blueberries, and a handful of walnuts for heart-healthy soluble fiber."
            })
        if afternoon_rxs:
            meds_str = ", ".join([f"{r['medicine_name']} ({r['dosage']})" for r in afternoon_rxs])
            ai_medication_alerts.append({
                "slot": "Afternoon",
                "time": afternoon_rxs[0].get("afternoon_time", "01:00 PM"),
                "icon": "☀️",
                "badge_color": "#f97316",
                "medicines": meds_str,
                "ai_voice_message": f"Afternoon reminder: At {afternoon_rxs[0].get('afternoon_time', '01:00 PM')}, take {meds_str}.",
                "instructions": "Take post-lunch. Maintain hydration throughout the afternoon.",
                "diet_pairing": "Pair with a light Mediterranean lunch: Grilled salmon, quinoa, and steamed leafy greens with olive oil."
            })
        if night_rxs:
            meds_str = ", ".join([f"{r['medicine_name']} ({r['dosage']})" for r in night_rxs])
            ai_medication_alerts.append({
                "slot": "Night / Bedtime",
                "time": night_rxs[0].get("night_time", "08:00 PM"),
                "icon": "🌙",
                "badge_color": "#6366f1",
                "medicines": meds_str,
                "ai_voice_message": f"Bedtime reminder: At {night_rxs[0].get('night_time', '08:00 PM')}, please take your evening medication: {meds_str}.",
                "instructions": "Take with water 30 minutes before sleep. Supports nocturnal lipid regulation.",
                "diet_pairing": "Keep dinner light (e.g. lentil soup & greens). Avoid caffeine and heavy fried food before bedtime."
            })

        # AI Dietary Schedule
        ai_diet_schedule = [
            {
                "meal": "Cardioprotective Breakfast",
                "time": "08:30 AM",
                "icon": "🥣",
                "items": "Rolled oats with chia seeds, fresh blueberries, 4-5 walnuts, and unsweetened green tea.",
                "cardiac_benefit": "Beta-glucans in oatmeal bind intestinal bile salts to reduce circulating LDL-C."
            },
            {
                "meal": "Heart-Shield Lunch",
                "time": "01:30 PM",
                "icon": "🥗",
                "items": "Grilled wild salmon or skinless chicken breast, quinoa bowl, steamed broccoli, spinach, and 1 tbsp extra virgin olive oil.",
                "cardiac_benefit": "Rich in EPA/DHA Omega-3 fatty acids and polyphenols that enhance endothelial nitric oxide."
            },
            {
                "meal": "Aerobic Afternoon Snack",
                "time": "04:30 PM",
                "icon": "🍎",
                "items": "1 crisp organic apple with a handful of raw unsalted almonds.",
                "cardiac_benefit": "High in quercetin and magnesium, stabilizing peripheral vascular resistance."
            },
            {
                "meal": "Light Restorative Dinner",
                "time": "07:30 PM",
                "icon": "🍲",
                "items": "Mediterranean lentil soup, mixed vegetable salad with avocado, and lemon vinaigrette.",
                "cardiac_benefit": "High in plant protein and dietary potassium, supporting nocturnal blood pressure dipping."
            }
        ]

        # Spoken text summary for text-to-speech
        spoken_summary = (
            f"Hello! Here is your AI Cardiology Daily Schedule. "
            f"You have {len(prescriptions)} active medications prescribed by your Cardiac Nurse. "
        )
        if morning_rxs: spoken_summary += f"In the morning at {morning_rxs[0].get('morning_time', '08:00 AM')}, take your morning tablets. "
        if afternoon_rxs: spoken_summary += f"In the afternoon at {afternoon_rxs[0].get('afternoon_time', '01:00 PM')}, take your afternoon dose. "
        if night_rxs: spoken_summary += f"At bedtime at {night_rxs[0].get('night_time', '08:00 PM')}, take your evening dose. "
        spoken_summary += "Remember to stay hydrated and follow your Mediterranean meal schedule today."

        return jsonify({
            "success": True,
            "patient_username": patient_username,
            "total_prescriptions": len(prescriptions),
            "ai_medication_alerts": ai_medication_alerts,
            "ai_diet_schedule": ai_diet_schedule,
            "spoken_summary": spoken_summary
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/ai/chat", methods=["POST"])
def ai_cardiology_chat():
    try:
        data = request.get_json(force=True) or {}
        msg = data.get("message", "").lower()
        uname = data.get("patient_username", "johndoe")

        prescriptions = get_patient_prescriptions(uname)

        if "doctor" in msg or "timing" in msg or "available" in msg:
            docs_summary = "Here are our clinic cardiologist timings: " + "; ".join([f"{d['name']} ({d['specialty']}) is available on {d['available_days']} from {d['timings']}" for d in DOCTORS_DATABASE])
            return jsonify({"reply": docs_summary})

        if "medicine" in msg or "pill" in msg or "tablet" in msg or "prescription" in msg or "remind" in msg:
            if not prescriptions:
                return jsonify({"reply": "You currently have no active prescriptions registered. Please check with your Cardiac Nurse."})
            m_list = [f"• {rx['medicine_name']} ({rx['dosage']}) - Scheduled: {'Morning ' if rx.get('timing_morning') else ''}{'Afternoon ' if rx.get('timing_afternoon') else ''}{'Night' if rx.get('timing_night') else ''}" for rx in prescriptions]
            return jsonify({"reply": f"Here are your active nurse-scheduled medications:\n" + "\n".join(m_list) + "\n\nRemember to take each dose with water as scheduled."})

        if "diet" in msg or "food" in msg or "eat" in msg or "meal" in msg:
            return jsonify({"reply": "AI Dietary Guidance: Follow a Mediterranean heart diet rich in extra virgin olive oil, wild salmon, walnuts, oatmeal, and dark leafy greens. Avoid ultra-processed foods, deep-fried items, and keep dietary sodium below 1,500 mg/day."})

        if "sleep" in msg:
            return jsonify({"reply": "Cardioprotective Sleep Recommendation: Aim for 7 to 9 hours of restorative sleep each night. Sleeping under 5 hours elevates morning blood pressure by +10 to 18 mmHg and increases coronary calcification risk."})

        return jsonify({"reply": "I am your CardioCare AI Cardiology Assistant. I can help you with your medication timings (morning, afternoon, night), dietary schedule, cardiologist availability, and sleep recommendations. How can I assist you today?"})
    except Exception as e:
        return jsonify({"reply": f"Sorry, I encountered an error: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting CardioCare AI Server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
