"""
Role-Based Authentication & User Security System.
Roles: ADMIN, NURSE, PATIENT.
Credentials hashed via SHA-256.
Patients are created and managed exclusively by Clinic Administration.
Admin has complete authority to deactivate patient accounts upon treatment completion.
"""

from datetime import datetime
import hashlib
from typing import Any, Dict, List, Optional

# Initial system users: Only authorized medical staff (Admin & Nurse)
USERS_DATABASE: Dict[str, Dict[str, Any]] = {
    "admin": {
        "username": "admin",
        "password_hash": hashlib.sha256("admin123".encode()).hexdigest(),
        "role": "ADMIN",
        "full_name": "Dr. Alexander Wright, Chief Medical Officer",
        "email": "admin@cardiocare.com",
        "created_at": "2026-08-01 08:00",
        "active": True
    },
    "nurse": {
        "username": "nurse",
        "password_hash": hashlib.sha256("nurse123".encode()).hexdigest(),
        "role": "NURSE",
        "full_name": "Nurse Clara Vance, RN, BSN",
        "email": "clara.vance@cardiocare.com",
        "department": "Inpatient Cardiac Care Unit",
        "created_at": "2026-08-01 08:30",
        "active": True
    }
}


def authenticate_user(username: str, password: str) -> Dict[str, Any]:
    """Authenticates credentials against stored SHA-256 hash."""
    uname = username.strip().lower()
    user = USERS_DATABASE.get(uname)
    if not user:
        return {"authenticated": False, "error": "Invalid username or password."}

    pwd_hash = hashlib.sha256(password.strip().encode()).hexdigest()
    if user["password_hash"] != pwd_hash:
        return {"authenticated": False, "error": "Invalid username or password."}

    # Check if account is deactivated (e.g. treatment completed)
    if not user.get("active", True):
        return {
            "authenticated": False,
            "is_deactivated": True,
            "error": "Account Deactivated: This patient account has been deactivated as your cardiovascular treatment is complete. Please contact clinic administration."
        }

    return {
        "authenticated": True,
        "user": {
            "username": user["username"],
            "role": user["role"],
            "full_name": user["full_name"],
            "email": user.get("email", ""),
            "phone": user.get("phone", ""),
            "age": user.get("age", None),
            "assigned_doctor": user.get("assigned_doctor", None),
            "active": user.get("active", True),
            "token": f"TOKEN-{uname}-{int(datetime.now().timestamp())}"
        }
    }


def create_patient_user(
    admin_username: str,
    new_username: str,
    new_password: str,
    full_name: str,
    email: str = "",
    phone: str = "",
    age: Optional[int] = None,
    assigned_doctor: str = "Dr. Sarah Jenkins, MD, FACC"
) -> Dict[str, Any]:
    """Admin-only function to provision new patient user credentials."""
    admin = USERS_DATABASE.get(admin_username.strip().lower())
    if not admin or admin.get("role") != "ADMIN":
        return {"success": False, "error": "Unauthorized: Only Admin can create new patient accounts."}

    uname = new_username.strip().lower()
    if not uname or not new_password:
        return {"success": False, "error": "Username and password are required."}

    if uname in USERS_DATABASE:
        return {"success": False, "error": f"Username '{uname}' already exists. Please choose a different username."}

    USERS_DATABASE[uname] = {
        "username": uname,
        "password_hash": hashlib.sha256(new_password.strip().encode()).hexdigest(),
        "role": "PATIENT",
        "full_name": full_name or uname.title(),
        "email": email or f"{uname}@cardiocare.patient",
        "phone": phone or "N/A",
        "age": age or 50,
        "assigned_doctor": assigned_doctor,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "active": True
    }

    return {
        "success": True,
        "message": f"Patient account for '{full_name}' ({uname}) created successfully! Credentials issued for patient sign-in.",
        "user": {
            "username": uname,
            "full_name": full_name,
            "role": "PATIENT",
            "email": email,
            "phone": phone,
            "age": age,
            "assigned_doctor": assigned_doctor,
            "active": True,
            "initial_password": new_password
        }
    }


def toggle_patient_status(admin_username: str, target_username: str, active: bool) -> Dict[str, Any]:
    """Admin function to deactivate (discharge/treatment complete) or reactivate a patient account."""
    admin = USERS_DATABASE.get(admin_username.strip().lower())
    if not admin or admin.get("role") != "ADMIN":
        return {"success": False, "error": "Unauthorized: Only Admin can change patient account status."}

    target = USERS_DATABASE.get(target_username.strip().lower())
    if not target or target.get("role") != "PATIENT":
        return {"success": False, "error": f"Patient account '{target_username}' not found."}

    target["active"] = bool(active)
    status_label = "Active" if target["active"] else "Deactivated (Treatment Completed)"
    return {
        "success": True,
        "message": f"Patient account '{target['full_name']}' ({target['username']}) status updated to: {status_label}.",
        "active": target["active"]
    }


def delete_patient_user(admin_username: str, target_username: str) -> Dict[str, Any]:
    """Admin function to permanently remove a patient record."""
    admin = USERS_DATABASE.get(admin_username.strip().lower())
    if not admin or admin.get("role") != "ADMIN":
        return {"success": False, "error": "Unauthorized: Only Admin can remove patients."}

    uname = target_username.strip().lower()
    if uname not in USERS_DATABASE or USERS_DATABASE[uname].get("role") != "PATIENT":
        return {"success": False, "error": f"Patient '{target_username}' not found."}

    del USERS_DATABASE[uname]
    return {"success": True, "message": f"Patient record '{uname}' successfully removed from system."}


def change_user_password(username: str, old_password: str, new_password: str) -> Dict[str, Any]:
    """Allows any logged-in user to change their password securely."""
    uname = username.strip().lower()
    user = USERS_DATABASE.get(uname)
    if not user:
        return {"success": False, "error": "User account not found."}

    old_hash = hashlib.sha256(old_password.strip().encode()).hexdigest()
    if user["password_hash"] != old_hash:
        return {"success": False, "error": "Incorrect current password. Verification failed."}

    if len(new_password.strip()) < 6:
        return {"success": False, "error": "New password must be at least 6 characters long."}

    user["password_hash"] = hashlib.sha256(new_password.strip().encode()).hexdigest()
    return {
        "success": True,
        "message": f"Password for '{user['full_name']}' ({uname}) updated successfully!"
    }


def admin_reset_password(admin_username: str, target_username: str, new_password: str) -> Dict[str, Any]:
    """Admin function to override/reset forgotten patient password."""
    admin = USERS_DATABASE.get(admin_username.strip().lower())
    if not admin or admin.get("role") != "ADMIN":
        return {"success": False, "error": "Unauthorized: Only Admin can reset patient passwords."}

    target = USERS_DATABASE.get(target_username.strip().lower())
    if not target:
        return {"success": False, "error": f"Target user '{target_username}' not found."}

    target["password_hash"] = hashlib.sha256(new_password.strip().encode()).hexdigest()
    return {
        "success": True,
        "message": f"Password for user '{target['full_name']}' ({target['username']}) has been reset by Admin."
    }


def list_all_users(admin_username: str) -> Dict[str, Any]:
    """Admin function to list all registered system users."""
    admin = USERS_DATABASE.get(admin_username.strip().lower())
    if not admin or admin.get("role") != "ADMIN":
        return {"success": False, "error": "Unauthorized"}

    users_list = []
    for uname, u in USERS_DATABASE.items():
        users_list.append({
            "username": u["username"],
            "role": u["role"],
            "full_name": u["full_name"],
            "email": u.get("email", ""),
            "phone": u.get("phone", ""),
            "age": u.get("age", None),
            "assigned_doctor": u.get("assigned_doctor", None),
            "active": u.get("active", True),
            "created_at": u.get("created_at", "")
        })

    return {"success": True, "users": users_list}
