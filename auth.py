# auth.py – Staff authentication for ITSM portal

import hashlib

# ── Staff credentials (SHA-256 hashed passwords) ──────────────────────────────
# In production: store in DB or environment variables, NEVER hardcode plain text
# To generate a hash: hashlib.sha256("yourpassword".encode()).hexdigest()

STAFF_CREDENTIALS = {
    "admin":    hashlib.sha256("admin123".encode()).hexdigest(),
    "staff01":  hashlib.sha256("staff456".encode()).hexdigest(),
    "staff02":  hashlib.sha256("staff789".encode()).hexdigest(),
    "manager":  hashlib.sha256("manager999".encode()).hexdigest(),
}

STAFF_ROLES = {
    "admin":   "Admin",
    "staff01": "L1 Support",
    "staff02": "L1 Support",
    "manager": "IT Manager",
}

STAFF_DISPLAY_NAMES = {
    "admin":   "System Admin",
    "staff01": "Ravi Kumar",
    "staff02": "Priya Sharma",
    "manager": "IT Manager",
}


def authenticate(username: str, password: str) -> dict | None:
    """
    Authenticate staff member. Returns user dict on success, None on failure.
    """
    hashed = hashlib.sha256(password.encode()).hexdigest()
    if STAFF_CREDENTIALS.get(username) == hashed:
        return {
            "username":     username,
            "role":         STAFF_ROLES.get(username, "Staff"),
            "display_name": STAFF_DISPLAY_NAMES.get(username, username),
        }
    return None


def get_all_staff_names() -> list:
    return [STAFF_DISPLAY_NAMES[u] for u in STAFF_DISPLAY_NAMES]
