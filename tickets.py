# tickets.py – Ticket storage, retrieval & management

import csv
import os
import uuid
import pandas as pd
from datetime import datetime
from config import TICKETS_FILE, DATA_DIR

TICKET_FIELDS = [
    "ticket_id", "created_at", "updated_at", "user_name", "user_email",
    "issue", "category", "status", "priority", "assigned_to",
    "resolution_notes", "clarify_context", "confidence_score"
]

STATUS_OPTIONS   = ["Open", "In Progress", "On Hold", "Resolved", "Closed"]
PRIORITY_OPTIONS = ["Critical", "High", "Medium", "Low"]


def raise_ticket(
    user_name:        str,
    issue:            str,
    category:         str  = "General",
    user_email:       str  = "",
    clarify_context:  str  = "",
    confidence_score: float = 0.0,
) -> dict:
    """
    Create and persist a new support ticket. Returns the ticket dict.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Auto-assign priority based on category keywords
    priority = _auto_priority(issue, category)

    ticket = {
        "ticket_id":        "TKT-" + str(uuid.uuid4())[:8].upper(),
        "created_at":       datetime.now().isoformat(timespec="seconds"),
        "updated_at":       datetime.now().isoformat(timespec="seconds"),
        "user_name":        user_name,
        "user_email":       user_email,
        "issue":            issue,
        "category":         category,
        "status":           "Open",
        "priority":         priority,
        "assigned_to":      "Unassigned",
        "resolution_notes": "",
        "clarify_context":  clarify_context,
        "confidence_score": round(confidence_score, 2),
    }

    file_exists = os.path.exists(TICKETS_FILE)
    with open(TICKETS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TICKET_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(ticket)

    return ticket


def load_tickets(status_filter: str = None, category_filter: str = None) -> list:
    """Load all tickets, optionally filtered."""
    if not os.path.exists(TICKETS_FILE):
        return []
    df = pd.read_csv(TICKETS_FILE)
    if status_filter and status_filter != "All":
        df = df[df["status"] == status_filter]
    if category_filter and category_filter != "All":
        df = df[df["category"] == category_filter]
    # Sort: newest first
    df = df.sort_values("created_at", ascending=False)
    return df.fillna("").to_dict("records")


def get_ticket_by_id(ticket_id: str) -> dict | None:
    """Fetch a single ticket by ID."""
    if not os.path.exists(TICKETS_FILE):
        return None
    df = pd.read_csv(TICKETS_FILE)
    row = df[df["ticket_id"] == ticket_id]
    if row.empty:
        return None
    return row.fillna("").to_dict("records")[0]


def update_ticket(
    ticket_id:   str,
    status:      str  = None,
    assigned_to: str  = None,
    notes:       str  = None,
    priority:    str  = None,
) -> bool:
    """Update one or more fields of a ticket. Returns True on success."""
    if not os.path.exists(TICKETS_FILE):
        return False
    df = pd.read_csv(TICKETS_FILE)
    mask = df["ticket_id"] == ticket_id
    if not mask.any():
        return False
    if status:      df.loc[mask, "status"]      = status
    if assigned_to: df.loc[mask, "assigned_to"] = assigned_to
    if notes:       df.loc[mask, "resolution_notes"] = notes
    if priority:    df.loc[mask, "priority"]    = priority
    df.loc[mask, "updated_at"] = datetime.now().isoformat(timespec="seconds")
    df.to_csv(TICKETS_FILE, index=False)
    return True


def get_ticket_stats() -> dict:
    """Return dashboard statistics."""
    if not os.path.exists(TICKETS_FILE):
        return {s: 0 for s in STATUS_OPTIONS} | {"total": 0, "critical": 0}
    df = pd.read_csv(TICKETS_FILE)
    stats = {"total": len(df), "critical": int((df["priority"] == "Critical").sum())}
    for s in STATUS_OPTIONS:
        stats[s] = int((df["status"] == s).sum())
    return stats


def get_tickets_by_user(user_name: str) -> list:
    """Return tickets raised by a specific user."""
    if not os.path.exists(TICKETS_FILE):
        return []
    df = pd.read_csv(TICKETS_FILE)
    df = df[df["user_name"].str.lower() == user_name.lower()]
    return df.fillna("").sort_values("created_at", ascending=False).to_dict("records")


# ── Internal helpers ──────────────────────────────────────────────────────────

def _auto_priority(issue: str, category: str) -> str:
    text = (issue + " " + category).lower()
    if any(k in text for k in ["server down", "network down", "critical", "ransomware", "breach", "bsod", "not booting"]):
        return "Critical"
    if any(k in text for k in ["email", "vpn", "cannot login", "locked", "access denied", "database"]):
        return "High"
    if any(k in text for k in ["slow", "printer", "software", "outlook", "teams"]):
        return "Medium"
    return "Low"
