# rag_chatbot.py – Advanced Conversational ITSM RAG Engine
# Flow: Greet → Understand Issue → Deep Clarify (category-aware) → Retrieve → Solve → Confirm → Escalate
# Uses VectorStore for all retrieval. Stateless per call — full state in session dict.

import os
import numpy as np
from vector_store import VectorStore
from config import TOP_K

# ── Conversation stages ───────────────────────────────────────────────────────
STAGE_GREET    = "greet"
STAGE_CLARIFY  = "clarify"
STAGE_SOLVE    = "solve"
STAGE_CONFIRM  = "confirm"
STAGE_ESCALATE = "escalate"
STAGE_DONE     = "done"

# ── Category detection keywords ───────────────────────────────────────────────
CATEGORY_KEYWORDS = {
    "vpn":       ["vpn", "virtual private", "tunnel", "cisco", "pulse secure", "globalprotect", "anyconnect"],
    "network":   ["wifi", "wi-fi", "internet", "network", "connection", "ethernet", "lan", "dns", "ip address", "no connectivity", "can't connect", "ping"],
    "email":     ["email", "outlook", "mail", "inbox", "smtp", "calendar", "owa", "exchange", "mailbox", "not receiving", "not sending"],
    "hardware":  ["laptop", "computer", "monitor", "keyboard", "mouse", "screen", "battery", "heat", "fan", "overheat", "not booting", "black screen", "no display"],
    "password":  ["password", "reset password", "locked", "account locked", "login", "credentials", "mfa", "2fa", "authenticator", "forgot password"],
    "software":  ["install", "software", "application", "app", "crash", "update", "not opening", "not working", "license", "activation", "error code"],
    "printer":   ["printer", "print", "scanner", "paper jam", "ink", "toner", "printing", "cannot print"],
    "slow":      ["slow", "hang", "freeze", "performance", "lag", "stuck", "unresponsive", "takes long"],
    "teams":     ["teams", "microsoft teams", "video call", "meeting", "audio", "microphone", "camera", "screen share"],
    "sharepoint":["sharepoint", "shared drive", "onedrive", "one drive", "shared folder", "cannot access drive", "mapped drive"],
    "bsod":      ["blue screen", "bsod", "blue screen of death", "system crash", "restart automatically", "unexpected restart"],
    "security":  ["virus", "malware", "ransomware", "antivirus", "suspicious", "phishing", "hacked", "breach", "infected"],
}

# ── Deep follow-up question trees per category ────────────────────────────────
# Each category has tiered questions: ask 2-3 then solve
FOLLOWUP_QUESTIONS = {
    "vpn": [
        "What exact error message do you see when trying to connect to VPN? (e.g. 'Authentication failed', 'Connection timeout', 'No network detected')",
        "Are you working from home, a hotel/public WiFi, or a different office location?",
        "Did the VPN ever work on this device before, or is this the first time trying to connect?",
    ],
    "network": [
        "Are you connected via WiFi or a wired LAN cable right now?",
        "Is the issue affecting all websites/apps, or only specific ones (e.g. only internal company sites)?",
        "Did this start after a Windows update, a physical move, or did it happen suddenly without any changes?",
    ],
    "email": [
        "Are you using Outlook desktop app, Outlook Web (browser), or mobile app?",
        "Is the problem with sending emails, receiving emails, or both? Or is Outlook not opening at all?",
        "Are you getting any specific error message? If yes, what does it say exactly?",
    ],
    "hardware": [
        "Is this a laptop or a desktop computer?",
        "Did the issue start after a physical incident (drop/spill), after a Windows update, or did it appear randomly?",
        "Describe what happens exactly — does it not power on, show a black screen, make unusual sounds, or overheat?",
    ],
    "password": [
        "Is your account completely locked out (cannot login at all) or just prompting you to reset the password?",
        "Which system needs the password reset — Windows login, email/Outlook, VPN, or a specific application?",
        "Are you enrolled in MFA (multi-factor authentication) / have your authenticator app with you?",
    ],
    "software": [
        "What is the exact name and version of the software you're having trouble with?",
        "What error message or code appears? Please share the exact text if possible.",
        "Did this software work before on this machine, or is this a fresh installation attempt?",
    ],
    "printer": [
        "Is the printer connected via USB cable or over the network (WiFi/LAN)?",
        "What happens when you try to print — does nothing happen, does it show an error, or is it stuck in queue?",
        "Can any other user in your team print to the same printer, or is everyone affected?",
    ],
    "slow": [
        "Is the computer slow only at startup, or is it slow all the time during use?",
        "Did the slowness start after installing new software, a Windows update, or did it gradually get worse over time?",
        "How much free storage space do you have? (You can check in File Explorer — right-click C: drive → Properties)",
    ],
    "teams": [
        "Is the issue with audio (microphone/speakers), video (camera), or the app itself crashing/not opening?",
        "Does the issue happen in all meetings or only specific ones? Does it happen to just you or others in the call too?",
        "Have you tried closing and reopening Teams? Is your audio/video device working in other apps (e.g. does your mic work in Windows settings)?",
    ],
    "sharepoint": [
        "Are you trying to access SharePoint/OneDrive via browser, File Explorer (mapped drive), or the OneDrive sync app?",
        "What error do you see — 'Access Denied', 'Path not found', 'Network drive disconnected', or something else?",
        "Is this a drive you could access before, or is it a new share you're trying to connect to for the first time?",
    ],
    "bsod": [
        "What is the STOP error code shown on the blue screen? (e.g. IRQL_NOT_LESS_OR_EQUAL, MEMORY_MANAGEMENT, DRIVER_IRQL). If you didn't catch it, that's okay.",
        "How frequently does it crash — once, or does it keep repeating? Does it happen during a specific activity (e.g. watching video, opening a specific app)?",
        "Did you recently install new hardware (RAM, SSD, USB device) or update any drivers before this started?",
    ],
    "security": [
        "What exactly did you notice — an antivirus alert, suspicious pop-ups, files being encrypted, or unauthorized account activity?",
        "Did you click on any suspicious email link or download a file from an unknown source recently?",
        "Is this affecting only your machine, or have colleagues reported the same thing?",
    ],
    "default": [
        "Can you describe in detail exactly what happens when the issue occurs — what do you click, and what does the system do (or not do)?",
        "Are you seeing any specific error message or error code? Please share the exact wording if possible.",
        "When did this issue first start — today, a few days ago? Did anything change (update, new software, hardware) around that time?",
    ],
}

# ── Smart solution formatter ──────────────────────────────────────────────────

def _format_solution_rich(solution_text: str, issue_title: str = "") -> str:
    """
    Convert raw solution text into rich, readable markdown with numbered steps,
    code blocks for commands, and clear structure.
    """
    if not solution_text or solution_text == "N/A":
        return "_No solution text available._"

    # Detect command-like patterns
    import re

    # Split by period/semicolon into steps
    raw = solution_text.replace(";", ".").strip()
    # Split on ". " but not on abbreviations like "e.g."
    parts = re.split(r'(?<=[a-zA-Z0-9\)])\.\s+(?=[A-Z])', raw)
    if len(parts) <= 1:
        parts = [s.strip() for s in raw.split(".") if len(s.strip()) > 8]

    parts = [p.strip().rstrip(".") for p in parts if len(p.strip()) > 8][:7]

    if not parts:
        return solution_text.strip()

    lines = []
    for i, step in enumerate(parts, 1):
        # Detect commands (contains colons, slashes, starts with known cmd words)
        cmd_patterns = re.findall(r'`[^`]+`|(?:netsh|ipconfig|sfc|DISM|outlook\.exe|net use|reg |cmd|powershell)[^\.,]*', step, re.IGNORECASE)
        if cmd_patterns:
            # Wrap inline commands with backticks if not already
            for cmd in cmd_patterns:
                if not cmd.startswith("`"):
                    step = step.replace(cmd, f"`{cmd.strip()}`")
        lines.append(f"**{i}.** {step}.")

    return "\n\n".join(lines)


def _confidence_label(score: float) -> str:
    if score >= 85:
        return "🟢 High"
    elif score >= 65:
        return "🟡 Medium"
    else:
        return "🔴 Low"


def _detect_category(text: str) -> str:
    text_lower = text.lower()
    for cat, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return cat
    return "default"


def _is_positive(msg: str) -> bool:
    return any(w in msg.lower() for w in [
        "yes", "solved", "fixed", "works", "working", "great", "thanks",
        "thank you", "ok", "done", "resolved", "perfect", "awesome", "good"
    ])


def _is_negative(msg: str) -> bool:
    return any(w in msg.lower() for w in [
        "no", "not", "still", "same", "doesn't", "didn't", "nope",
        "issue", "problem", "not working", "not fixed", "not resolved",
        "didn't work", "does not", "failed", "again"
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Main Engine
# ─────────────────────────────────────────────────────────────────────────────

class ConversationalRAG:
    """
    Advanced multi-turn conversational ITSM assistant.
    - Category-aware deep clarification (2-3 targeted questions)
    - VectorStore-based semantic retrieval (no duplicate config)
    - Rich solution formatting with command highlighting
    - Persistent feedback via feedback.py
    - Ticket escalation via tickets.py
    - Full session state: stage, category, context, attempts, incidents
    """

    def __init__(self):
        self.vs = VectorStore()

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def respond(self, user_message: str, session: dict) -> dict:
        """
        Process one user turn. Returns:
          { reply, session, show_incidents, incidents?, resolved?, escalated?, ticket? }
        """
        stage = session.get("stage", STAGE_GREET)

        # If conversation is done, restart as new issue
        if stage == STAGE_DONE:
            # Check if new issue or just thanks
            if len(user_message.split()) < 4 and _is_positive(user_message):
                return {
                    "reply": "You're welcome! 😊 Feel free to describe any other IT issue you're facing.",
                    "session": session,
                    "show_incidents": False,
                }
            # Treat as new issue
            return self._handle_greet(user_message, _fresh_session())

        dispatch = {
            STAGE_GREET:    self._handle_greet,
            STAGE_CLARIFY:  self._handle_clarify,
            STAGE_SOLVE:    self._handle_solve,
            STAGE_CONFIRM:  self._handle_confirm,
            STAGE_ESCALATE: self._handle_escalate,
        }
        handler = dispatch.get(stage, self._handle_greet)
        return handler(user_message, session)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage: GREET — understand the issue, ask first clarifying Q
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_greet(self, msg: str, session: dict) -> dict:
        category = _detect_category(msg)
        session.update({
            "category":         category,
            "initial_issue":    msg,
            "clarify_answers":  [msg],
            "attempts":         0,
            "incidents":        [],
            "stage":            STAGE_CLARIFY,
        })

        questions = list(FOLLOWUP_QUESTIONS.get(category, FOLLOWUP_QUESTIONS["default"]))
        session["pending_questions"] = questions[1:]
        first_q = questions[0]

        category_display = category.upper() if category != "default" else "IT"

        reply = (
            f"I can see you're experiencing a **{category_display}** related issue. "
            f"I'll help you resolve this step by step. 🔍\n\n"
            f"To find the most accurate solution from our knowledge base, "
            f"I need a few quick details:\n\n"
            f"➡️ **{first_q}**"
        )
        return {"reply": reply, "session": session, "show_incidents": False}

    # ─────────────────────────────────────────────────────────────────────────
    # Stage: CLARIFY — collect answers, ask next Q, then solve
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_clarify(self, msg: str, session: dict) -> dict:
        session["clarify_answers"].append(msg)
        pending = session.get("pending_questions", [])

        if pending:
            next_q = pending.pop(0)
            session["pending_questions"] = pending

            # After 1st answer — show a brief acknowledgement before next Q
            ack = _make_ack(msg)
            reply = f"{ack}\n\nOne more thing to narrow this down:\n\n➡️ **{next_q}**"
            return {"reply": reply, "session": session, "show_incidents": False}
        else:
            return self._do_solve(session)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage: SOLVE — retrieve + format solution
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_solve(self, msg: str, session: dict) -> dict:
        session["clarify_answers"].append(msg)
        return self._do_solve(session)

    def _do_solve(self, session: dict) -> dict:
        full_context = " ".join(session.get("clarify_answers", []))
        incidents    = self.vs.search(full_context, top_k=TOP_K)

        # Filter out very low confidence results
        incidents = [i for i in incidents if i["confidence"] >= 40]
        session["incidents"] = incidents
        session["attempts"]  = session.get("attempts", 0) + 1
        session["stage"]     = STAGE_CONFIRM

        if not incidents:
            session["stage"] = STAGE_ESCALATE
            reply = (
                "I searched our entire knowledge base but couldn't find a matching solution "
                "for your specific issue. 😕\n\n"
                "This looks like it needs direct hands-on support from our IT team.\n\n"
                "🎫 **I'll escalate this for you right away.**\n\n"
                "Could you please share your **name** and **employee ID** so I can raise a ticket?"
            )
            return {"reply": reply, "session": session, "show_incidents": False}

        top = incidents[0]
        solution_steps = _format_solution_rich(top["solution"], top["issue"])
        conf_label     = _confidence_label(top["confidence"])

        # Build similar issues section if multiple good results
        similar_section = ""
        if len(incidents) > 1:
            similar_lines = []
            for inc in incidents[1:3]:
                similar_lines.append(f"• {inc['issue']} ({_confidence_label(inc['confidence'])})")
            similar_section = (
                "\n\n---\n\n"
                "**📂 Related issues I also found:**\n" + "\n".join(similar_lines) +
                "\n\n_If the solution below doesn't help, I can try these alternatives._"
            )

        reply = (
            f"✅ **Found a solution!** Confidence: {conf_label}\n\n"
            f"**Matched Issue:** _{top['issue']}_\n\n"
            f"---\n\n"
            f"### 🛠️ How to fix it:\n\n"
            f"{solution_steps}"
            f"{similar_section}\n\n"
            f"---\n\n"
            f"**Did these steps resolve your issue?**\n\n"
            f"👉 Reply **yes** if it's fixed &nbsp;|&nbsp; **no** if still having trouble &nbsp;|&nbsp; **alternative** for a different solution"
        )
        return {
            "reply":          reply,
            "session":        session,
            "show_incidents": True,
            "incidents":      incidents,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Stage: CONFIRM — yes/no/alternative after solution
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_confirm(self, msg: str, session: dict) -> dict:
        msg_lower = msg.lower()

        # User wants an alternative solution
        if any(w in msg_lower for w in ["alternative", "other", "different", "try another", "next"]):
            return self._try_alternative(session)

        if _is_positive(msg):
            session["stage"] = STAGE_DONE
            reply = (
                "🎉 **Excellent! Really glad to hear that!**\n\n"
                "The issue has been resolved. Your feedback helps us improve our support quality.\n\n"
                "📝 _This interaction has been logged for quality assurance._\n\n"
                "Is there anything else I can help you with today? Feel free to describe another issue."
            )
            return {"reply": reply, "session": session, "show_incidents": False, "resolved": True}

        if _is_negative(msg):
            attempts = session.get("attempts", 1)
            if attempts >= 2:
                return self._start_escalation(session)
            else:
                return self._try_alternative(session)

        # Ambiguous — ask to clarify
        reply = (
            "I want to make sure I help you completely. 🙏\n\n"
            "Please let me know:\n\n"
            "- Reply **yes** if the issue is now resolved ✅\n"
            "- Reply **no** if you're still experiencing the problem ❌\n"
            "- Reply **alternative** if you'd like me to try a different solution 🔄"
        )
        return {"reply": reply, "session": session, "show_incidents": False}

    def _try_alternative(self, session: dict) -> dict:
        incidents = session.get("incidents", [])
        current_attempt = session.get("attempts", 1)

        if current_attempt < len(incidents):
            alt = incidents[current_attempt]
            solution_steps = _format_solution_rich(alt["solution"], alt["issue"])
            conf_label     = _confidence_label(alt["confidence"])
            session["attempts"] = current_attempt + 1
            session["stage"]    = STAGE_CONFIRM

            reply = (
                f"🔄 **Let me try a different approach.** (Solution {current_attempt + 1} of {len(incidents)})\n\n"
                f"**Alternative Match:** _{alt['issue']}_ — Confidence: {conf_label}\n\n"
                f"---\n\n"
                f"### 🛠️ Alternative Fix:\n\n"
                f"{solution_steps}\n\n"
                f"---\n\n"
                f"Did this help? Reply **yes**, **no**, or **alternative** for another solution."
            )
            return {"reply": reply, "session": session, "show_incidents": False}
        else:
            return self._start_escalation(session)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage: ESCALATE
    # ─────────────────────────────────────────────────────────────────────────

    def _start_escalation(self, session: dict) -> dict:
        session["stage"] = STAGE_ESCALATE
        reply = (
            "I'm sorry none of the automated solutions resolved your issue. 😔\n\n"
            "**I'll escalate this to our Level 2 IT Support team** who will contact you directly.\n\n"
            "To raise your support ticket, please provide:\n\n"
            "1. **Your full name**\n"
            "2. **Your employee ID or email**\n\n"
            "_(You can type them in one message, e.g. 'John Doe, EMP-1234')_"
        )
        return {"reply": reply, "session": session, "show_incidents": False}

    def _handle_escalate(self, msg: str, session: dict) -> dict:
        """Collect user details, raise real ticket, return ticket info."""
        from tickets import raise_ticket

        # Parse name/ID from message
        user_name = msg.strip()
        category  = session.get("category", "General").capitalize()
        issue     = session.get("initial_issue", "IT Issue")

        # Build rich context from all clarify answers
        clarify_context = "\n".join([
            f"Q{i+1}: {a}" for i, a in enumerate(session.get("clarify_answers", []))
        ])

        top_confidence = 0.0
        if session.get("incidents"):
            top_confidence = session["incidents"][0].get("confidence", 0.0)

        ticket = raise_ticket(
            user_name        = user_name,
            issue            = issue,
            category         = category,
            clarify_context  = clarify_context,
            confidence_score = top_confidence,
        )

        session["stage"]  = STAGE_DONE
        session["ticket"] = ticket

        reply = (
            f"✅ **Support ticket raised successfully!**\n\n"
            f"---\n\n"
            f"🎫 **Ticket ID:** `{ticket['ticket_id']}`\n"
            f"👤 **Name:** {ticket['user_name']}\n"
            f"📂 **Category:** {ticket['category']}\n"
            f"🚦 **Priority:** {ticket['priority']}\n"
            f"📅 **Created:** {ticket['created_at']}\n"
            f"🔁 **Status:** Open\n\n"
            f"---\n\n"
            f"Our **IT Support team** will contact you within:\n"
            f"- 🔴 Critical: **30 minutes**\n"
            f"- 🟠 High: **2 hours**\n"
            f"- 🟡 Medium: **4 hours**\n"
            f"- 🟢 Low: **Next business day**\n\n"
            f"Please **save your Ticket ID** for reference. "
            f"Is there anything else I can help you with?"
        )
        return {
            "reply":          reply,
            "session":        session,
            "show_incidents": False,
            "escalated":      True,
            "ticket":         ticket,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fresh_session() -> dict:
    return {
        "stage":            STAGE_GREET,
        "category":         None,
        "initial_issue":    "",
        "clarify_answers":  [],
        "pending_questions":[],
        "attempts":         0,
        "incidents":        [],
    }


def _make_ack(answer: str) -> str:
    """Generate a brief, natural acknowledgement for the user's clarifying answer."""
    ans = answer.lower()
    if any(w in ans for w in ["wifi", "wi-fi", "wireless"]):
        return "Got it — you're on WiFi."
    if any(w in ans for w in ["wired", "lan", "ethernet", "cable"]):
        return "Understood — you're on a wired connection."
    if any(w in ans for w in ["home", "remote", "wfh"]):
        return "Noted — you're working remotely."
    if any(w in ans for w in ["office", "on-site", "onsite"]):
        return "Noted — you're at the office."
    if any(w in ans for w in ["yes", "worked before", "used to work"]):
        return "Good to know — it was working before."
    if any(w in ans for w in ["no", "never", "first time", "new"]):
        return "Understood — this is a first-time setup."
    if any(w in ans for w in ["update", "after update", "windows update"]):
        return "Noted — this started after an update."
    return "Got it, thanks for the detail."
