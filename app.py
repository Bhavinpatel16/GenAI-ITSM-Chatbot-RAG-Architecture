# app.py – ITSM AI Assistant + IT Staff Portal (merged, single file)
# Run: streamlit run app.py

import streamlit as st
import time
import os
import html as html_lib
import pandas as pd
from datetime import datetime

# ── Page config (must be first) ───────────────────────────────────────────────
st.set_page_config(
    page_title  = "ITSM AI Assistant",
    page_icon   = "🛡️",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Startup guard ─────────────────────────────────────────────────────────────
from config import FAISS_INDEX, PICKLE_PATH

if not os.path.exists(FAISS_INDEX) or not os.path.exists(PICKLE_PATH):
    st.error(
        "⚠️ **Vector index not found.**\n\n"
        "Please run the setup steps first:\n\n"
        "```\npython generate_sample_data.py\npython embeddings.py\n```"
    )
    st.stop()

# ── Imports ───────────────────────────────────────────────────────────────────
from rag_chatbot import ConversationalRAG, _fresh_session
from feedback   import save_feedback
from tickets    import (
    get_tickets_by_user, get_ticket_by_id, load_tickets,
    update_ticket, get_ticket_stats,
    STATUS_OPTIONS, PRIORITY_OPTIONS
)
from auth import authenticate, get_all_staff_names

# ─────────────────────────────────────────────────────────────────────────────
# MODE SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "app_mode" not in st.session_state:
    st.session_state.app_mode = "user"   # "user" or "staff"
if "staff_user" not in st.session_state:
    st.session_state.staff_user = None

# ─────────────────────────────────────────────────────────────────────────────
# SHARED CSS  (combines both themes)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&family=Sora:wght@400;600;700&display=swap');

:root {
    --bg-primary:    #0d0f14;
    --bg-secondary:  #13161e;
    --bg-card:       #1a1d27;
    --bg-hover:      #1f2330;
    --border:        #2a2d3e;
    --border-light:  #353848;
    --accent:        #4f8ef7;
    --accent-glow:   rgba(79,142,247,0.15);
    --accent-green:  #22c55e;
    --accent-yellow: #f59e0b;
    --accent-red:    #ef4444;
    --accent-orange: #f97316;
    --accent-staff:  #6366f1;
    --text-primary:  #e8eaf0;
    --text-secondary:#8b90a7;
    --text-muted:    #555870;
    --radius:        12px;
    --radius-sm:     8px;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    color: var(--text-primary) !important;
    background-color: var(--bg-primary) !important;
}
.stApp { background: var(--bg-primary) !important; }

section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
    width: 300px !important;
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

.block-container {
    max-width: 1100px !important;
    padding: 0 24px 140px 24px !important;
    margin: 0 auto !important;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border-light); border-radius: 3px; }

/* ── Mode toggle ── */
.mode-toggle-wrap {
    display: flex;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 4px;
    margin-bottom: 20px;
    gap: 4px;
}
.mode-btn {
    flex: 1;
    text-align: center;
    padding: 8px 12px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
    color: var(--text-secondary) !important;
}
.mode-btn.active-user {
    background: var(--accent) !important;
    color: white !important;
}
.mode-btn.active-staff {
    background: var(--accent-staff) !important;
    color: white !important;
}

/* ── Chat input fixed bottom ── */
[data-testid="stChatInput"] {
    position: fixed !important;
    bottom: 0 !important;
    left: 300px !important;
    right: 0 !important;
    background: var(--bg-primary) !important;
    border-top: 1px solid var(--border) !important;
    padding: 16px 32px !important;
    z-index: 999 !important;
}
[data-testid="stChatInput"] textarea {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 17px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 14px 18px !important;
    margin-bottom: 10px !important;
}
[data-testid="stChatMessage"] p      { color: var(--text-primary) !important; font-size: 17px !important; line-height: 1.8 !important; margin-bottom: 8px !important; }
[data-testid="stChatMessage"] li     { color: var(--text-primary) !important; font-size: 17px !important; line-height: 1.8 !important; }
[data-testid="stChatMessage"] strong { color: var(--text-primary) !important; font-weight: 600 !important; font-size: 17px !important; }
[data-testid="stChatMessage"] h3     { color: var(--text-primary) !important; font-family: 'Sora', sans-serif !important; font-size: 17px !important; margin: 12px 0 8px 0 !important; }
[data-testid="stChatMessage"] hr     { border-color: var(--border) !important; margin: 10px 0 !important; }
[data-testid="stChatMessage"] code   { background: rgba(79,142,247,0.12) !important; color: #93c5fd !important; padding: 2px 7px !important; border-radius: 4px !important; font-family: 'JetBrains Mono', monospace !important; font-size: 15px !important; }
[data-testid="stChatMessage"] pre    { background: rgba(79,142,247,0.08) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; padding: 12px !important; font-size: 15px !important; }
[data-testid="stChatMessage"] span   { font-size: 17px !important; }

/* ── Confidence badge ── */
.conf-badge { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 12px; font-weight: 500; margin-bottom: 8px; }
.conf-high   { background: rgba(34,197,94,0.15);  color: #22c55e !important; border: 1px solid rgba(34,197,94,0.3);  }
.conf-medium { background: rgba(245,158,11,0.15); color: #f59e0b !important; border: 1px solid rgba(245,158,11,0.3); }
.conf-low    { background: rgba(239,68,68,0.15);  color: #ef4444 !important; border: 1px solid rgba(239,68,68,0.3);  }

/* ── Ticket live cards (user sidebar) ── */
.ticket-live-card { border-radius: var(--radius-sm); padding: 10px 14px; margin: 6px 0; border: 1px solid var(--border); background: var(--bg-card); transition: all 0.3s; }
.ticket-live-card.resolved  { border-left: 4px solid #22c55e !important; background: rgba(34,197,94,0.05) !important; }
.ticket-live-card.inprogress{ border-left: 4px solid #f59e0b !important; background: rgba(245,158,11,0.05) !important; }
.ticket-live-card.open      { border-left: 4px solid #4f8ef7 !important; }
.ticket-live-card.closed    { border-left: 4px solid #555870 !important; opacity: 0.7; }
.ticket-live-card.onhold    { border-left: 4px solid #a855f7 !important; background: rgba(168,85,247,0.05) !important; }

.ticket-status-pill { display: inline-block; padding: 2px 8px; border-radius: 20px; font-size: 11px; font-weight: 600; }
.pill-open       { background: rgba(79,142,247,0.15); color: #4f8ef7 !important; }
.pill-inprogress { background: rgba(245,158,11,0.15); color: #f59e0b !important; }
.pill-resolved   { background: rgba(34,197,94,0.15);  color: #22c55e !important; }
.pill-closed     { background: rgba(85,88,112,0.2);   color: #8b90a7 !important; }
.pill-onhold     { background: rgba(168,85,247,0.15); color: #a855f7 !important; }

/* ── Welcome / name screen ── */
.welcome-container {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 65vh; text-align: center; padding: 40px; animation: fadeInUp 0.6s ease;
}
.welcome-logo  { font-size: 72px; margin-bottom: 24px; filter: drop-shadow(0 0 24px rgba(79,142,247,0.5)); }
.welcome-title { font-family: 'Sora', sans-serif !important; font-size: 42px !important; font-weight: 700 !important; color: var(--text-primary) !important; margin-bottom: 16px !important; }
.welcome-sub   { font-size: 20px !important; color: var(--text-secondary) !important; margin-bottom: 40px !important; max-width: 560px; line-height: 1.7; }
.quick-chips   { display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; margin-top: 8px; }
.chip {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 20px;
    padding: 10px 20px; font-size: 16px; color: var(--text-secondary) !important; cursor: pointer; transition: all 0.2s;
}
.chip:hover { border-color: var(--accent); color: var(--accent) !important; background: var(--accent-glow); }

/* ── Sidebar stat cards ── */
.stat-card  { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 12px 16px; margin: 6px 0; }
.stat-label { font-size: 12px; color: var(--text-muted) !important; text-transform: uppercase; letter-spacing: 0.5px; }
.stat-value { font-size: 22px; font-weight: 600; color: var(--text-primary) !important; font-family: 'Sora', sans-serif; }
.ticket-id  { font-family: 'JetBrains Mono', monospace !important; font-size: 12px; color: var(--accent) !important; font-weight: 500; }
.history-item { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 8px 12px; margin: 4px 0; font-size: 13px; color: var(--text-secondary) !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ── Typing animation ── */
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
.typing-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--accent); margin: 0 3px; animation: pulse 1.2s infinite; }
.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }

@keyframes fadeInUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeIn   { from { opacity: 0; } to { opacity: 1; } }
.fade-in { animation: fadeIn 0.4s ease; }

/* ── Staff portal metric cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: all 0.2s;
}
.metric-card:hover { border-color: var(--border-light); transform: translateY(-2px); }
.metric-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; }
.metric-card.blue::before   { background: var(--accent-staff); }
.metric-card.green::before  { background: var(--accent-green); }
.metric-card.yellow::before { background: var(--accent-yellow); }
.metric-card.red::before    { background: var(--accent-red); }
.metric-card.orange::before { background: var(--accent-orange); }
.metric-icon  { font-size: 28px; margin-bottom: 8px; }
.metric-label { font-size: 11px; color: var(--text-muted) !important; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-family: 'Sora', sans-serif; font-size: 36px; font-weight: 700; color: var(--text-primary) !important; line-height: 1.1; }
.metric-delta { font-size: 12px; color: var(--text-secondary) !important; margin-top: 4px; }

/* ── Staff ticket table ── */
.ticket-id-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    background: rgba(99,102,241,0.15);
    color: #818cf8 !important;
    padding: 3px 10px;
    border-radius: 6px;
    border: 1px solid rgba(99,102,241,0.3);
    display: inline-block;
}
.status-badge { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 500; }
.status-open        { background: rgba(239,68,68,0.15);  color: #f87171 !important; border: 1px solid rgba(239,68,68,0.3); }
.status-inprogress  { background: rgba(245,158,11,0.15); color: #fbbf24 !important; border: 1px solid rgba(245,158,11,0.3); }
.status-onhold      { background: rgba(99,102,241,0.15); color: #a5b4fc !important; border: 1px solid rgba(99,102,241,0.3); }
.status-resolved    { background: rgba(16,185,129,0.15); color: #34d399 !important; border: 1px solid rgba(16,185,129,0.3); }
.status-closed      { background: rgba(75,85,99,0.15);   color: #9ca3af !important; border: 1px solid rgba(75,85,99,0.3); }
.priority-badge { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }
.priority-critical { background: rgba(239,68,68,0.2); color: #f87171 !important; }
.priority-high     { background: rgba(249,115,22,0.2); color: #fb923c !important; }
.priority-medium   { background: rgba(245,158,11,0.2); color: #fbbf24 !important; }
.priority-low      { background: rgba(16,185,129,0.2); color: #34d399 !important; }

/* ── Staff login card ── */
.login-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 40px 48px;
    max-width: 400px;
    margin: 0 auto;
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
}

/* ── Staff section header ── */
.section-header {
    font-family: 'Sora', sans-serif;
    font-size: 18px;
    font-weight: 600;
    color: var(--text-primary) !important;
    margin: 24px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}
.context-box {
    background: var(--bg-primary);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 13px;
    color: var(--text-secondary) !important;
    white-space: pre-wrap;
    line-height: 1.6;
}

.stTextInput input { background: var(--bg-card) !important; border: 1px solid var(--border-light) !important; border-radius: var(--radius-sm) !important; color: var(--text-primary) !important; font-size: 17px !important; padding: 12px 14px !important; }
.stTextArea textarea { background: var(--bg-card) !important; border: 1px solid var(--border-light) !important; border-radius: 8px !important; color: var(--text-primary) !important; font-size: 17px !important; }
.stButton button { background: var(--accent) !important; color: white !important; border: none !important; border-radius: var(--radius-sm) !important; font-family: 'DM Sans', sans-serif !important; font-weight: 500 !important; font-size: 17px !important; padding: 12px 20px !important; transition: all 0.2s !important; }
.stButton button:hover { opacity: 0.85 !important; transform: translateY(-1px) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _status_css(status: str) -> str:
    return {"Open": "open", "In Progress": "inprogress", "On Hold": "onhold",
            "Resolved": "resolved", "Closed": "closed"}.get(status, "open")

def _status_pill(status: str) -> str:
    css  = {"Open": "pill-open", "In Progress": "pill-inprogress", "On Hold": "pill-onhold",
            "Resolved": "pill-resolved", "Closed": "pill-closed"}.get(status, "pill-open")
    icon = {"Open": "🔵", "In Progress": "🟡", "On Hold": "🟣",
            "Resolved": "🟢", "Closed": "⚫"}.get(status, "🔵")
    return f'<span class="ticket-status-pill {css}">{icon} {status}</span>'

def _priority_color(priority: str) -> str:
    return {"Critical": "#ef4444", "High": "#f97316", "Medium": "#f59e0b",
            "Low": "#22c55e"}.get(priority, "#8b90a7")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR  — Mode toggle always at the top
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    # ── Brand header ──────────────────────────────────────────────────────────
    st.markdown("""
    <div style="padding:20px 0 16px 0; border-bottom:1px solid var(--border); margin-bottom:16px;">
        <div style="font-family:'Sora',sans-serif; font-size:18px; font-weight:700; color:var(--text-primary);">
            🛡️ ITSM Platform
        </div>
        <div style="font-size:12px; color:var(--text-muted); margin-top:4px;">AI Support · Staff Portal</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Mode toggle ───────────────────────────────────────────────────────────
    col_u, col_s = st.columns(2)
    with col_u:
        if st.button("👤 User Chat", use_container_width=True,
                     type="primary" if st.session_state.app_mode == "user" else "secondary"):
            st.session_state.app_mode = "user"
            st.rerun()
    with col_s:
        if st.button("🔧 Staff Portal", use_container_width=True,
                     type="primary" if st.session_state.app_mode == "staff" else "secondary"):
            st.session_state.app_mode = "staff"
            st.rerun()

    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # ── Mode-specific sidebar content ─────────────────────────────────────────
    if st.session_state.app_mode == "user":
        # ── User sidebar ──────────────────────────────────────────────────────
        if st.button("＋  New Conversation", use_container_width=True):
            from rag_chatbot import _fresh_session
            st.session_state.messages      = []
            st.session_state.rag_session   = _fresh_session()
            st.session_state.last_query    = ""
            st.session_state.last_response = ""
            st.rerun()

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:11px; color:var(--text-muted); text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>SESSION STATS</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            total_q = st.session_state.get("total_queries", 0)
            st.markdown(f'<div class="stat-card"><div class="stat-label">Queries</div><div class="stat-value">{total_q}</div></div>', unsafe_allow_html=True)
        with c2:
            total_r = st.session_state.get("total_resolved", 0)
            st.markdown(f'<div class="stat-card"><div class="stat-label">Resolved</div><div class="stat-value" style="color:var(--accent-green) !important">{total_r}</div></div>', unsafe_allow_html=True)

        # Live ticket panel
        raised = st.session_state.get("raised_tickets", [])
        if raised:
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:11px; color:var(--text-muted); text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;">
                MY TICKETS <span style="color:var(--accent); font-size:10px; text-transform:none; margin-left:4px;">● live</span>
            </div>
            """, unsafe_allow_html=True)
            for t in raised[-5:]:
                status      = t.get("status", "Open")
                priority    = t.get("priority", "Medium")
                tid         = t.get("ticket_id", "")
                issue_short = html_lib.escape(t.get("issue", "")[:32])
                notes       = t.get("resolution_notes", "").strip()
                assigned    = t.get("assigned_to", "Unassigned")
                updated_at  = t.get("updated_at", "")[:10]
                css_card    = _status_css(status)
                pill_html   = _status_pill(status)
                p_color     = _priority_color(priority)
                notes_html  = ""
                if notes and status in ("Resolved", "Closed"):
                    short_note = html_lib.escape(notes[:60])
                    notes_html = f'<div style="font-size:11px; color:var(--text-secondary); margin-top:4px; font-style:italic;">📝 {short_note}{"..." if len(notes)>60 else ""}</div>'
                assigned_html = ""
                if assigned and assigned != "Unassigned":
                    assigned_html = f'<div style="font-size:11px; color:var(--text-secondary); margin-top:2px;">👤 {html_lib.escape(assigned)}</div>'
                st.markdown(f"""
                <div class="ticket-live-card {css_card}">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div class="ticket-id">{tid}</div>
                        {pill_html}
                    </div>
                    <div style="font-size:12px; color:var(--text-primary); margin-top:4px;">{issue_short}...</div>
                    <div style="display:flex; justify-content:space-between; margin-top:4px; align-items:center;">
                        <div style="font-size:11px; color:{p_color};">⚡ {priority}</div>
                        <div style="font-size:10px; color:var(--text-muted);">{updated_at}</div>
                    </div>
                    {assigned_html}
                    {notes_html}
                </div>
                """, unsafe_allow_html=True)
            if st.button("🔄 Refresh ticket status", use_container_width=True):
                st.rerun()

        # Chat history
        chat_history = st.session_state.get("chat_history", [])
        if chat_history:
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:11px; color:var(--text-muted); text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>RECENT QUERIES</div>", unsafe_allow_html=True)
            for item in chat_history[-8:][::-1]:
                st.markdown(f'<div class="history-item">💬 {html_lib.escape(item[:40])}</div>', unsafe_allow_html=True)

    else:
        # ── Staff sidebar ─────────────────────────────────────────────────────
        if st.session_state.staff_user:
            user = st.session_state.staff_user
            st.markdown(f"""
            <div style="padding: 12px 0 16px 0; border-bottom: 1px solid var(--border); margin-bottom: 16px;">
                <div style="font-size: 11px; color: var(--text-muted); text-transform:uppercase; letter-spacing:1px;">Logged in as</div>
                <div style="font-family: 'Sora', sans-serif; font-size: 17px; font-weight: 700; margin-top: 4px;">{user['display_name']}</div>
                <div style="font-size: 12px; color: var(--accent-staff); margin-top: 2px;">{user['role']}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Navigation**")
            page = st.radio(
                "Page",
                ["📋 All Tickets", "📊 Analytics", "⚙️ My Assignments"],
                label_visibility="collapsed",
                key="staff_page",
            )
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            st.markdown("**Quick Filter**")
            quick_status   = st.selectbox("Status",   ["All"] + STATUS_OPTIONS,   key="qs")
            quick_priority = st.selectbox("Priority", ["All"] + PRIORITY_OPTIONS, key="qp")
            quick_category = st.selectbox("Category", ["All", "Vpn", "Network", "Email", "Hardware",
                                                        "Password", "Software", "Printer", "Slow",
                                                        "Teams", "Bsod", "Security", "General"], key="qc")
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            if st.button("🚪 Sign Out", use_container_width=True):
                st.session_state.staff_user = None
                st.rerun()
        else:
            st.markdown("""
            <div style="padding:12px; background:var(--bg-card); border:1px solid var(--border); border-radius:8px; font-size:13px; color:var(--text-secondary);">
                🔒 Sign in to manage tickets, assign issues, and view analytics.
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  USER CHATBOT MODE
# ═════════════════════════════════════════════════════════════════════════════

if st.session_state.app_mode == "user":

    # ── Init user session state ───────────────────────────────────────────────
    def _init_session():
        from rag_chatbot import ConversationalRAG, _fresh_session
        defaults = {
            "rag_model":         None,
            "rag_session":       _fresh_session(),
            "messages":          [],
            "chat_history":      [],
            "total_queries":     0,
            "total_resolved":    0,
            "user_name":         "",
            "user_email":        "",
            "name_collected":    False,
            "last_query":        "",
            "last_response":     "",
            "raised_tickets":    [],
            "notified_statuses": {},
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v
        if st.session_state.rag_model is None:
            with st.spinner("🔄 Loading AI engine..."):
                st.session_state.rag_model = ConversationalRAG()

    _init_session()

    # ── Check for ticket updates ──────────────────────────────────────────────
    def _check_ticket_updates() -> list:
        updates = []
        if not st.session_state.raised_tickets:
            return updates
        for i, t in enumerate(st.session_state.raised_tickets):
            tid   = t.get("ticket_id", "")
            fresh = get_ticket_by_id(tid)
            if not fresh:
                continue
            new_status  = fresh.get("status", "Open")
            last_status = st.session_state.notified_statuses.get(tid, "Open")
            st.session_state.raised_tickets[i] = fresh
            if new_status != last_status:
                updates.append(fresh)
                st.session_state.notified_statuses[tid] = new_status
        return updates

    ticket_updates = _check_ticket_updates()

    for updated_ticket in ticket_updates:
        tid      = updated_ticket["ticket_id"]
        status   = updated_ticket["status"]
        notes    = updated_ticket.get("resolution_notes", "").strip()
        assigned = updated_ticket.get("assigned_to", "IT Support")
        if status == "Resolved":
            note_section = f"\n\n📝 **Resolution Notes:**\n> {notes}" if notes else ""
            notification = (
                f"🎉 **Great news! Your ticket has been resolved.**\n\n---\n\n"
                f"🎫 **Ticket ID:** `{tid}`\n\n✅ **Status:** Resolved\n\n"
                f"👤 **Resolved by:** {assigned}{note_section}\n\n---\n\n"
                f"Your IT issue has been fixed. If the problem persists, describe it again and I'll open a new ticket."
            )
        elif status == "In Progress":
            notification = (
                f"🔧 **Update: Your ticket is now being worked on.**\n\n---\n\n"
                f"🎫 **Ticket ID:** `{tid}`\n\n🟡 **Status:** In Progress\n\n"
                f"👤 **Assigned to:** {assigned}\n\n---\n\n"
                f"Our IT team has picked up your ticket and is actively working on it."
            )
        elif status == "On Hold":
            notification = (
                f"⏸️ **Update: Your ticket is on hold.**\n\n---\n\n"
                f"🎫 **Ticket ID:** `{tid}`\n\n🟣 **Status:** On Hold\n\n"
                f"👤 **Assigned to:** {assigned}\n\n---\n\n"
                f"Your ticket is temporarily on hold — we'll update you as soon as work resumes."
            )
        elif status == "Closed":
            note_section = f"\n\n📝 **Notes:**\n> {notes}" if notes else ""
            notification = (
                f"📁 **Your ticket has been closed.**\n\n---\n\n"
                f"🎫 **Ticket ID:** `{tid}`\n\n⚫ **Status:** Closed\n\n"
                f"👤 **Closed by:** {assigned}{note_section}\n\n---\n\n"
                f"If you're still experiencing this issue, describe it again and I'll open a new ticket."
            )
        else:
            continue
        already_notified = any(
            msg.get("meta", {}).get("ticket_notification") == tid + "_" + status
            for msg in st.session_state.messages
        )
        if not already_notified:
            st.session_state.messages.append({
                "role":    "bot",
                "content": notification,
                "meta":    {"ticket_notification": tid + "_" + status},
            })

    # ── Render message helper ──────────────────────────────────────────────────
    def render_message(role: str, content: str, idx: int = None, meta: dict = None):
        if role == "bot":
            is_notification = meta and meta.get("ticket_notification")
            avatar = "📬" if is_notification else "🤖"
            with st.chat_message("assistant", avatar=avatar):
                if meta and meta.get("confidence"):
                    conf      = meta["confidence"]
                    css_class = "conf-high" if "High" in conf else ("conf-medium" if "Medium" in conf else "conf-low")
                    st.markdown(f'<div class="conf-badge {css_class}">{conf}</div>', unsafe_allow_html=True)
                st.markdown(content)
            if idx is not None and idx > 0 and not is_notification:
                c1, c2, c3 = st.columns([1, 1, 10])
                with c1:
                    if st.button("👍", key=f"like_{idx}", help="Helpful"):
                        if st.session_state.last_query:
                            save_feedback(query=st.session_state.last_query, answer=content, rating=1)
                            st.toast("Thanks for the feedback! 🙏", icon="✅")
                with c2:
                    if st.button("👎", key=f"dislike_{idx}", help="Not helpful"):
                        if st.session_state.last_query:
                            save_feedback(query=st.session_state.last_query, answer=content, rating=0)
                            st.toast("Feedback noted. We'll improve!", icon="📝")
        else:
            with st.chat_message("user", avatar="👤"):
                st.markdown(html_lib.escape(content))

    # ── Name collection screen ────────────────────────────────────────────────
    if not st.session_state.name_collected:
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-logo">🛡️</div>
            <div class="welcome-title">ITSM AI Assistant</div>
            <div class="welcome-sub">
                Enterprise-grade AI-powered IT support.<br>
                Describe your issue and get instant solutions from our knowledge base.
            </div>
        </div>
        """, unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("<div style='text-align:center; color:var(--text-secondary); margin-bottom:16px; font-size:18px;'>Please enter your name to get started</div>", unsafe_allow_html=True)
            name_input  = st.text_input("Your Name",             placeholder="e.g. Ravi Kumar",       label_visibility="collapsed")
            email_input = st.text_input("Work Email (optional)", placeholder="e.g. ravi@company.com", label_visibility="collapsed")
            if st.button("Start Chat  →", use_container_width=True):
                if name_input.strip():
                    st.session_state.user_name      = name_input.strip()
                    st.session_state.user_email     = email_input.strip()
                    st.session_state.name_collected = True
                    greeting = (
                        f"Hello **{name_input.strip()}**! 👋 I'm your ITSM AI Assistant.\n\n"
                        f"I can help you with:\n\n"
                        f"🔐 **Password & Account** issues\n\n"
                        f"🌐 **Network & VPN** problems\n\n"
                        f"💻 **Hardware & Software** support\n\n"
                        f"🖨️ **Printer, Email, Teams** and more\n\n"
                        f"---\n\nJust describe your IT issue in plain language."
                    )
                    st.session_state.messages.append({"role": "bot", "content": greeting})
                    st.rerun()
                else:
                    st.warning("Please enter your name to continue.")
        st.stop()

    # ── Welcome chips ──────────────────────────────────────────────────────────
    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-logo">🛡️</div>
            <div class="welcome-title">How can I help you today?</div>
            <div class="welcome-sub">Describe your IT issue and I'll find the best solution from our knowledge base.</div>
            <div class="quick-chips">
                <div class="chip">🔐 Password reset</div>
                <div class="chip">🌐 VPN not connecting</div>
                <div class="chip">📧 Outlook issue</div>
                <div class="chip">🖥️ Slow computer</div>
                <div class="chip">🖨️ Printer problem</div>
                <div class="chip">💻 Software crash</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Render all messages ────────────────────────────────────────────────────
    for i, msg in enumerate(st.session_state.messages):
        render_message(msg["role"], msg["content"], idx=i, meta=msg.get("meta"))

    # ── Chat input ─────────────────────────────────────────────────────────────
    stage = st.session_state.rag_session.get("stage", "greet")
    placeholder_map = {
        "greet":    f"Hi {st.session_state.user_name}! What IT issue are you facing today?",
        "clarify":  "Type your answer...",
        "confirm":  "Reply yes / no / alternative...",
        "escalate": "Type your name and employee ID...",
        "done":     "Ask another question or describe a new issue...",
    }
    placeholder = placeholder_map.get(stage, "Describe your IT issue...")
    prompt = st.chat_input(placeholder)

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append(prompt[:60])
        st.session_state.total_queries += 1
        st.session_state.last_query = prompt

        if prompt.lower().strip() in ["hi", "hello", "hey", "helo", "hii"]:
            response = f"Hello **{st.session_state.user_name}**! 👋 What IT issue can I help you resolve today?"
            st.session_state.messages.append({"role": "bot", "content": response})
            st.session_state.last_response = response
            st.rerun()

        with st.spinner(""):
            typing_placeholder = st.empty()
            typing_placeholder.markdown("""
            <div style="display:flex; gap:12px; align-items:center; padding:16px 0;">
                <div style="width:36px; height:36px; border-radius:10px;
                            background:linear-gradient(135deg,#1e3a6e,#2563eb);
                            display:flex; align-items:center; justify-content:center; font-size:18px;">🤖</div>
                <div style="background:#1a1d27; border:1px solid #2a2d3e; border-radius:12px; padding:14px 20px;">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            result = st.session_state.rag_model.respond(prompt, st.session_state.rag_session)
            time.sleep(0.4)
            typing_placeholder.empty()

        st.session_state.rag_session  = result["session"]
        response                       = result["reply"]
        st.session_state.last_response = response

        meta = {}
        if result.get("incidents"):
            top = result["incidents"][0]
            meta["confidence"] = top.get("confidence_label", "")

        if result.get("resolved"):
            st.session_state.total_resolved += 1
            st.toast("Issue marked as resolved! ✅", icon="🎉")

        if result.get("escalated") and result.get("ticket"):
            ticket = result["ticket"]
            st.session_state.raised_tickets.append(ticket)
            st.session_state.notified_statuses[ticket["ticket_id"]] = "Open"
            st.toast(f"Ticket {ticket['ticket_id']} raised!", icon="🎫")

        st.session_state.messages.append({"role": "bot", "content": response, "meta": meta})
        st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
#  STAFF PORTAL MODE
# ═════════════════════════════════════════════════════════════════════════════

else:  # app_mode == "staff"

    # ── Login gate ────────────────────────────────────────────────────────────
    if not st.session_state.staff_user:
        st.markdown("<div style='height: 60px'></div>", unsafe_allow_html=True)
        _, col, _ = st.columns([1, 1.4, 1])
        with col:
            st.markdown("""
            <div class="login-card">
                <div style="text-align:center; font-size:40px; margin-bottom:16px;">🔧</div>
                <div style="font-family:'Sora',sans-serif; font-size:24px; font-weight:700; text-align:center; margin-bottom:8px;">Staff Portal</div>
                <div style="font-size:14px; color:var(--text-secondary); text-align:center; margin-bottom:28px;">Sign in to manage IT support tickets</div>
            </div>
            """, unsafe_allow_html=True)

            username = st.text_input("Username", placeholder="Enter your username", key="login_user")
            password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_pass")

            if st.button("Sign In", use_container_width=True):
                user = authenticate(username.strip(), password.strip())
                if user:
                    st.session_state.staff_user = user
                    st.success(f"Welcome, {user['display_name']}!")
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password.")

            st.markdown("""
            <div style="text-align:center; margin-top:20px; font-size:12px; color:var(--text-muted);">
                Demo credentials:<br>
                admin / admin123 &nbsp;|&nbsp; staff01 / staff456 &nbsp;|&nbsp; manager / manager999
            </div>
            """, unsafe_allow_html=True)
        st.stop()

    # ── Staff dashboard ───────────────────────────────────────────────────────
    user             = st.session_state.staff_user
    page             = st.session_state.get("staff_page", "📋 All Tickets")
    quick_status     = st.session_state.get("qs", "All")
    quick_priority   = st.session_state.get("qp", "All")
    quick_category   = st.session_state.get("qc", "All")

    all_tickets = load_tickets()
    stats       = get_ticket_stats()

    filtered_tickets = all_tickets
    if quick_status   != "All": filtered_tickets = [t for t in filtered_tickets if t.get("status")   == quick_status]
    if quick_priority != "All": filtered_tickets = [t for t in filtered_tickets if t.get("priority") == quick_priority]
    if quick_category != "All": filtered_tickets = [t for t in filtered_tickets if t.get("category","").lower() == quick_category.lower()]

    # ── PAGE: ALL TICKETS ──────────────────────────────────────────────────────
    if "All Tickets" in page:
        st.markdown(f"""
        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:24px;">
            <div>
                <div style="font-family:'Sora',sans-serif; font-size:26px; font-weight:700;">IT Support Tickets</div>
                <div style="font-size:13px; color:var(--text-secondary); margin-top:4px;">
                    {len(filtered_tickets)} tickets shown · Last updated {datetime.now().strftime('%I:%M %p')}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(5)
        metrics = [
            ("blue",   "📬", "Total",       stats.get("total", 0),       "All tickets"),
            ("red",    "🔴", "Open",         stats.get("Open", 0),         "Needs attention"),
            ("yellow", "🟡", "In Progress",  stats.get("In Progress", 0),  "Being worked on"),
            ("green",  "🟢", "Resolved",     stats.get("Resolved", 0),     "Fixed"),
            ("orange", "⚠️", "Critical",     stats.get("critical", 0),     "High priority"),
        ]
        for col, (color, icon, label, value, delta) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card {color}">
                    <div class="metric-icon">{icon}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-delta">{delta}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

        search = st.text_input("🔍 Search tickets", placeholder="Search by ticket ID, user name, issue...", label_visibility="collapsed")
        if search:
            s = search.lower()
            filtered_tickets = [
                t for t in filtered_tickets
                if s in t.get("ticket_id","").lower()
                or s in t.get("user_name","").lower()
                or s in t.get("issue","").lower()
                or s in t.get("category","").lower()
            ]

        st.markdown(f"<div class='section-header'>Tickets ({len(filtered_tickets)})</div>", unsafe_allow_html=True)

        if not filtered_tickets:
            st.markdown("""
            <div style="text-align:center; padding:60px; color:var(--text-secondary);">
                <div style="font-size:40px; margin-bottom:12px;">📭</div>
                <div>No tickets found matching your filters.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            h1, h2, h3, h4, h5, h6 = st.columns([1.5, 3.5, 1.2, 1.2, 1.5, 2])
            for col, label in zip([h1,h2,h3,h4,h5,h6], ["Ticket ID","Issue","Status","Priority","Category","Created"]):
                col.markdown(f"<div style='font-size:11px; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.5px; padding:4px 0; border-bottom:1px solid var(--border);'>{label}</div>", unsafe_allow_html=True)

            for ticket in filtered_tickets:
                status_css   = ticket.get("status","Open").lower().replace(" ","")
                priority_css = ticket.get("priority","Medium").lower()
                c1, c2, c3, c4, c5, c6 = st.columns([1.5, 3.5, 1.2, 1.2, 1.5, 2])
                with c1:
                    st.markdown(f'<div class="ticket-id-badge">{ticket.get("ticket_id","")}</div>', unsafe_allow_html=True)
                with c2:
                    issue_text = ticket.get("issue","")[:55]
                    st.markdown(f'<div style="font-size:13px; color:var(--text-primary); padding:8px 0;">{issue_text}{"..." if len(ticket.get("issue",""))>55 else ""}</div>', unsafe_allow_html=True)
                with c3:
                    st.markdown(f'<div class="status-badge status-{status_css}" style="margin-top:6px;">{ticket.get("status","")}</div>', unsafe_allow_html=True)
                with c4:
                    st.markdown(f'<div class="priority-badge priority-{priority_css}" style="margin-top:6px;">{ticket.get("priority","")}</div>', unsafe_allow_html=True)
                with c5:
                    st.markdown(f'<div style="font-size:12px; color:var(--text-secondary); padding:8px 0;">{ticket.get("category","")}</div>', unsafe_allow_html=True)
                with c6:
                    created = ticket.get("created_at","")[:10]
                    st.markdown(f'<div style="font-size:12px; color:var(--text-secondary); padding:8px 0;">{created}</div>', unsafe_allow_html=True)

                with st.expander(f"  🔧 Manage {ticket.get('ticket_id','')}"):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown("**Issue Details**")
                        st.markdown(f"**User:** {ticket.get('user_name','N/A')}")
                        if ticket.get("user_email"):
                            st.markdown(f"**Email:** {ticket.get('user_email','')}")
                        st.markdown(f"**Full Issue:** {ticket.get('issue','')}")
                        st.markdown(f"**Created:** {ticket.get('created_at','')[:19].replace('T',' ')}")
                        st.markdown(f"**Updated:** {ticket.get('updated_at','')[:19].replace('T',' ')}")
                        if ticket.get("clarify_context"):
                            st.markdown("**Conversation Context:**")
                            st.markdown(f'<div class="context-box">{ticket.get("clarify_context","")}</div>', unsafe_allow_html=True)
                        if ticket.get("confidence_score"):
                            st.markdown(f"**AI Confidence Score:** {ticket.get('confidence_score',0)}%")
                    with col_b:
                        st.markdown("**Update Ticket**")
                        tid = ticket.get("ticket_id","")
                        current_status_idx = STATUS_OPTIONS.index(ticket.get("status","Open")) if ticket.get("status") in STATUS_OPTIONS else 0
                        new_status = st.selectbox("Status", STATUS_OPTIONS, index=current_status_idx, key=f"status_{tid}")
                        current_priority_idx = PRIORITY_OPTIONS.index(ticket.get("priority","Medium")) if ticket.get("priority") in PRIORITY_OPTIONS else 2
                        new_priority = st.selectbox("Priority", PRIORITY_OPTIONS, index=current_priority_idx, key=f"priority_{tid}")
                        all_agents = ["Unassigned"] + get_all_staff_names()
                        current_assign = ticket.get("assigned_to","Unassigned")
                        assign_idx = all_agents.index(current_assign) if current_assign in all_agents else 0
                        new_assignee = st.selectbox("Assign To", all_agents, index=assign_idx, key=f"assign_{tid}")
                        new_notes = st.text_area("Resolution Notes", value=ticket.get("resolution_notes",""),
                                                  placeholder="Add resolution steps, findings, or notes...",
                                                  key=f"notes_{tid}", height=100)
                        if st.button(f"💾 Save Changes", key=f"save_{tid}"):
                            success = update_ticket(ticket_id=tid, status=new_status,
                                                    assigned_to=new_assignee, notes=new_notes, priority=new_priority)
                            if success:
                                st.success(f"✅ Ticket {tid} updated successfully!")
                                st.rerun()
                            else:
                                st.error("Failed to update ticket.")

                st.markdown("<hr style='border:none; border-top:1px solid var(--border); margin:4px 0;'>", unsafe_allow_html=True)

    # ── PAGE: ANALYTICS ────────────────────────────────────────────────────────
    elif "Analytics" in page:
        st.markdown("<div style='font-family:Sora,sans-serif; font-size:26px; font-weight:700; margin-bottom:24px;'>Analytics Dashboard</div>", unsafe_allow_html=True)

        if not all_tickets:
            st.info("No ticket data available yet. Tickets will appear here once users raise them through the chatbot.")
            st.stop()

        df = pd.DataFrame(all_tickets)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='section-header'>Tickets by Status</div>", unsafe_allow_html=True)
            status_counts = df["status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            st.dataframe(status_counts, use_container_width=True, hide_index=True)
        with col2:
            st.markdown("<div class='section-header'>Tickets by Category</div>", unsafe_allow_html=True)
            cat_counts = df["category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            st.dataframe(cat_counts, use_container_width=True, hide_index=True)

        st.markdown("<div class='section-header'>Tickets by Priority</div>", unsafe_allow_html=True)
        pri_counts = df["priority"].value_counts().reset_index()
        pri_counts.columns = ["Priority", "Count"]
        st.dataframe(pri_counts, use_container_width=True, hide_index=True)

        st.markdown("<div class='section-header'>All Ticket Data</div>", unsafe_allow_html=True)
        display_cols  = ["ticket_id","user_name","category","issue","status","priority","assigned_to","created_at"]
        available_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(df[available_cols].sort_values("created_at", ascending=False),
                     use_container_width=True, hide_index=True)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label     = "⬇️ Export All Tickets (CSV)",
            data      = csv_data,
            file_name = f"tickets_export_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime      = "text/csv",
        )

    # ── PAGE: MY ASSIGNMENTS ───────────────────────────────────────────────────
    elif "My Assignments" in page:
        st.markdown(f"<div style='font-family:Sora,sans-serif; font-size:26px; font-weight:700; margin-bottom:24px;'>My Assignments — {user['display_name']}</div>", unsafe_allow_html=True)

        my_tickets = [t for t in all_tickets if t.get("assigned_to","").lower() == user["display_name"].lower()]

        if not my_tickets:
            st.markdown("""
            <div style="text-align:center; padding:60px; color:var(--text-secondary);">
                <div style="font-size:40px; margin-bottom:12px;">🎉</div>
                <div>No tickets assigned to you right now.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            open_count     = sum(1 for t in my_tickets if t.get("status") == "Open")
            progress_count = sum(1 for t in my_tickets if t.get("status") == "In Progress")
            resolved_count = sum(1 for t in my_tickets if t.get("status") == "Resolved")

            c1, c2, c3 = st.columns(3)
            for col, label, value, color in [
                (c1, "Assigned to Me", len(my_tickets), "blue"),
                (c2, "In Progress",    progress_count,  "yellow"),
                (c3, "Resolved",       resolved_count,  "green"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="metric-card {color}">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

            for ticket in my_tickets:
                status_css   = ticket.get("status","Open").lower().replace(" ","")
                priority_css = ticket.get("priority","Medium").lower()
                with st.expander(f"🎫 {ticket.get('ticket_id','')} — {ticket.get('issue','')[:50]}"):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown(f"**User:** {ticket.get('user_name','N/A')}")
                        st.markdown(f"**Issue:** {ticket.get('issue','')}")
                        st.markdown(f"**Created:** {ticket.get('created_at','')[:10]}")
                        st.markdown(f"""
                        <span class="status-badge status-{status_css}">{ticket.get('status','')}</span>
                        &nbsp;
                        <span class="priority-badge priority-{priority_css}">{ticket.get('priority','')}</span>
                        """, unsafe_allow_html=True)
                        if ticket.get("clarify_context"):
                            st.markdown("**User's Conversation Context:**")
                            st.markdown(f'<div class="context-box">{ticket.get("clarify_context","")}</div>', unsafe_allow_html=True)
                    with col_b:
                        tid = ticket.get("ticket_id","")
                        current_status_idx = STATUS_OPTIONS.index(ticket.get("status","Open")) if ticket.get("status") in STATUS_OPTIONS else 0
                        new_status = st.selectbox("Update Status", STATUS_OPTIONS, index=current_status_idx, key=f"my_status_{tid}")
                        new_notes  = st.text_area("Resolution Notes", value=ticket.get("resolution_notes",""),
                                                   placeholder="Document your resolution steps...", key=f"my_notes_{tid}", height=120)
                        if st.button("💾 Update", key=f"my_save_{tid}"):
                            update_ticket(ticket_id=tid, status=new_status, notes=new_notes)
                            st.success(f"✅ Updated {tid}")
                            st.rerun()