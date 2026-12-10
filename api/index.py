import hashlib
import hmac
import logging
import os
import re
import time as pytime
import uuid
from datetime import datetime, time, timedelta, timezone
from functools import wraps

import google.generativeai as genai
import requests as http_requests
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

# ===============================
# CONFIGURATION
# ===============================

logging.basicConfig(level=logging.INFO)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} environment variable not set")
    return value


GEN_API_KEY = _require_env("GEN_API")
# Google retires models over time, so the name can be changed in Vercel without editing code
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Supabase (secret key, server side only)
SUPABASE_URL = _require_env("SUPABASE_URL").rstrip("/")
SUPABASE_SERVICE_KEY = _require_env("SUPABASE_SERVICE_KEY")

# Secret used to hash IP addresses so they cannot be reversed by brute force
IP_HASH_SALT = _require_env("IP_HASH_SALT")

# Dashboard sign-in: the Firebase project, and the owners (always administrators).
# Other administrators and agents are managed on the Manage Agents page.
FIREBASE_PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID", "umbrellalabs-faq")
ADMIN_EMAILS = {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}

# How much recent history is sent to Gemini (the old Redis setup used a 24 hour expiry)
CONTEXT_HOURS = int(os.environ.get("CONTEXT_HOURS", "24"))
CONTEXT_MAX_MESSAGES = 40
MAX_MESSAGE_CHARS = 4000

if not ADMIN_EMAILS:
    logging.warning("ADMIN_EMAILS is empty: nobody can sign in as an owner until a first administrator exists")

genai.configure(api_key=GEN_API_KEY)

# Load system instructions (STATIC, SAFE)
from .instructions import instructions as SYSTEM_PROMPT

# ===============================
# GEMINI MODEL
# ===============================

generation_config = {
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 2048,
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT",       "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH",      "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    generation_config=generation_config,
    safety_settings=safety_settings,
)

# ===============================
# FLASK APP
# ===============================

app = Flask(__name__)

# Any website may call the API. Admin routes still need a valid Firebase token in the
# Authorization header (no cookies are used), so opening CORS does not expose them.
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ===============================
# SUPABASE HELPERS  (PostgREST over HTTPS)
# ===============================


def _sb(method: str, path: str, *, params=None, body=None, prefer: str | None = None):
    """
    Call Supabase's REST API. The secret key goes in the apikey header only:
    sb_secret_ keys are not JWTs, so sending them as a bearer token fails.
    """
    headers = {"apikey": SUPABASE_SERVICE_KEY, "Content-Type": "application/json"}
    if prefer:
        headers["Prefer"] = prefer
    resp = http_requests.request(
        method,
        f"{SUPABASE_URL}/rest/v1/{path}",
        headers=headers,
        params=params,
        json=body,
        timeout=8,
    )
    resp.raise_for_status()
    return resp


def db_load_context(ip_hash: str, session_id: str) -> list:
    """Recent messages for one conversation, oldest first, starting with a user message."""
    since = (datetime.now(timezone.utc) - timedelta(hours=CONTEXT_HOURS)).isoformat()
    try:
        resp = _sb("GET", "chat_messages", params={
            "ip_hash": f"eq.{ip_hash}",
            "session_id": f"eq.{session_id}",
            "created_at": f"gte.{since}",
            "select": "role,text:content",
            "order": "id.desc",
            "limit": str(CONTEXT_MAX_MESSAGES),
        })
        rows = list(reversed(resp.json()))
    except Exception:
        logging.exception("Could not load conversation history")
        return []

    # Gemini history must start with a user turn
    while rows and rows[0]["role"] != "user":
        rows.pop(0)
    return rows


def db_save_turn(ip_hash: str, session_id: str, user_text: str, model_text: str) -> bool:
    """Append one user message and one model message."""
    try:
        _sb("POST", "chat_messages", prefer="return=minimal", body=[
            {"ip_hash": ip_hash, "session_id": session_id, "role": "user",  "content": user_text},
            {"ip_hash": ip_hash, "session_id": session_id, "role": "model", "content": model_text},
        ])
        return True
    except Exception:
        logging.exception("Could not save conversation turn")
        return False


def db_clear(ip_hash: str, session_id: str) -> None:
    _sb("DELETE", "chat_messages", prefer="return=minimal", params={
        "ip_hash": f"eq.{ip_hash}",
        "session_id": f"eq.{session_id}",
    })


# ===============================
# USER IDENTITY HELPERS
# ===============================


def get_client_ip() -> str:
    """Real client IP, honouring common reverse-proxy headers."""
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        return xff.split(",")[0].strip()
    real_ip = request.headers.get("X-Real-IP", "")
    if real_ip:
        return real_ip.strip()
    return request.remote_addr or "unknown"


def hash_ip(ip: str) -> str:
    """Salted hash, so raw addresses are never stored and cannot be brute forced."""
    return hmac.new(IP_HASH_SALT.encode(), ip.encode(), hashlib.sha256).hexdigest()[:16]


def _clean(value, limit: int) -> str:
    return str(value or "").strip()[:limit]


# ===============================
# ADMIN AUTHENTICATION  (Firebase ID token)
# ===============================

_google_request = google_requests.Request()

# Who is allowed in is kept for a short time, so each request does not need a database lookup.
# A removed or disabled agent loses access within this many seconds.
ROLE_CACHE_SECONDS = 20
_role_cache: dict = {}


def _role_for(email: str):
    """'admin', 'agent', or None. Owners in ADMIN_EMAILS are always administrators."""
    if email in ADMIN_EMAILS:
        return "admin"
    hit = _role_cache.get(email)
    if hit and hit[0] > pytime.monotonic():
        return hit[1]
    try:
        rows = _sb("GET", "staff", params={
            "email": f"eq.{email}", "active": "eq.true", "select": "role", "limit": "1",
        }).json()
    except Exception:
        logging.exception("Role lookup failed")
        return None                       # fail closed
    role = rows[0]["role"] if rows else None
    _role_cache[email] = (pytime.monotonic() + ROLE_CACHE_SECONDS, role)
    return role


def _staff_guard(allowed_roles):
    """Allow only signed-in people with a verified email whose role is in allowed_roles."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            header = request.headers.get("Authorization", "")
            if not header.startswith("Bearer "):
                return jsonify({"error": "Unauthorized"}), 401
            try:
                claims = google_id_token.verify_firebase_token(
                    header[7:], _google_request, audience=FIREBASE_PROJECT_ID
                )
            except Exception:
                return jsonify({"error": "Unauthorized"}), 401
            if not claims:
                return jsonify({"error": "Unauthorized"}), 401

            email = (claims.get("email") or "").lower()
            if not claims.get("email_verified") or not email:
                return jsonify({"error": "Forbidden"}), 403
            role = _role_for(email)
            if role not in allowed_roles:
                return jsonify({"error": "Forbidden"}), 403

            g.admin_email = email
            g.role = role
            return fn(*args, **kwargs)
        return wrapper
    return decorator


require_staff = _staff_guard({"admin", "agent"})   # agents and administrators
require_admin = _staff_guard({"admin"})            # administrators only


def _db_failed(exc: Exception):
    logging.error("Database error: %s", exc, exc_info=True)
    return jsonify({"error": "Database error", "status": "error"}), 502


# ===============================
# PUBLIC ROUTES
# ===============================


@app.route("/")
def home():
    return jsonify({"status": "AI Agent API is running", "model": MODEL_NAME})


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return "", 200

    try:
        data = request.get_json(silent=True) or {}
        message = _clean(data.get("message"), MAX_MESSAGE_CHARS + 1)
        session_id = _clean(data.get("session_id", "default"), 100) or "default"

        if not message:
            return jsonify({"error": "Message is required"}), 400
        if len(message) > MAX_MESSAGE_CHARS:
            return jsonify({"error": f"Message is too long (max {MAX_MESSAGE_CHARS} characters)"}), 400

        ip_hash = hash_ip(get_client_ip())
        logging.info("Chat request | ip=%s | session=%s", ip_hash, session_id)

        # The system prompt is added in memory and never stored
        history = [
            {"role": "user",  "parts": [SYSTEM_PROMPT]},
            {"role": "model", "parts": ["Understood. I will follow these instructions."]},
        ] + [{"role": r["role"], "parts": [r["text"]]} for r in db_load_context(ip_hash, session_id)]

        convo = model.start_chat(history=history)
        response = convo.send_message(message)
        answer = response.text

        db_save_turn(ip_hash, session_id, message, answer)

        needs_human = "unable_to_solve_query" in answer
        clean_answer = answer.replace("unable_to_solve_query", "").strip()

        return jsonify({
            "response": clean_answer,
            "needs_human": needs_human,
            "session_id": session_id,
            "status": "success",
        })

    except Exception as e:
        logging.exception("Chat error")
        return jsonify({"error": "Internal server error", "status": "error"}), 500


@app.route("/api/clear", methods=["POST"])
def clear_history():
    try:
        data = request.get_json(silent=True) or {}
        session_id = _clean(data.get("session_id", "default"), 100) or "default"
        db_clear(hash_ip(get_client_ip()), session_id)
        return jsonify({"message": f"Conversation cleared for session {session_id}", "status": "success"})
    except Exception as e:
        logging.exception("Clear error")
        return jsonify({"error": "Internal server error", "status": "error"}), 500


@app.route("/api/missed-request", methods=["POST", "OPTIONS"])
def missed_request():
    """Called by the chat widget when nobody was online to take a human chat."""
    if request.method == "OPTIONS":
        return "", 200

    data = request.get_json(silent=True) or {}
    reason = _clean(data.get("reason"), 20)
    row = {
        "session_id": _clean(data.get("session_id"), 100) or None,
        "ip_hash":    hash_ip(get_client_ip()),   # lets the dashboard show this visitor's chat history
        "name":       _clean(data.get("name"), 200) or None,
        "email":      _clean(data.get("email"), 200) or None,
        "phone":      _clean(data.get("phone"), 50) or None,
        "message":    _clean(data.get("message"), 2000) or None,
        "reason":     reason if reason in ("no_agents", "timeout") else None,
    }
    if not row["email"] and not row["phone"]:
        return jsonify({"error": "An email or phone number is required"}), 400

    try:
        _sb("POST", "missed_requests", prefer="return=minimal", body=row)
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


@app.route("/api/health", methods=["GET"])
def health_check():
    try:
        _sb("GET", "chat_messages", params={"select": "id", "limit": "1"})
        db_ok = True
    except Exception:
        db_ok = False
    return jsonify({
        "status": "healthy" if db_ok else "degraded",
        "model": MODEL_NAME,
        "database": "ok" if db_ok else "unreachable",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), 200 if db_ok else 503


# ===============================
# ADMIN ROUTES  (dashboard)
# ===============================


@app.route("/api/admin/sessions", methods=["GET"])
@require_staff
def admin_sessions():
    try:
        rows = _sb("GET", "session_summaries", params={
            "order": "last_at.desc",
            "limit": "300",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"sessions": rows})


@app.route("/api/admin/messages", methods=["GET"])
@require_staff
def admin_messages():
    ip_hash = _clean(request.args.get("ip_hash"), 64)
    session_id = _clean(request.args.get("session_id"), 100)
    if not ip_hash or not session_id:
        return jsonify({"error": "ip_hash and session_id are required"}), 400
    try:
        rows = _sb("GET", "chat_messages", params={
            "ip_hash": f"eq.{ip_hash}",
            "session_id": f"eq.{session_id}",
            "select": "role,text:content,created_at",
            "order": "id.asc",
            "limit": "1000",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"messages": rows})


@app.route("/api/admin/analytics", methods=["GET"])
@require_staff
def admin_analytics():
    today = datetime.now(timezone.utc).date()
    try:
        start_day = datetime.strptime(request.args["start"], "%Y-%m-%d").date() if "start" in request.args \
            else today - timedelta(days=182)
        end_day = datetime.strptime(request.args["end"], "%Y-%m-%d").date() if "end" in request.args else today
    except ValueError:
        return jsonify({"error": "Dates must look like 2026-11-27"}), 400

    p_start = datetime.combine(start_day, time.min, tzinfo=timezone.utc).isoformat()
    p_end = datetime.combine(end_day, time.max, tzinfo=timezone.utc).isoformat()

    try:
        s = _sb("POST", "rpc/analytics_summary", body={"p_start": p_start, "p_end": p_end}).json()
    except Exception as e:
        return _db_failed(e)

    s["avg_messages"] = round(s["total_messages"] / s["total_sessions"], 1) if s["total_sessions"] else 0
    s["retention"] = round(100 * s["returning_users"] / s["total_users"]) if s["total_users"] else 0
    s["response_rate"] = round(100 * s["bot_messages"] / s["user_messages"]) if s["user_messages"] else 0
    return jsonify(s)


@app.route("/api/admin/missed", methods=["GET"])
@require_staff
def admin_missed():
    try:
        rows = _sb("GET", "missed_requests", params={
            "order": "created_at.desc",
            "limit": "300",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"requests": rows, "unseen": sum(1 for r in rows if not r.get("seen_at"))})


@app.route("/api/admin/missed/count", methods=["GET"])
@require_staff
def admin_missed_count():
    try:
        resp = _sb("GET", "missed_requests", prefer="count=exact", params={
            "seen_at": "is.null",
            "select": "id",
            "limit": "1",
        })
        # Content-Range looks like "0-0/5" or "*/0"
        unseen = int(resp.headers.get("Content-Range", "*/0").split("/")[-1])
    except Exception as e:
        return _db_failed(e)
    return jsonify({"unseen": unseen})


@app.route("/api/admin/missed/<int:missed_id>/seen", methods=["POST"])
@require_staff
def admin_missed_seen(missed_id: int):
    try:
        _sb("PATCH", "missed_requests", prefer="return=minimal",
            params={"id": f"eq.{missed_id}"},
            body={"seen_at": datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


@app.route("/api/admin/missed/seen-all", methods=["POST"])
@require_staff
def admin_missed_seen_all():
    try:
        _sb("PATCH", "missed_requests", prefer="return=minimal",
            params={"seen_at": "is.null"},
            body={"seen_at": datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


# ===============================
# LIVE CHAT  (visitors and dashboard agents)
# ===============================
# Visitors and agents never talk to each other directly. Both sides call this API,
# which stores everything in Supabase, and each side polls for new messages.

LIVE_REQUEST_TIMEOUT_SECONDS = 90   # a request nobody accepts in this time counts as missed
AGENT_ONLINE_SECONDS = 30           # an agent is online if their heartbeat is newer than this
LIVE_MAX_AGE_HOURS = 12             # live chats older than this are hidden from the agent panel
MAX_LIVE_MESSAGE_CHARS = 2000


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(value: str) -> datetime:
    """Parse a Supabase timestamp on any Python 3.x (fraction digits vary)."""
    value = value.replace("Z", "+00:00")
    m = re.match(r"^(.*?)(\.\d+)?([+-]\d\d:\d\d)$", value)
    if m:
        base, frac, tz = m.groups()
        value = f"{base}{(frac or '.0')[:7].ljust(7, '0')}{tz}"
    return datetime.fromisoformat(value)


def _uuid_arg(value):
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, AttributeError):
        return None


def _agents_online() -> int:
    since = _iso(_now() - timedelta(seconds=AGENT_ONLINE_SECONDS))
    rows = _sb("GET", "agent_presence", params={"last_seen": f"gte.{since}", "select": "agent_email"}).json()
    return len(rows)


def _get_live_chat(chat_id: str):
    rows = _sb("GET", "live_chats", params={"id": f"eq.{chat_id}", "select": "*", "limit": "1"}).json()
    return rows[0] if rows else None


def _add_live_message(chat_id: str, sender: str, text: str) -> dict:
    row = _sb("POST", "live_messages", prefer="return=representation", body={
        "chat_id": chat_id, "sender": sender, "content": text[:4000],
    }).json()[0]
    return {"id": row["id"], "chat_id": row["chat_id"], "sender": row["sender"],
            "text": row["content"], "created_at": row["created_at"]}


# ── Visitor side (called by the chat widget) ──────────────────

@app.route("/api/live/status", methods=["GET"])
def live_status():
    try:
        return jsonify({"agents_online": _agents_online()})
    except Exception as e:
        return _db_failed(e)


@app.route("/api/live/request", methods=["POST", "OPTIONS"])
def live_request():
    """Ask for a human. Returns a chat_id, or status "no_agents" when nobody is online."""
    if request.method == "OPTIONS":
        return "", 200

    data = request.get_json(silent=True) or {}
    session_id = _clean(data.get("session_id"), 100) or "default"
    ip_hash = hash_ip(get_client_ip())

    try:
        cutoff = _iso(_now() - timedelta(seconds=LIVE_REQUEST_TIMEOUT_SECONDS))
        existing = _sb("GET", "live_chats", params={
            "ip_hash": f"eq.{ip_hash}",
            "session_id": f"eq.{session_id}",
            "or": f"(status.eq.live,and(status.eq.pending,created_at.gte.{cutoff}))",
            "select": "id,status",
            "order": "created_at.desc",
            "limit": "1",
        }).json()
        if existing:
            return jsonify({"chat_id": existing[0]["id"], "status": existing[0]["status"]})

        if _agents_online() == 0:
            return jsonify({"status": "no_agents"})

        row = _sb("POST", "live_chats", prefer="return=representation", body={
            "ip_hash": ip_hash,
            "session_id": session_id,
            "customer_name": _clean(data.get("name"), 100) or "Customer",
            "last_message": _clean(data.get("last_message"), 500) or None,
        }).json()[0]
    except Exception as e:
        return _db_failed(e)
    return jsonify({"chat_id": row["id"], "status": "pending"})


@app.route("/api/live/poll", methods=["GET"])
def live_poll():
    """Visitor checks the chat: its status plus any new agent or system messages."""
    chat_id = _uuid_arg(request.args.get("chat_id"))
    if not chat_id:
        return jsonify({"error": "chat_id is required"}), 400
    after = request.args.get("after", 0, type=int)

    try:
        chat = _get_live_chat(chat_id)
        if not chat:
            return jsonify({"error": "Chat not found"}), 404

        status = chat["status"]
        if status == "pending" and (_now() - _parse_ts(chat["created_at"])).total_seconds() > LIVE_REQUEST_TIMEOUT_SECONDS:
            _sb("PATCH", "live_chats", prefer="return=minimal",
                params={"id": f"eq.{chat_id}", "status": "eq.pending"},
                body={"status": "expired", "ended_at": _iso(_now())})
            status = "expired"

        messages = []
        if status in ("live", "ended"):
            messages = _sb("GET", "live_messages", params={
                "chat_id": f"eq.{chat_id}",
                "id": f"gt.{after}",
                "sender": "in.(agent,system)",
                "select": "id,sender,text:content,created_at",
                "order": "id.asc",
                "limit": "200",
            }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": status, "agent_name": chat.get("agent_name"), "messages": messages})


@app.route("/api/live/message", methods=["POST", "OPTIONS"])
def live_message():
    if request.method == "OPTIONS":
        return "", 200

    data = request.get_json(silent=True) or {}
    chat_id = _uuid_arg(data.get("chat_id"))
    text = _clean(data.get("text"), MAX_LIVE_MESSAGE_CHARS)
    if not chat_id or not text:
        return jsonify({"error": "chat_id and text are required"}), 400

    try:
        chat = _get_live_chat(chat_id)
        if not chat:
            return jsonify({"error": "Chat not found"}), 404
        if chat["status"] != "live":
            return jsonify({"error": "This chat is not live"}), 409
        msg = _add_live_message(chat_id, "user", text)
    except Exception as e:
        return _db_failed(e)
    return jsonify({"message": msg})


@app.route("/api/live/end", methods=["POST", "OPTIONS"])
def live_end():
    if request.method == "OPTIONS":
        return "", 200

    data = request.get_json(silent=True) or {}
    chat_id = _uuid_arg(data.get("chat_id"))
    if not chat_id:
        return jsonify({"error": "chat_id is required"}), 400

    try:
        rows = _sb("PATCH", "live_chats", prefer="return=representation",
                   params={"id": f"eq.{chat_id}", "status": "in.(pending,live)"},
                   body={"status": "ended", "ended_at": _iso(_now())}).json()
        if rows and rows[0].get("agent_email"):
            _add_live_message(chat_id, "system", "The user disconnected")
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


# ── Agent side (dashboard, signed-in admins only) ─────────────

@app.route("/api/admin/live/heartbeat", methods=["POST"])
@require_staff
def admin_live_heartbeat():
    data = request.get_json(silent=True) or {}
    name = _clean(data.get("agent_name"), 40) or g.admin_email.split("@")[0]
    try:
        _sb("POST", "rpc/record_agent_heartbeat", body={"p_email": g.admin_email, "p_name": name})
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


@app.route("/api/admin/live/offline", methods=["POST"])
@require_staff
def admin_live_offline():
    try:
        _sb("POST", "rpc/record_agent_offline", body={"p_email": g.admin_email})
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


@app.route("/api/admin/live/poll", methods=["GET"])
@require_staff
def admin_live_poll():
    """Open requests, live chats, and every message newer than ?since=<last message id>."""
    since = request.args.get("since", 0, type=int)
    now = _now()
    try:
        chats = _sb("GET", "live_chats", params={
            "created_at": f"gte.{_iso(now - timedelta(hours=LIVE_MAX_AGE_HOURS))}",
            "or": f"(status.eq.live,and(status.eq.pending,created_at.gte.{_iso(now - timedelta(seconds=LIVE_REQUEST_TIMEOUT_SECONDS))}))",
            "select": "id,session_id,customer_name,last_message,status,agent_name,agent_email,created_at",
            "order": "created_at.asc",
            "limit": "100",
        }).json()

        messages = []
        if chats:
            ids = ",".join(c["id"] for c in chats)
            messages = _sb("GET", "live_messages", params={
                "chat_id": f"in.({ids})",
                "id": f"gt.{since}",
                "select": "id,chat_id,sender,text:content,created_at",
                "order": "id.asc",
                "limit": "500",
            }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"chats": chats, "messages": messages})


@app.route("/api/admin/live/chats/<chat_id>/accept", methods=["POST"])
@require_staff
def admin_live_accept(chat_id: str):
    cid = _uuid_arg(chat_id)
    if not cid:
        return jsonify({"error": "Invalid chat id"}), 400
    data = request.get_json(silent=True) or {}
    name = _clean(data.get("agent_name"), 40) or g.admin_email.split("@")[0]
    now = _now()

    try:
        # One conditional update: only the first agent to accept a pending request wins
        rows = _sb("PATCH", "live_chats", prefer="return=representation", params={
            "id": f"eq.{cid}",
            "status": "eq.pending",
            "created_at": f"gte.{_iso(now - timedelta(seconds=LIVE_REQUEST_TIMEOUT_SECONDS))}",
        }, body={
            "status": "live", "agent_name": name, "agent_email": g.admin_email, "accepted_at": _iso(now),
        }).json()
        if not rows:
            return jsonify({"error": "This request was already taken or has expired"}), 409
        msg = _add_live_message(cid, "system", f"{name} joined the chat")
    except Exception as e:
        return _db_failed(e)
    return jsonify({"chat": rows[0], "message": msg})


@app.route("/api/admin/live/chats/<chat_id>/messages", methods=["POST"])
@require_staff
def admin_live_send(chat_id: str):
    cid = _uuid_arg(chat_id)
    data = request.get_json(silent=True) or {}
    text = _clean(data.get("text"), MAX_LIVE_MESSAGE_CHARS)
    if not cid or not text:
        return jsonify({"error": "A valid chat and text are required"}), 400

    try:
        chat = _get_live_chat(cid)
        if not chat:
            return jsonify({"error": "Chat not found"}), 404
        if chat["status"] != "live":
            return jsonify({"error": "This chat is not live"}), 409
        if chat.get("agent_email") != g.admin_email:
            return jsonify({"error": "This chat belongs to another agent"}), 403
        msg = _add_live_message(cid, "agent", text)
    except Exception as e:
        return _db_failed(e)
    return jsonify({"message": msg})


@app.route("/api/admin/live/chats/<chat_id>/end", methods=["POST"])
@require_staff
def admin_live_end(chat_id: str):
    cid = _uuid_arg(chat_id)
    if not cid:
        return jsonify({"error": "Invalid chat id"}), 400

    try:
        rows = _sb("PATCH", "live_chats", prefer="return=representation", params={
            "id": f"eq.{cid}", "status": "eq.live", "agent_email": f"eq.{g.admin_email}",
        }, body={"status": "ended", "ended_at": _iso(_now())}).json()
        if not rows:
            return jsonify({"error": "No live chat of yours with that id"}), 404
        _add_live_message(cid, "system", f"{rows[0].get('agent_name') or 'The agent'} ended the chat")
    except Exception as e:
        return _db_failed(e)
    return jsonify({"status": "success"})


# ── Agent activity and live chat history (admin reports) ──────

def _range_args(default_days: int = 30):
    """Read ?start= and ?end= (YYYY-MM-DD, UTC). Returns (start, end) datetimes, or None if invalid."""
    today = _now().date()
    try:
        start_day = datetime.strptime(request.args["start"], "%Y-%m-%d").date() if "start" in request.args \
            else today - timedelta(days=default_days)
        end_day = datetime.strptime(request.args["end"], "%Y-%m-%d").date() if "end" in request.args else today
    except ValueError:
        return None
    return (datetime.combine(start_day, time.min, tzinfo=timezone.utc),
            datetime.combine(end_day, time.max, tzinfo=timezone.utc))


@app.route("/api/admin/agents/stats", methods=["GET"])
@require_admin
def admin_agent_stats():
    """Per agent: time online, sessions, days active, chats handled. Plus who is online right now."""
    rng = _range_args()
    if not rng:
        return jsonify({"error": "Dates must look like 2026-11-27"}), 400
    start, end = rng
    try:
        agents = _sb("POST", "rpc/agent_stats", body={"p_start": _iso(start), "p_end": _iso(end)}).json()
        presence = _sb("GET", "agent_presence", params={
            "last_seen": f"gte.{_iso(_now() - timedelta(seconds=AGENT_ONLINE_SECONDS))}",
            "select": "agent_email",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"agents": agents, "online_now": [p["agent_email"] for p in presence]})


@app.route("/api/admin/agents/sessions", methods=["GET"])
@require_admin
def admin_agent_sessions():
    """Each period an agent was online, newest first. Optional ?agent_email=."""
    rng = _range_args()
    if not rng:
        return jsonify({"error": "Dates must look like 2026-11-27"}), 400
    start, end = rng
    params = {
        "started_at": f"lte.{_iso(end)}",
        "or": f"(ended_at.gte.{_iso(start)},and(ended_at.is.null,last_seen.gte.{_iso(start)}))",
        "select": "id,agent_email,agent_name,started_at,last_seen,ended_at",
        "order": "started_at.desc",
        "limit": "300",
    }
    agent_email = _clean(request.args.get("agent_email"), 200).lower()
    if agent_email:
        params["agent_email"] = f"eq.{agent_email}"
    try:
        rows = _sb("GET", "agent_sessions", params=params).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"sessions": rows})


@app.route("/api/admin/live/history", methods=["GET"])
@require_admin
def admin_live_history():
    """Past live chats with the agent who took them. Optional ?agent_email= and ?status=attended|unanswered."""
    rng = _range_args()
    if not rng:
        return jsonify({"error": "Dates must look like 2026-11-27"}), 400
    start, end = rng
    params = {
        "and": f"(created_at.gte.{_iso(start)},created_at.lte.{_iso(end)})",
        "order": "created_at.desc",
        "limit": "300",
    }
    agent_email = _clean(request.args.get("agent_email"), 200).lower()
    if agent_email:
        params["agent_email"] = f"eq.{agent_email}"
    status = request.args.get("status", "")
    if status == "attended":
        params["accepted_at"] = "not.is.null"
    elif status == "unanswered":
        params["accepted_at"] = "is.null"
    try:
        rows = _sb("GET", "live_chat_summaries", params=params).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"chats": rows})


@app.route("/api/admin/live/chats/<chat_id>/transcript", methods=["GET"])
@require_admin
def admin_live_transcript(chat_id: str):
    cid = _uuid_arg(chat_id)
    if not cid:
        return jsonify({"error": "Invalid chat id"}), 400
    try:
        chats = _sb("GET", "live_chat_summaries", params={"id": f"eq.{cid}", "limit": "1"}).json()
        if not chats:
            return jsonify({"error": "Chat not found"}), 404
        messages = _sb("GET", "live_messages", params={
            "chat_id": f"eq.{cid}",
            "select": "id,sender,text:content,created_at",
            "order": "id.asc",
            "limit": "2000",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({"chat": chats[0], "messages": messages})


# ── Who am I, and managing the team (administrators only) ─────

EMAIL_RX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@app.route("/api/me", methods=["GET"])
@require_staff
def me():
    return jsonify({"email": g.admin_email, "role": g.role})


def _other_admin_exists(exclude_email: str) -> bool:
    """True if someone other than exclude_email would still be an active administrator."""
    if any(e != exclude_email for e in ADMIN_EMAILS):
        return True
    rows = _sb("GET", "staff", params={
        "role": "eq.admin", "active": "eq.true", "email": f"neq.{exclude_email}", "select": "email", "limit": "1",
    }).json()
    return bool(rows)


def _release_agent(email: str) -> None:
    """End the agent's live chats and take them offline (used when they are disabled or removed)."""
    try:
        rows = _sb("PATCH", "live_chats", prefer="return=representation",
                   params={"status": "eq.live", "agent_email": f"eq.{email}"},
                   body={"status": "ended", "ended_at": _iso(_now())}).json()
        for r in rows:
            _add_live_message(r["id"], "system", "The agent has left the chat")
        _sb("POST", "rpc/record_agent_offline", body={"p_email": email})
    except Exception:
        logging.exception("Could not release agent %s", email)


@app.route("/api/admin/staff", methods=["GET"])
@require_admin
def admin_staff_list():
    try:
        rows = _sb("GET", "staff", params={
            "select": "email,name,role,active,created_at,created_by", "order": "created_at.asc",
        }).json()
        presence = _sb("GET", "agent_presence", params={
            "last_seen": f"gte.{_iso(_now() - timedelta(seconds=AGENT_ONLINE_SECONDS))}", "select": "agent_email",
        }).json()
    except Exception as e:
        return _db_failed(e)
    return jsonify({
        "staff": rows,
        "owners": sorted(ADMIN_EMAILS),
        "online_now": [p["agent_email"] for p in presence],
        "me": g.admin_email,
    })


@app.route("/api/admin/staff", methods=["POST"])
@require_admin
def admin_staff_add():
    data = request.get_json(silent=True) or {}
    email = _clean(data.get("email"), 200).lower()
    name = _clean(data.get("name"), 100) or None
    role = _clean(data.get("role"), 10) or "agent"

    if not EMAIL_RX.match(email):
        return jsonify({"error": "Please enter a valid email address"}), 400
    if role not in ("agent", "admin"):
        return jsonify({"error": "Role must be agent or admin"}), 400
    if email in ADMIN_EMAILS:
        return jsonify({"error": "That person is already an owner"}), 409

    try:
        row = _sb("POST", "staff", prefer="return=representation", body={
            "email": email, "name": name, "role": role, "created_by": g.admin_email,
        }).json()[0]
    except http_requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 409:
            return jsonify({"error": "That email is already on the team"}), 409
        return _db_failed(e)
    except Exception as e:
        return _db_failed(e)
    _role_cache.pop(email, None)
    return jsonify({"staff": row})


@app.route("/api/admin/staff/<email>", methods=["PATCH"])
@require_admin
def admin_staff_update(email: str):
    email = _clean(email, 200).lower()
    data = request.get_json(silent=True) or {}

    updates = {}
    if "name" in data:
        updates["name"] = _clean(data.get("name"), 100) or None
    if "role" in data:
        if data.get("role") not in ("agent", "admin"):
            return jsonify({"error": "Role must be agent or admin"}), 400
        updates["role"] = data["role"]
    if "active" in data:
        updates["active"] = bool(data["active"])
    if not updates:
        return jsonify({"error": "Nothing to change"}), 400
    if email in ADMIN_EMAILS:
        return jsonify({"error": "Owners are managed in the server settings"}), 400

    try:
        rows = _sb("GET", "staff", params={"email": f"eq.{email}", "select": "role,active", "limit": "1"}).json()
        if not rows:
            return jsonify({"error": "Team member not found"}), 404
        current = rows[0]

        losing_admin = current["role"] == "admin" and current["active"] and (
            updates.get("active") is False or updates.get("role") == "agent")
        if losing_admin:
            if email == g.admin_email:
                return jsonify({"error": "You can't remove your own administrator access"}), 400
            if not _other_admin_exists(email):
                return jsonify({"error": "There must be at least one administrator"}), 400

        row = _sb("PATCH", "staff", prefer="return=representation",
                  params={"email": f"eq.{email}"}, body=updates).json()[0]
    except Exception as e:
        return _db_failed(e)

    _role_cache.pop(email, None)
    if updates.get("active") is False or updates.get("role") == "agent":
        _role_cache.pop(email, None)
    if updates.get("active") is False:
        _release_agent(email)
    return jsonify({"staff": row})


@app.route("/api/admin/staff/<email>", methods=["DELETE"])
@require_admin
def admin_staff_remove(email: str):
    email = _clean(email, 200).lower()
    if email in ADMIN_EMAILS:
        return jsonify({"error": "Owners are managed in the server settings"}), 400
    if email == g.admin_email:
        return jsonify({"error": "You can't remove yourself"}), 400

    try:
        rows = _sb("GET", "staff", params={"email": f"eq.{email}", "select": "role,active", "limit": "1"}).json()
        if not rows:
            return jsonify({"error": "Team member not found"}), 404
        if rows[0]["role"] == "admin" and rows[0]["active"] and not _other_admin_exists(email):
            return jsonify({"error": "There must be at least one administrator"}), 400
        _sb("DELETE", "staff", prefer="return=minimal", params={"email": f"eq.{email}"})
    except Exception as e:
        return _db_failed(e)

    _role_cache.pop(email, None)
    _release_agent(email)
    return jsonify({"status": "success"})


# ===============================
# LOCAL DEV ONLY
# ===============================

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=8000)
