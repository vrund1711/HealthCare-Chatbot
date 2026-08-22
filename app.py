import os
import re
import base64
import json
import uuid
import hashlib
import hmac
import threading
from datetime import datetime, timedelta
from flask import Flask, render_template, request, session, jsonify, redirect, url_for
from groq import Groq
from pymongo import MongoClient, ASCENDING
from pymongo.errors import DuplicateKeyError
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import PyPDF2
import io
import docx
import csv
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

# Secret key (from .env)
app.secret_key = os.getenv("FLASK_SECRET_KEY")
if not app.secret_key:
    raise ValueError("FLASK_SECRET_KEY not found in environment variables")

# Upload settings
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
# Keep session across browser close/reopen (30 days)
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Groq API key (from .env)
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
MONGODB_URI = (os.getenv("MONGODB_URI") or "").strip()
MONGODB_DB_NAME = (os.getenv("MONGODB_DB_NAME") or "healthcare_chatbot").strip()
MONGODB_USERS_COLLECTION = (os.getenv("MONGODB_USERS_COLLECTION") or "login").strip()
MONGODB_CHAT_COLLECTION = (os.getenv("MONGODB_CHAT_COLLECTION") or "chat_history").strip()

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)


def _warmup_rag():
    """Build/load the static WHO FAISS index in the background so the first chat is faster."""
    try:
        from rag.pipeline import get_rag_pipeline

        status = get_rag_pipeline(client).warmup()
        print(f"[rag] warmup complete: {status}")
    except Exception as exc:
        print(f"[rag] warmup skipped (chat still works without retrieval): {exc}")


threading.Thread(target=_warmup_rag, daemon=True, name="rag-warmup").start()

DATA_FOLDER = "data"
CHAT_HISTORY_FILE = os.path.join(DATA_FOLDER, "chat_history.json")
USERS_FILE = os.path.join(DATA_FOLDER, "users.json")
mongo_client = None
db = None
users_collection = None
chat_history_collection = None
STORAGE_BACKEND = "json"

EMERGENCY_KEYWORDS = [
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "fainting",
    "unconscious",
    "seizure",
    "stroke",
    "severe bleeding",
    "blood in vomit",
    "suicidal",
]

TRACKED_SYMPTOMS = [
    "fever",
    "cough",
    "cold",
    "headache",
    "sore throat",
    "vomiting",
    "diarrhea",
    "fatigue",
    "dizziness",
    "chest pain",
    "stomach pain",
    "body pain",
]

SUPPORTED_LANGUAGES = {"english", "gujarati", "hindi"}
LANGUAGE_ALIASES = {
    "en": "english",
    "en-us": "english",
    "en-in": "english",
    "english": "english",
    "gu": "gujarati",
    "gu-in": "gujarati",
    "gujarati": "gujarati",
    "hi": "hindi",
    "hi-in": "hindi",
    "hindi": "hindi",
}
MOJIBAKE_HINTS = ("\u00c3", "\u00c2", "\u00e2", "\u00e0\u00a4", "\u00e0\u00aa")

os.makedirs(DATA_FOLDER, exist_ok=True)


def _static_asset_version(filename):
    static_root = app.static_folder or "static"
    asset_path = os.path.join(static_root, filename)
    try:
        return int(os.path.getmtime(asset_path))
    except OSError:
        return int(datetime.utcnow().timestamp())


@app.context_processor
def inject_static_asset():
    def static_asset(filename):
        return url_for("static", filename=filename, v=_static_asset_version(filename))
    return {"static_asset": static_asset}


def _iso_now():
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ensure_json_file(path):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump([], file)


def _read_json_list(path):
    _ensure_json_file(path)
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
            if isinstance(data, list):
                return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def _uses_placeholder_mongo_uri(uri):
    marker_tokens = ["<username>", "<password>", "<cluster-url>", "<dbname>"]
    lowered = (uri or "").lower()
    return any(token in lowered for token in marker_tokens)


def _migrate_json_to_mongo():
    """One-time migration from local JSON files to MongoDB when collections are empty."""
    if users_collection is None or chat_history_collection is None:
        return
    if users_collection.estimated_document_count() == 0:
        users = _read_json_list(USERS_FILE)
        if users:
            users_collection.insert_many(users, ordered=False)
    if chat_history_collection.estimated_document_count() == 0:
        history = _read_json_list(CHAT_HISTORY_FILE)
        if history:
            chat_history_collection.insert_many(history, ordered=False)


def _init_storage():
    global STORAGE_BACKEND, mongo_client, db, users_collection, chat_history_collection
    if not MONGODB_URI or _uses_placeholder_mongo_uri(MONGODB_URI):
        STORAGE_BACKEND = "json"
        return

    try:
        mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
        mongo_client.admin.command("ping")
        db = mongo_client[MONGODB_DB_NAME]
        if MONGODB_USERS_COLLECTION not in db.list_collection_names():
            db.create_collection(MONGODB_USERS_COLLECTION)
        if MONGODB_CHAT_COLLECTION not in db.list_collection_names():
            db.create_collection(MONGODB_CHAT_COLLECTION)

        users_collection = db[MONGODB_USERS_COLLECTION]
        chat_history_collection = db[MONGODB_CHAT_COLLECTION]

        users_collection.create_index([("email", ASCENDING)], unique=True)
        chat_history_collection.create_index(
            [("user_id", ASCENDING), ("created_at", ASCENDING)]
        )
        chat_history_collection.create_index(
            [("conversation_id", ASCENDING), ("created_at", ASCENDING)]
        )
        _migrate_json_to_mongo()
        STORAGE_BACKEND = "mongo"
    except Exception as exc:
        STORAGE_BACKEND = "json"
        mongo_client = None
        db = None
        users_collection = None
        chat_history_collection = None
        print(f"[storage] MongoDB unavailable, using local JSON storage: {exc}")


def _load_users():
    if users_collection is not None:
        return list(users_collection.find({}, {"_id": 0}))
    return _read_json_list(USERS_FILE)


def _save_users(users):
    if users_collection is not None:
        users_collection.delete_many({})
        if users:
            users_collection.insert_many(users, ordered=False)
        return
    with open(USERS_FILE, "w", encoding="utf-8") as file:
        json.dump(users or [], file, ensure_ascii=False, indent=2)


def _find_user_by_email(email):
    normalized = (email or "").strip().lower()
    if users_collection is not None:
        user = users_collection.find_one({"email": normalized}, {"_id": 0})
        if user:
            return user
        # Fallback for legacy/case-variant records in MongoDB.
        for row in users_collection.find({}, {"_id": 0, "email": 1}):
            if (row.get("email") or "").strip().lower() == normalized:
                return users_collection.find_one({"email": row.get("email")}, {"_id": 0})
        # Fallback to local JSON (legacy users), then auto-sync to Mongo.
        for row in _read_json_list(USERS_FILE):
            if (row.get("email") or "").strip().lower() == normalized:
                try:
                    users_collection.update_one(
                        {"email": row.get("email")},
                        {"$setOnInsert": row},
                        upsert=True,
                    )
                except Exception:
                    pass
                return row
    users = _load_users()
    for user in users:
        if (user.get("email") or "").strip().lower() == normalized:
            return user
    return None


def _insert_user(user):
    if users_collection is not None:
        users_collection.insert_one(user)
        return
    users = _load_users()
    if any((row.get("email") or "").strip().lower() == user["email"] for row in users):
        raise DuplicateKeyError("Email already exists")
    users.append(user)
    _save_users(users)


def _upgrade_legacy_password(user_id, password_hash):
    if users_collection is not None:
        users_collection.update_one(
            {"id": user_id},
            {
                "$set": {"password_hash": password_hash},
                "$unset": {"password": ""},
            },
        )
        return
    users = _load_users()
    for row in users:
        if row.get("id") == user_id:
            row["password_hash"] = password_hash
            row.pop("password", None)
            break
    _save_users(users)


def _password_matches(user, password):
    """Support both hashed and legacy plain-text passwords."""
    pwd = password or ""
    pwd_stripped = pwd.strip()
    candidates = [pwd]
    if pwd_stripped != pwd:
        candidates.append(pwd_stripped)

    stored_hash = user.get("password_hash") or ""
    if stored_hash:
        for candidate in candidates:
            try:
                if check_password_hash(stored_hash, candidate):
                    return True, candidate
            except (ValueError, TypeError):
                # Fallback verifier for Werkzeug-style scrypt hashes.
                if _check_scrypt_hash(stored_hash, candidate):
                    return True, candidate
                break

    legacy_password = user.get("password")
    if isinstance(legacy_password, str):
        for candidate in candidates:
            if legacy_password == candidate:
                return True, candidate

    return False, None


def _check_scrypt_hash(stored_hash, password):
    """
    Verify Werkzeug-style scrypt hashes:
    scrypt:n:r:p$salt$hex_digest
    """
    try:
        method, salt, expected = stored_hash.split("$", 2)
        if not method.startswith("scrypt:"):
            return False
        parts = method.split(":")
        if len(parts) != 4:
            return False
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt.encode("utf-8"),
            n=n,
            r=r,
            p=p,
        ).hex()
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def _load_chat_history():
    if chat_history_collection is not None:
        return list(chat_history_collection.find({}, {"_id": 0}))
    return _read_json_list(CHAT_HISTORY_FILE)


def _save_chat_history(records):
    if chat_history_collection is not None:
        chat_history_collection.delete_many({})
        if records:
            chat_history_collection.insert_many(records, ordered=False)
        return
    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(records or [], file, ensure_ascii=False, indent=2)


def _insert_chat_record(record):
    if chat_history_collection is not None:
        chat_history_collection.insert_one(record)
        return
    history = _load_chat_history()
    history.append(record)
    _save_chat_history(history)


def _get_user_chat_records(user_id):
    if chat_history_collection is not None:
        return list(chat_history_collection.find({"user_id": user_id}, {"_id": 0}))
    history = _load_chat_history()
    return [row for row in history if row.get("user_id") == user_id]


def _health_status():
    if mongo_client is not None:
        mongo_client.admin.command("ping")
        return "mongo"
    return "json"


def _count_users():
    if users_collection is not None:
        return users_collection.estimated_document_count()
    return len(_load_users())


def _count_chat_messages():
    if chat_history_collection is not None:
        return chat_history_collection.estimated_document_count()
    return len(_load_chat_history())


_init_storage()


def _strip_html(text):
    return re.sub(r"<[^>]+>", " ", text or "").strip()


def _normalize_language(language, default=None):
    raw = (language or "").strip().lower()
    if not raw:
        return default
    return LANGUAGE_ALIASES.get(raw, default)


def _repair_mojibake(text):
    """Repair common UTF-8->latin1/cp1252 mojibake sequences."""
    if not isinstance(text, str) or not text:
        return text

    if not any(token in text for token in MOJIBAKE_HINTS):
        return text

    candidates = [text]
    for src in ("latin-1", "cp1252"):
        try:
            candidates.append(text.encode(src).decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    def _score(value):
        # Lower is better: fewer mojibake hints generally means cleaner text.
        return sum(value.count(token) for token in MOJIBAKE_HINTS)

    return min(candidates, key=_score)


def _repair_mojibake_deep(value):
    if isinstance(value, str):
        return _repair_mojibake(value)
    if isinstance(value, list):
        return [_repair_mojibake_deep(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_repair_mojibake_deep(item) for item in value)
    if isinstance(value, dict):
        return {
            _repair_mojibake_deep(k): _repair_mojibake_deep(v)
            for k, v in value.items()
        }
    return value


def _init_session_defaults():
    defaults = {
        "messages": [],
        "language": None,
        "gender": None,
        "age": None,
        "questionnaire_active": False,
        "questionnaire_index": 0,
        "questionnaire_answers": {},
    }
    for key, value in defaults.items():
        if key not in session:
            session[key] = value
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    if "conversation_id" not in session:
        session["conversation_id"] = str(uuid.uuid4())
    if "user_id" not in session:
        session["user_id"] = None
    if "user_name" not in session:
        session["user_name"] = None
    if "user_email" not in session:
        session["user_email"] = None
    if "has_seen_dashboard" not in session:
        session["has_seen_dashboard"] = False

    # Permanent migration for older sessions:
    # force free-chat mode and a valid default language.
    normalized_language = _normalize_language(session.get("language"), "english")
    if session.get("language") != normalized_language:
        session["language"] = normalized_language
        session.modified = True
    if session.get("questionnaire_active"):
        session["questionnaire_active"] = False
        session["questionnaire_index"] = 0
        session["questionnaire_answers"] = {}
        session.modified = True


def _is_logged_in():
    return bool(session.get("user_id"))


def _log_message(role, content, message_type="chat"):
    _init_session_defaults()
    content = _repair_mojibake(content)
    timestamp = _iso_now()
    message = {
        "role": role,
        "content": content,
        "created_at": timestamp,
        "message_type": message_type,
    }
    session["messages"].append(message)
    session.modified = True

    _insert_chat_record({
        "user_id": session.get("user_id"),
        "user_name": session.get("user_name"),
        "user_email": session.get("user_email"),
        "session_id": session["session_id"],
        "conversation_id": session["conversation_id"],
        "role": role,
        "content": content,
        "content_text": _strip_html(content),
        "language": session.get("language"),
        "gender": session.get("gender"),
        "age": session.get("age"),
        "message_type": message_type,
        "created_at": timestamp,
    })


def _start_new_conversation():
    session["conversation_id"] = str(uuid.uuid4())
    session["messages"] = []
    session["questionnaire_active"] = False
    session["questionnaire_index"] = 0
    session["questionnaire_answers"] = {}
    session.modified = True


def _keyword_count(text, keywords):
    lowered = (text or "").lower()
    return sum(1 for word in keywords if word in lowered)

def _questionnaire(language: str):
    """Return ordered symptom questions by language."""
    language = _normalize_language(language, "english")
    if language == "gujarati":
        return [
            ("main_symptom", "તમારી મુખ્ય તકલીફ/લક્ષણ શું છે? (ઉદાહરણ: તાવ, ખાંસી, માથાનો દુખાવો)"),
            ("duration", "આ લક્ષણો કેટલા દિવસથી છે?"),
            ("severity", "લક્ષણ કેટલું ગંભીર છે? (હળવું/મધ્યમ/ઘણું)"),
            ("other_symptoms", "બીજા કોઈ લક્ષણો છે? (જેમ કે શરદી, ગળામાં દુખાવો, ઉલ્ટી, ડાયરિયા)"),
            ("medical_conditions", "શું તમને કોઈ જૂની બીમારી છે? (જેમ કે ડાયાબિટીસ, બ્લડ પ્રેશર)"),
        ]
    if language == "hindi":
        return [
            ("main_symptom", "आपकी मुख्य समस्या/लक्षण क्या है? (उदा: बुखार, खांसी, सिरदर्द)"),
            ("duration", "ये लक्षण कितने दिनों से हैं?"),
            ("severity", "लक्षण कितना गंभीर है? (हल्का/मध्यम/ज़्यादा)"),
            ("other_symptoms", "कोई अन्य लक्षण हैं? (जैसे जुकाम, गले में दर्द, उल्टी, दस्त)"),
            ("medical_conditions", "क्या आपको कोई पुरानी बीमारी है? (जैसे डायबिटीज, ब्लड प्रेशर)"),
        ]
    # english
    return [
        ("main_symptom", "What is your main symptom/concern? (e.g., fever, cough, headache)"),
        ("duration", "How many days have you had these symptoms?"),
        ("severity", "How severe is it? (mild / moderate / severe)"),
        ("other_symptoms", "Any other symptoms? (e.g., cold, sore throat, vomiting, diarrhea)"),
        ("medical_conditions", "Do you have any chronic conditions? (e.g., diabetes, blood pressure)"),
    ]
def _rag_sources_html(sources, language="english"):
    """Citation strip: answers come from a pre-loaded WHO corpus, not user uploads."""
    if not sources:
        return ""
    labels = {
        "english": "Grounded in pre-loaded WHO corpus (not a user-uploaded document)",
        "hindi": "पूर्व-लोडेड WHO दस्तावेज़ संग्रह पर आधारित (यूज़र-अपलोड नहीं)",
        "gujarati": "પ્રી-લોડેડ WHO દસ્તાવેજ સંગ્રહ પર આધારિત (યુઝર-અપલોડ નહીં)",
    }
    chips = []
    for src in sources[:5]:
        title = src.get("title") or "WHO"
        section = src.get("section") or ""
        label = title if not section else f"{title} — {section}"
        chips.append(f'<span class="source-chip">{label}</span>')
    return (
        f'<div class="rag-sources">'
        f'<span class="rag-label">{labels.get(language, labels["english"])}</span>'
        f'<div class="source-chips">{"".join(chips)}</div></div>'
    )


_STAR_GLYPHS = re.compile(r"[*\u2217\uFF0A\u2731\u204E\u2605\u2606\u2726\u066D\u2732]+")


def _strip_markdown_stars(text):
    """Convert markdown emphasis to HTML, then delete leftover star glyphs."""
    text = text or ""
    for marker in ("∗", "＊", "✱", "⁎", "★", "☆", "✦"):
        text = text.replace(marker, "*")
    text = re.sub(r"\*\*\s*(.+?)\s*\*\*", r"<strong>\1</strong>", text, flags=re.DOTALL)
    text = re.sub(r"__\s*(.+?)\s*__", r"<strong>\1</strong>", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\w)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\w)", r"<em>\1</em>", text)
    return _STAR_GLYPHS.sub("", text)


def format_response(response, language="english", sources=None):
    """Turn model markdown into HTML and strip leftover markdown stars."""
    response = _repair_mojibake(response or "")
    language = _normalize_language(language, "english")

    response = re.sub(r"<Thinking>.*?</Thinking>", "", response, flags=re.DOTALL)
    response = re.sub(
        r"^.*?(Alright|Okay|Let's|First|Looking|Now|So|Wait|I'll|I need to).*$\n?",
        "",
        response,
        flags=re.MULTILINE,
    )
    response = response.replace("\r\n", "\n").replace("\r", "\n")
    response = re.sub(r"\n{3,}", "\n\n", response)

    # Markdown # headings
    response = re.sub(r"^#{3}\s*(.+?)\s*$", r"<h3>\1</h3>", response, flags=re.MULTILINE)
    response = re.sub(r"^#{2}\s*(.+?)\s*$", r"<h2>\1</h2>", response, flags=re.MULTILINE)
    response = re.sub(r"^#\s*(.+?)\s*$", r"<h3>\1</h3>", response, flags=re.MULTILINE)

    # Standalone starred headings: **Symptoms** or *Care**
    response = re.sub(
        r"^\s*\*{1,3}\s*([^*\n][^\n]*?)\s*\*{1,3}\s*$",
        r"<h3>\1</h3>",
        response,
        flags=re.MULTILINE,
    )

    # Bullets and numbered lists (before stripping remaining *)
    response = re.sub(r"(?m)^\s*(?:\*|-|•)\s+", "<li>", response)
    response = re.sub(r"(?m)^\s*(\d+)\.\s+", r"<li><strong>\1.</strong> ", response)
    response = re.sub(r"<li>(.*?)(?=\n<li>|\n<h[1-3]>|\n*$)", r"<li>\1</li>", response, flags=re.DOTALL)
    if "<li>" in response:
        response = re.sub(r"(?:<li>.*?</li>\s*)+", lambda m: f"<ul>{m.group(0)}</ul>", response, flags=re.DOTALL)

    response = _strip_markdown_stars(response)

    blocks = []
    for chunk in re.split(r"\n{2,}", response.strip()):
        piece = chunk.strip()
        if not piece:
            continue
        if re.match(r"^<(h[1-3]|ul|ol|div|p)\b", piece, flags=re.IGNORECASE):
            blocks.append(piece.replace("\n", " "))
        else:
            blocks.append(f"<p>{piece.replace(chr(10), '<br>')}</p>")
    response = "".join(blocks) if blocks else response.strip()

    response = (
        f'<div class="formatted-response">{response}'
        f"{_rag_sources_html(sources, language)}</div>"
    )
    response = _STAR_GLYPHS.sub("", response)
    return _repair_mojibake(response)


def _user_context_for_prompt():
    """Build a short user context string (gender, age) for personalizing advice."""
    parts = []
    gender = session.get("gender")
    age = session.get("age")
    if gender:
        parts.append(f"Gender: {gender}")
    if age:
        parts.append(f"Age: {age} years")
    if not parts:
        return ""
    return "User profile: " + ", ".join(parts) + ".\n\n"


def get_disease_prediction(symptoms, language="english", is_lab_report=False, report_text=""):
    language = _normalize_language(language, "english")
    symptoms = _repair_mojibake(symptoms or "")
    messages = session.get("messages", [])
    model_messages = [
        {"role": msg.get("role"), "content": msg.get("content")}
        for msg in messages
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]
    user_context = _user_context_for_prompt()

    try:
        from rag.pipeline import get_rag_pipeline

        result = get_rag_pipeline(client).answer(
            user_query=symptoms,
            language=language,
            user_context=user_context,
            is_lab_report=is_lab_report,
            report_text=report_text or (symptoms if is_lab_report else ""),
            conversation_messages=model_messages,
        )
        formatted_rag = format_response(result.text, language, sources=result.sources)
        return _repair_mojibake(formatted_rag)
    except Exception as exc:
        print(f"[rag] falling back to ungrounded generation: {exc}")

    if language == "hindi":
        if is_lab_report:
            system_prompt = (
                "You are a healthcare assistant for lab-report analysis. "
                "Reply strictly in Hindi. Explain findings, possible deficiencies, "
                "normal vs current values, food guidance, and lifestyle tips. "
                "Do not recommend medicines."
            )
        else:
            system_prompt = (
                "You are a healthcare assistant. Reply strictly in Hindi. "
                "Use sections: Symptoms, Causes, Care, and When to see a doctor. "
                "Do not recommend medicines."
            )
    elif language == "gujarati":
        if is_lab_report:
            system_prompt = (
                "You are a healthcare assistant for lab-report analysis. "
                "Reply strictly in Gujarati. Explain findings, possible deficiencies, "
                "normal vs current values, food guidance, and lifestyle tips. "
                "Do not recommend medicines."
            )
        else:
            system_prompt = (
                "You are a healthcare assistant. Reply strictly in Gujarati. "
                "Use sections: Symptoms, Causes, Care, and When to see a doctor. "
                "Do not recommend medicines."
            )
    else:
        if is_lab_report:
            system_prompt = """You are a healthcare assistant specialized in laboratory report analysis.
Respond in English.
Explain deficiencies with clear sections: findings, normal range vs current value,
dietary suggestions, and lifestyle changes.
Do not provide medicine recommendations or diagnoses."""
        else:
            system_prompt = """You are a healthcare assistant.
Respond only to health-related queries in English.
Use clear sections (Symptoms, Causes, Care, When to see a doctor).
Do not provide medicine recommendations or diagnoses.
If unrelated to health, politely decline."""

    system_prompt = _repair_mojibake(user_context + system_prompt)
    from rag.llm import groq_chat

    chat_completion = groq_chat(
        client,
        messages=[{"role": "system", "content": system_prompt}] + model_messages + [
            {"role": "user", "content": symptoms}
        ],
    )

    response = chat_completion.choices[0].message.content
    formatted_response = format_response(response, language)
    return _repair_mojibake(formatted_response)


# Personalized Health Advice Functions
def get_personalized_health_advice(language="english"):
    """Generate personalized health advice based on user's age and gender."""
    language = _normalize_language(language, "english")
    gender = session.get("gender")
    age = session.get("age")

    if not age:
        if language == "gujarati":
            return "Please add your age in profile settings to get personalized advice. (Gujarati mode)"
        if language == "hindi":
            return "Please add your age in profile settings to get personalized advice. (Hindi mode)"
        return "I need your age to provide personalized advice. Please add it in profile settings."

    profile_info = f"Gender: {gender}, Age: {age} years"
    rag_query = (
        f"Give WHO-based preventive health and lifestyle advice for a "
        f"{age}-year-old {gender or 'adult'}. Cover diet, physical activity, "
        f"tobacco, alcohol, screening, and warning signs."
    )
    try:
        from rag.pipeline import get_rag_pipeline

        result = get_rag_pipeline(client).answer(
            user_query=rag_query,
            language=language,
            user_context=f"User profile: {profile_info}\n",
        )
        return _repair_mojibake(
            format_response(result.text, language, sources=result.sources)
        )
    except Exception as exc:
        print(f"[rag] personalized advice falling back: {exc}")

    if language == "hindi":
        system_prompt = f"""You are an experienced health advisor.
User profile: {profile_info}
Reply in Hindi only with practical, sectioned advice:
1) Key tips
2) Prevention
3) Lifestyle
4) Recommended screenings
5) Warning signs
Do not recommend medicines."""
    elif language == "gujarati":
        system_prompt = f"""You are an experienced health advisor.
User profile: {profile_info}
Reply in Gujarati only with practical, sectioned advice:
1) Key tips
2) Prevention
3) Lifestyle
4) Recommended screenings
5) Warning signs
Do not recommend medicines."""
    else:
        system_prompt = f"""You are an experienced healthcare advisor.
User profile: {profile_info}
Provide practical personalized advice in sections:
1) Key health tips
2) Prevention
3) Lifestyle
4) Recommended screenings
5) Warning signs
Do not recommend medicines."""

    system_prompt = _repair_mojibake(system_prompt)
    from rag.llm import groq_chat

    chat_completion = groq_chat(
        client,
        messages=[{"role": "system", "content": system_prompt}],
    )

    response = chat_completion.choices[0].message.content
    formatted_response = format_response(response, language)
    return _repair_mojibake(formatted_response)


def read_pdf(file_path):
    """Read content from PDF file"""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF: {str(e)}")
        return None


def read_docx(file_path):
    """Read content from DOCX file"""
    try:
        doc = docx.Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        print(f"Error reading DOCX: {str(e)}")
        return None


def read_txt(file_path):
    """Read content from TXT file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
        except Exception as e:
            print(f"Error reading TXT: {str(e)}")
            return None


def read_csv(file_path):
    """Read content from CSV file"""
    try:
        text = []
        with open(file_path, 'r', encoding='utf-8') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                text.append(", ".join(row))
        return "\n".join(text)
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='latin-1') as file:
                csv_reader = csv.reader(file)
                text = []
                for row in csv_reader:
                    text.append(", ".join(row))
                return "\n".join(text)
        except Exception as e:
            print(f"Error reading CSV: {str(e)}")
            return None


def process_lab_report(file_path, language="english"):
    """Process uploaded lab report file"""
    language = _normalize_language(language, "english")
    file_ext = os.path.splitext(file_path)[1].lower()

    if file_ext == '.pdf':
        report_content = read_pdf(file_path)
    elif file_ext in ['.doc', '.docx']:
        report_content = read_docx(file_path)
    elif file_ext == '.txt':
        report_content = read_txt(file_path)
    elif file_ext == '.csv':
        report_content = read_csv(file_path)
    else:
        return "Unsupported file format. Please upload PDF, DOC, DOCX, TXT, or CSV files."

    if report_content is None:
        return "Error reading file. Please ensure the file is not corrupted and try again."

    if language == "english":
        prompt = (
            "This is a laboratory report. Please analyze deficiencies, explain them, "
            f"and suggest diet improvements:\n\n{report_content}"
        )
    elif language == "gujarati":
        prompt = (
            "Aa laboratory report chhe. Krupaya khamio nu vishleshan karo, samjavo, "
            f"ane aahar sambandhit salah aapo. Reply in Gujarati.\n\n{report_content}"
        )
    else:
        prompt = (
            "Yeh laboratory report hai. Kripya kami ka vishleshan karein, samjhayen, "
            f"aur aahar sambandhit salah dein. Reply in Hindi.\n\n{report_content}"
        )

    return get_disease_prediction(
        _repair_mojibake(prompt),
        language,
        is_lab_report=True,
        report_text=report_content,
    )

@app.before_request
def initialize_session():
    _init_session_defaults()
    public_endpoints = {"root", "auth_page", "login", "signup", "set_site_language", "static", "api_health_db", "api_health_full"}
    if request.endpoint in public_endpoints:
        return None
    if not _is_logged_in():
        if request.path.startswith("/api") or request.method != "GET":
            return jsonify({"success": False, "error": "Please login first"}), 401
        return redirect("/auth")
    return None


@app.after_request
def disable_browser_cache(response):
    """Prevent stale cached pages during development."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/", methods=["GET"])
def root():
    """Always open auth first on base URL."""
    return redirect("/auth")


@app.route("/auth", methods=["GET"])
def auth_page():
    return render_template("auth.html", language=session.get("language"))


@app.route("/experience", methods=["GET"])
def experience():
    """Post-login 3D onboarding journey page."""
    if not _is_logged_in():
        return redirect("/auth")
    return render_template("experience.html", language=session.get("language"), user_name=session.get("user_name"))


@app.route("/set_site_language", methods=["POST"])
def set_site_language():
    """Set site-wide language at startup (before auth)."""
    data = request.json or {}
    language = _normalize_language(data.get("language"))
    if language not in SUPPORTED_LANGUAGES:
        return jsonify({"success": False, "error": "Invalid language selection"}), 400
    session["language"] = language
    session.permanent = True
    return jsonify({"success": True, "language": language})


@app.route("/api/health/db", methods=["GET"])
def api_health_db():
    """App-facing storage health check."""
    try:
        backend = _health_status()
        return jsonify({
            "success": True,
            "service": "healthcare-chatbot-api",
            "database": MONGODB_DB_NAME if backend == "mongo" else "local_json",
            "status": "ok",
            "backend": backend,
            "timestamp": _iso_now(),
        }), 200
    except Exception as exc:
        return jsonify({
            "success": False,
            "service": "healthcare-chatbot-api",
            "database": MONGODB_DB_NAME,
            "status": "error",
            "error": str(exc),
            "timestamp": _iso_now(),
        }), 503


@app.route("/api/health/full", methods=["GET"])
def api_health_full():
    """App-facing health + lightweight metrics."""
    try:
        backend = _health_status()
        users_count = _count_users()
        chats_count = _count_chat_messages()
        rag_status = {"ready": False, "corpus": "who_static_preloaded"}
        try:
            from rag.pipeline import get_rag_pipeline

            rag_status = get_rag_pipeline(client).status()
        except Exception as rag_exc:
            rag_status["error"] = str(rag_exc)
        return jsonify({
            "success": True,
            "service": "healthcare-chatbot-api",
            "database": MONGODB_DB_NAME if backend == "mongo" else "local_json",
            "status": "ok",
            "backend": backend,
            "rag": rag_status,
            "metrics": {
                "users_count": users_count,
                "chat_messages_count": chats_count,
            },
            "timestamp": _iso_now(),
        }), 200
    except Exception as exc:
        return jsonify({
            "success": False,
            "service": "healthcare-chatbot-api",
            "database": MONGODB_DB_NAME,
            "status": "error",
            "error": str(exc),
            "timestamp": _iso_now(),
        }), 503


@app.route("/signup", methods=["POST"])
def signup():
    data = request.json or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if len(name) < 2:
        return jsonify({"success": False, "error": "Name must be at least 2 characters"}), 400
    if "@" not in email or "." not in email:
        return jsonify({"success": False, "error": "Enter a valid email"}), 400
    if len(password) < 6:
        return jsonify({"success": False, "error": "Password must be at least 6 characters"}), 400
    if _find_user_by_email(email):
        return jsonify({"success": False, "error": "Email already exists"}), 400

    user = {
        "id": str(uuid.uuid4()),
        "name": name,
        "email": email,
        "password_hash": generate_password_hash(password),
        "created_at": _iso_now(),
    }
    try:
        _insert_user(user)
    except DuplicateKeyError:
        return jsonify({"success": False, "error": "Email already exists"}), 400

    session["user_id"] = user["id"]
    session["user_name"] = user["name"]
    session["user_email"] = user["email"]
    session["has_seen_dashboard"] = False
    session.permanent = True
    _start_new_conversation()
    return jsonify({"success": True, "redirect": "/experience"})


@app.route("/login", methods=["POST"])
def login():
    data = request.json or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    user = _find_user_by_email(email)
    ok, matched_password = _password_matches(user or {}, password)
    if not user or not ok:
        return jsonify({"success": False, "error": "Invalid email or password"}), 401

    # Upgrade legacy plain-text password records to secure hashes on successful login.
    if user.get("password") is not None and not user.get("password_hash"):
        _upgrade_legacy_password(
            user.get("id"),
            generate_password_hash(matched_password or password),
        )

    session["user_id"] = user["id"]
    session["user_name"] = user["name"]
    session["user_email"] = user["email"]
    session["has_seen_dashboard"] = False
    session.permanent = True
    _start_new_conversation()
    session["language"] = _normalize_language(session.get("language"), "english")
    return jsonify({"success": True, "redirect": "/experience"})


@app.route("/logout", methods=["GET"])
def logout():
    session.clear()
    return redirect("/auth")


@app.route("/chat", methods=["GET"])
def home():
    """ Renders the chat page. """
    if not _is_logged_in():
        return redirect("/auth")
    conversation_id = (request.args.get("conversation_id") or "").strip()
    if conversation_id:
        current_user = session.get("user_id")
        user_records = _get_user_chat_records(current_user)
        selected = [
            row for row in user_records
            if row.get("conversation_id") == conversation_id
        ]
        if selected:
            selected.sort(key=lambda row: row.get("created_at", ""))
            session["conversation_id"] = conversation_id
            session["messages"] = [
                {
                    "role": row.get("role"),
                    "content": row.get("content"),
                    "created_at": row.get("created_at"),
                    "message_type": row.get("message_type", "chat"),
                }
                for row in selected
            ]
            session.modified = True
    if not session.get("has_seen_dashboard"):
        session["has_seen_dashboard"] = True
        session.modified = True
    return render_template("chat.html", messages=session["messages"], language=session.get("language"), gender=session.get("gender"), age=session.get("age"))


@app.route("/dashboard", methods=["GET"])
def dashboard():
    """Render dashboard with full chat history and healthcare insights."""
    if not _is_logged_in():
        return redirect("/auth")
    session["has_seen_dashboard"] = True
    session.modified = True
    current_user = session.get("user_id")
    records = _get_user_chat_records(current_user)
    records.sort(key=lambda row: row.get("created_at", ""))

    conversations_map = {}
    for row in records:
        cid = row.get("conversation_id", "unknown")
        conversations_map.setdefault(cid, []).append(row)

    conversations = []
    for cid, rows in conversations_map.items():
        rows.sort(key=lambda item: item.get("created_at", ""))
        first = rows[0]
        last = rows[-1]
        conversations.append({
            "conversation_id": cid,
            "start_time": first.get("created_at", ""),
            "end_time": last.get("created_at", ""),
            "language": first.get("language") or "unknown",
            "message_count": len(rows),
            "preview": (last.get("content_text") or "")[:120],
        })
    conversations.sort(key=lambda conv: conv["end_time"], reverse=True)

    user_messages = [row for row in records if row.get("role") == "user"]
    assistant_messages = [row for row in records if row.get("role") == "assistant"]

    emergency_mentions = 0
    symptom_counter = {symptom: 0 for symptom in TRACKED_SYMPTOMS}
    for row in user_messages:
        text = (row.get("content_text") or "").lower()
        emergency_mentions += _keyword_count(text, EMERGENCY_KEYWORDS)
        for symptom in TRACKED_SYMPTOMS:
            if symptom in text:
                symptom_counter[symptom] += 1

    top_symptoms = [
        {"name": key, "count": value}
        for key, value in sorted(symptom_counter.items(), key=lambda item: item[1], reverse=True)
        if value > 0
    ][:8]

    stats = {
        "total_messages": len(records),
        "user_messages": len(user_messages),
        "assistant_messages": len(assistant_messages),
        "total_conversations": len(conversations),
        "lab_reports": sum(1 for row in records if row.get("message_type") == "lab_report"),
        "personalized_advice": sum(1 for row in records if row.get("message_type") == "personalized_advice"),
        "emergency_mentions": emergency_mentions,
    }

    recommendations = []
    language = _normalize_language(session.get("language"), "english")
    recommendation_text = {
        "english": {
            "emergency": "Potential emergency keywords detected. Use local emergency services for severe symptoms.",
            "lab": "Upload at least one lab report to get nutrition and deficiency-focused suggestions.",
            "advice": "Use Personalized Advice at least once to get age and gender-specific preventive guidance.",
            "symptoms": "Share symptom details in plain language to improve the quality of healthcare responses.",
            "complete": "Your history looks complete. Continue tracking symptom changes and duration for better follow-up.",
        },
        "gujarati": {
            "emergency": "Emergency-type symptoms found. Please use local emergency services for severe symptoms.",
            "lab": "Upload at least one lab report for better nutrition and deficiency suggestions.",
            "advice": "Use Personalized Advice at least once for age and gender-specific guidance.",
            "symptoms": "Share symptom details clearly for better responses.",
            "complete": "Your history looks good. Keep tracking symptom changes and duration.",
        },
        "hindi": {
            "emergency": "Emergency-type signals detected. For severe symptoms, contact local emergency services.",
            "lab": "Upload at least one lab report for deficiency and nutrition-focused recommendations.",
            "advice": "Use Personalized Advice at least once for age and gender-based prevention guidance.",
            "symptoms": "Describe symptoms clearly to improve response quality.",
            "complete": "Your history looks complete. Continue tracking symptoms and duration.",
        },
    }.get(language, {})
    if stats["emergency_mentions"] > 0:
        recommendations.append(recommendation_text.get("emergency", "Potential emergency keywords detected. Use local emergency services for severe symptoms."))
    if stats["lab_reports"] == 0:
        recommendations.append(recommendation_text.get("lab", "Upload at least one lab report to get nutrition and deficiency-focused suggestions."))
    if stats["personalized_advice"] == 0:
        recommendations.append(recommendation_text.get("advice", "Use Personalized Advice at least once to get age and gender-specific preventive guidance."))
    if not top_symptoms:
        recommendations.append(recommendation_text.get("symptoms", "Share symptom details in plain language to improve the quality of healthcare responses."))
    if not recommendations:
        recommendations.append(recommendation_text.get("complete", "Your history looks complete. Continue tracking symptom changes and duration for better follow-up."))

    return render_template(
        "dashboard.html",
        user_name=session.get("user_name"),
        stats=stats,
        conversations=conversations,
        records=list(reversed(records[-200:])),
        top_symptoms=top_symptoms,
        recommendations=recommendations,
        language=language,
    )


@app.route("/dashboard/export", methods=["GET"])
def export_dashboard_data():
    """Export current user's dashboard chat history as JSON."""
    current_user = session.get("user_id")
    records = _get_user_chat_records(current_user)
    return jsonify({"records": records, "count": len(records)})


@app.route("/set_language", methods=["POST"])
def set_language():
    """ Sets the language preference. Gender and age are compulsory. """
    data = request.json or {}
    language = _normalize_language(data.get("language"))
    gender = data.get("gender")
    age = data.get("age")

    if language not in SUPPORTED_LANGUAGES:
        return jsonify({"success": False, "error": "Invalid language selection"}), 400

    # Compulsory: gender must be selected
    if gender not in ["male", "female", "other"]:
        return jsonify({"success": False, "error": "Please select your gender"}), 400

    # Compulsory: age must be provided and valid (1-120)
    if age is None or (isinstance(age, str) and str(age).strip() == ""):
        return jsonify({"success": False, "error": "Please enter your age (1-120)"}), 400
    try:
        age_val = int(age)
        if not (1 <= age_val <= 120):
            return jsonify({"success": False, "error": "Please enter a valid age (1-120)"}), 400
    except (ValueError, TypeError):
        return jsonify({"success": False, "error": "Please enter a valid age (1-120)"}), 400

    session["language"] = language
    session["gender"] = gender
    session["age"] = age_val
    session.permanent = True
    _start_new_conversation()
    session["questionnaire_active"] = False
    session["questionnaire_index"] = 0
    session["questionnaire_answers"] = {}

    return jsonify({"success": True, "language": language})


@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    """Clear chat and reset profile so language, gender, age selection is shown again."""
    _start_new_conversation()
    session["gender"] = None
    session["age"] = None
    session.modified = True
    return jsonify({"success": True})


@app.route("/new_conversation", methods=["POST"])
def new_conversation():
    """Start a fresh conversation without resetting profile."""
    if not _is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    _start_new_conversation()
    return jsonify({"success": True})


@app.route("/send_message", methods=["POST"])
def send_message():
    """ Handles message submission via AJAX. """
    data = request.get_json(silent=True) or {}
    user_input = (data.get("user_input") or "").strip()

    if not user_input:
        return jsonify({"error": "No user input provided"}), 400

    language = _normalize_language(session.get("language"), "english")

    # Disable legacy auto-questionnaire and handle all input as normal chat.
    if session.get("questionnaire_active"):
        session["questionnaire_active"] = False
        session["questionnaire_index"] = 0
        session["questionnaire_answers"] = {}

    try:
        response = get_disease_prediction(user_input, language)
        response = _STAR_GLYPHS.sub("", response or "")
        # Add to message history only on successful assistant response.
        _log_message("user", user_input, "chat")
        _log_message("assistant", response, "chat")
        return jsonify({"response": response})
    except Exception as exc:
        print(f"[send_message] error: {exc}")
        fallback = {
            "gujarati": "માફ કરશો, હાલમાં ટેકનિકલ સમસ્યા છે. કૃપા કરીને ફરી પ્રયાસ કરો.",
            "hindi": "माफ कीजिए, अभी तकनीकी समस्या है। कृपया दोबारा प्रयास करें।",
            "english": "Sorry, there is a temporary technical issue. Please try again.",
        }
        return jsonify({"error": fallback.get(language, fallback["english"])}), 500


@app.route("/transcribe_audio", methods=["POST"])
def transcribe_audio():
    """Transcribe recorded audio from browser and return text."""
    if "audio_file" not in request.files:
        return jsonify({"success": False, "error": "No audio file provided"}), 400

    audio_file = request.files.get("audio_file")
    if audio_file is None or audio_file.filename == "":
        return jsonify({"success": False, "error": "No audio file selected"}), 400

    audio_bytes = audio_file.read()
    if not audio_bytes:
        return jsonify({"success": False, "error": "Audio file is empty"}), 400

    language = _normalize_language(
        request.form.get("language") or session.get("language"), "english"
    )
    whisper_language = {
        "english": "en",
        "hindi": "hi",
        "gujarati": "gu",
    }.get(language, "en")

    try:
        transcript_resp = client.audio.transcriptions.create(
            file=(audio_file.filename or "voice-input.webm", audio_bytes),
            model="whisper-large-v3-turbo",
            language=whisper_language,
            response_format="json",
        )
    except Exception:
        try:
            # Retry without explicit language if provider rejects it.
            transcript_resp = client.audio.transcriptions.create(
                file=(audio_file.filename or "voice-input.webm", audio_bytes),
                model="whisper-large-v3-turbo",
                response_format="json",
            )
        except Exception as exc:
            print(f"[transcribe_audio] error: {exc}")
            return jsonify({"success": False, "error": "Audio transcription failed"}), 500

    transcript = ""
    if isinstance(transcript_resp, dict):
        transcript = (transcript_resp.get("text") or "").strip()
    else:
        transcript = (getattr(transcript_resp, "text", "") or "").strip()

    if not transcript:
        return jsonify({"success": False, "error": "Could not transcribe the audio"}), 422

    return jsonify({"success": True, "transcript": transcript})


@app.route("/upload_report", methods=["POST"])
def upload_report():
    """Handle lab report file uploads"""
    if 'report_file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['report_file']

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        allowed_extensions = {'.pdf', '.doc', '.docx', '.txt', '.csv'}
        file_ext = os.path.splitext(file.filename)[1].lower()

        if file_ext not in allowed_extensions:
            return jsonify({"error": "Unsupported file format. Please upload PDF, DOC, DOCX, TXT, or CSV files."}), 400

        try:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            language = _normalize_language(session.get("language"), "english")
            response = process_lab_report(file_path, language)

            if language == "english":
                user_message = f"I've uploaded a laboratory report: {filename}"
            elif language == "gujarati":
                user_message = f"[Gujarati] Lab report uploaded: {filename}"
            else:
                user_message = f"[Hindi] Lab report uploaded: {filename}"

            _log_message("user", user_message, "lab_report")
            _log_message("assistant", response, "lab_report")

            os.remove(file_path)

            return jsonify({
                "success": True,
                "filename": filename,
                "response": _STAR_GLYPHS.sub("", response or ""),
            })

        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({"error": f"Error processing file: {str(e)}"}), 500

    return jsonify({"error": "File upload failed"}), 500


@app.route("/get_personalized_advice", methods=["POST"])
def get_personalized_advice_route():
    """Route to get personalized health advice based on user profile."""
    language = _normalize_language(session.get("language"), "english")

    if not session.get("age"):
        if language == "gujarati":
            return jsonify({
                "response": "Please add your age in profile settings to get personalized advice. (Gujarati mode)",
                "type": "personalized_advice"
            })
        if language == "hindi":
            return jsonify({
                "response": "Please add your age in profile settings to get personalized advice. (Hindi mode)",
                "type": "personalized_advice"
            })
        return jsonify({
            "response": "I need to know your age to provide personalized advice. Please add your age in the profile settings.",
            "type": "personalized_advice"
        })

    try:
        advice = get_personalized_health_advice(language)

        if language == "gujarati":
            user_message = "[Gujarati] I want my personalized health advice"
        elif language == "hindi":
            user_message = "[Hindi] I want my personalized health advice"
        else:
            user_message = "I want my personalized health advice"

        _log_message("user", user_message, "personalized_advice")
        _log_message("assistant", advice, "personalized_advice")

        return jsonify({
            "response": _STAR_GLYPHS.sub("", advice or ""),
            "type": "personalized_advice"
        })
    except Exception as e:
        return jsonify({"error": f"Error getting personalized advice: {str(e)}"}), 500


if __name__ == "__main__":
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.run(port=5001, use_reloader=False)



