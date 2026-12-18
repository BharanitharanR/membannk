"""
================================================================================
MemBannk: a local memory shared by all your AI assistants (desktop app + MCP server)
================================================================================
What this script does:
1. Opens a native macOS desktop window (using PySide6 / Qt) with a chat interface.
2. Lets you drag-and-drop (or browse for) Markdown (.md), Text (.txt), PDF (.pdf),
   Video/Audio (.mp4, .mov, .mkv, .mp3, .wav), folders, or .zip archives.
3. Uses txtai's native FileTask workflows to automatically unzip archives, walk
   nested folders, parse documents with Docling, and transcribe videos with Whisper.
4. Stores everything locally on your Mac in a semantic vector + SQLite database.
5. Runs an embedded FastAPI + MCP (Model Context Protocol) server in the background
   so AI coding assistants (Cursor, Claude Code, VS Code) can also query or add
   to your Knowledge Base at http://127.0.0.1:8000/mcp.
================================================================================
"""

# ------------------------------------------------------------------------------
# SECTION 1: IMPORTS (Bringing in the libraries we need)
# ------------------------------------------------------------------------------
import contextlib  # Helps manage startup/shutdown lifecycle for the FastAPI server
import hashlib     # Content hashes: deterministic chunk IDs, so duplicates never get in
import datetime    # Timestamps for saved conversation checkpoints
import json        # Stores list fields (decisions, questions) inside SQLite
import os          # Helps work with macOS file paths, folders, and environment
import re          # Normalises topic names into stable keys
import shutil      # Unpacks .zip/.tar archives during ingestion
import sqlite3     # Small structured store for cross-assistant conversation checkpoints
import sys         # Provides system-level arguments and exit controls for the app
import tempfile    # Scratch folder for archives unpacked during ingestion
import threading   # Allows running the web server & heavy tasks without freezing the UI

import uvicorn                        # The web server engine that runs FastAPI
from fastapi import FastAPI, HTTPException  # Framework to build REST API endpoints
from mcp.server.mcpserver import MCPServer  # MCP v2 SDK class to expose AI agent tools
from pydantic import BaseModel        # Validates incoming JSON data for API requests

# PySide6 provides the native macOS desktop window, buttons, text boxes, and threads
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,   # The core desktop application manager
    QMainWindow,    # The main window frame
    QWidget,        # Generic container for UI elements
    QVBoxLayout,    # Stacks UI elements vertically (top to bottom)
    QHBoxLayout,    # Arranges UI elements horizontally (left to right)
    QTextBrowser,   # Read-only rich text area used to display chat history
    QLineEdit,      # Single-line text input box where you type questions
    QPushButton,    # Clickable buttons ("+ Add Files", "Ask")
    QFileDialog,    # Native macOS Finder file-picker popup
    QLabel,         # Simple text label for showing status messages at the top
)

import filetype  # Checks a file's real type from its contents, not just its extension

# ------------------------------------------------------------------------------
# SECTION 2: STORAGE CONFIGURATION & THREAD-SAFE SHARED STATE
# ------------------------------------------------------------------------------
# We store the database inside macOS's standard 'Application Support' folder so
# your data persists safely even if you package this script into a .app icon.
_DEFAULT_DATA_DIR = ("~/Library/Application Support/LocalKB" if sys.platform == "darwin"
                     else "~/.local/share/membannk")
APP_DATA_DIR = os.path.expanduser(os.environ.get("MEMBANNK_DATA_DIR", _DEFAULT_DATA_DIR))
os.makedirs(APP_DATA_DIR, exist_ok=True)  # Create the folder if it doesn't exist yet
INDEX_DIR = os.path.join(APP_DATA_DIR, "kb_index")  # Subfolder for the txtai database

# Network settings (all optional, set as environment variables before launching):
#   MEMBANNK_HOST        interface to listen on (default 127.0.0.1, local only)
#   MEMBANNK_PORT        port to listen on (default 8000)
#   MEMBANNK_PATH_TOKEN  long random secret. When set, every endpoint lives under
#                        /<token>/ (MCP at /<token>/mcp) and every other path returns 404.
#                        `membannk --tunnel` creates and saves one for you automatically.
#   MEMBANNK_TUNNEL=1    open an ngrok tunnel at startup (set by `membannk --tunnel`)
#   NGROK_AUTHTOKEN      your ngrok authtoken (or put it in ~/.membannk/ngrok_auth)
#   MEMBANNK_NGROK_DOMAIN  optional reserved/static ngrok domain, e.g. my-name.ngrok-free.app
HOST = os.environ.get("MEMBANNK_HOST", "127.0.0.1")
PORT = int(os.environ.get("MEMBANNK_PORT", "8000"))
PATH_TOKEN = os.environ.get("MEMBANNK_PATH_TOKEN", "").strip().strip("/")
BASE_PATH = f"/{PATH_TOKEN}" if PATH_TOKEN else ""
MCP_URL = f"http://{HOST}:{PORT}{BASE_PATH}/mcp"

# Because both the Desktop UI and the FastAPI/MCP web server access the same txtai
# database at the same time, we use a 'Lock' so two operations never collide.
kb_lock = threading.RLock()  # re-entrant: heal/cleanup nest under startup lock

# A dictionary holding our loaded AI models and workflows so every part of the
# program (UI threads, FastAPI routes, MCP tools) can share them in memory.
shared_state = {
    "embeddings": None,      # The txtai semantic search database
    "doc_workflow": None,    # The txtai workflow for Markdown, TXT, PDF, and Zip files
    "media_workflow": None,  # The txtai workflow for Video and Audio files
}


# ------------------------------------------------------------------------------
# SECTION 3: CORE INGESTION LOGIC (Shared by Desktop UI, FastAPI, and MCP)
# ------------------------------------------------------------------------------
DOC_FILE_RE = re.compile(r"\.(md|txt|pdf)$", re.IGNORECASE)
MEDIA_FILE_RE = re.compile(r"\.(mp4|mov|mkv|mp3|wav)$", re.IGNORECASE)
ARCHIVE_RE = re.compile(r"\.(zip|tar|tgz|tar\.gz|tar\.bz2|tar\.xz)$", re.IGNORECASE)


def _content_hash(text: str) -> str:
    """Stable hash of normalised chunk text. Same content, same hash, always."""
    return hashlib.sha256(" ".join((text or "").split()).encode()).hexdigest()[:16]


def _chunk_id(kind: str, text: str) -> str:
    """Deterministic chunk ID: re-ingesting the same content upserts, never duplicates."""
    return f"{kind}#{_content_hash(text)}"


def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default

def media_file_category(file_path: str) -> tuple[bool, str]:
    """Returns (is_audio_or_video, description), judged from the file's contents.

    Images count as not media: Whisper can only transcribe audio and video.
    """
    kind = filetype.guess(file_path)
    if kind is None:
        return False, "text or unknown"

    # kind.mime returns formats like 'image/jpeg', 'video/mp4', 'audio/mpeg'
    if kind.mime.split("/")[0] in ("video", "audio"):
        return True, f"Media file ({kind.mime})"
    return False, f"Something else ({kind.mime})"


def _expand_ingest_paths(paths: list[str], tmp_dir: str) -> list[str]:
    """Turns files, folders and archives into a flat list of files.

    Folders are walked recursively; .zip/.tar archives (including ones found inside
    folders or other archives) are extracted into tmp_dir. Hidden files are skipped.
    """
    out, queue = [], [os.path.expanduser(p) for p in paths]
    while queue:
        p = queue.pop(0)
        name = os.path.basename(p.rstrip(os.sep))
        if name.startswith(".") or name == "__MACOSX":
            continue
        if os.path.isdir(p):
            queue.extend(os.path.join(p, n) for n in sorted(os.listdir(p)))
        elif ARCHIVE_RE.search(p):
            dest = tempfile.mkdtemp(dir=tmp_dir)
            try:
                shutil.unpack_archive(p, dest)
            except (shutil.ReadError, ValueError, OSError):
                continue  # unreadable archive: skip it rather than fail the batch
            queue.append(dest)
        elif os.path.isfile(p):
            out.append(p)
    return out


def run_ingestion_workflows(file_paths: list[str]) -> str:
    """
    Takes a list of file, folder, or .zip paths, extracts their text or spoken
    audio transcripts using txtai's native FileTask workflows, and saves them
    into the local semantic search database.
    """
    doc_workflow = shared_state["doc_workflow"]
    media_workflow = shared_state["media_workflow"]

    # Safety check: make sure models have finished loading before ingesting
    if not doc_workflow or not media_workflow:
        return "Models are still loading. Please wait a moment and try again."

    # This list will hold all the text chunks we prepare to insert into txtai
    new_docs = []

    with tempfile.TemporaryDirectory(prefix="membannk-ingest-") as tmp:
        # Unpack folders and archives ourselves, then route each file to the one
        # workflow that handles it. A workflow must never be called with nothing
        # to do: txtai still invokes the pipeline with an empty list, and Whisper
        # then fails with "list index out of range" (e.g. when ingesting a PDF).
        files = _expand_ingest_paths(file_paths, tmp)
        # Each list must hold only files its workflow's FileTask accepts; anything
        # else (images, .json, ...) is skipped rather than passed through as text.
        doc_files = [f for f in files if DOC_FILE_RE.search(f)]
        media_files = [
            f for f in files if MEDIA_FILE_RE.search(f) and media_file_category(f)[0]
        ]

        # --- Step 3A: Documents (Markdown, TXT, PDF) via Docling's Textractor ---
        for path in doc_files:
            for sec_idx, section in enumerate(doc_workflow([path])):
                if isinstance(section, str) and section.strip():
                    new_docs.append({
                        "id": _chunk_id("doc", section),  # Content hash: duplicates upsert, never accumulate
                        "source": os.path.basename(path),              # Source file name
                        "text": section,                               # The actual text content
                    })

        # --- Step 3B: Media (Videos & Audio) transcribed with Whisper ---
        for path in media_files:
            for transcript in media_workflow([path]):
                if not transcript:
                    continue
                # Break long transcripts into 500-character chunks for better search
                chunks = [transcript[i : i + 500] for i in range(0, len(transcript), 500)]
                for chunk_idx, chunk in enumerate(chunks):
                    new_docs.append({
                        "id": _chunk_id("media", chunk),
                        "source": os.path.basename(path),
                        "text": chunk,
                    })

    # --- Step 3C: Save Extracted Chunks into the txtai Database ---
    # Deduplicate within the batch by content-hash ID before upserting.
    seen, unique_docs = set(), []
    for doc in new_docs:
        if doc["id"] not in seen:
            seen.add(doc["id"])
            unique_docs.append(doc)
    skipped = len(new_docs) - len(unique_docs)
    new_docs = unique_docs
    if new_docs:
        # Acquire the thread lock before writing to the database
        with kb_lock:
            emb = shared_state["embeddings"]
            emb.upsert(new_docs)     # Insert new chunks (or update if IDs match)
            emb.save(INDEX_DIR)      # Persist the updated index to your Mac's hard drive
        return (f"Ingested {len(new_docs)} chunks using txtai FileTask workflow."
                + (f" Skipped {skipped} duplicate chunk(s)." if skipped else ""))

    return "No supported files found in the selected path or archive."


# ------------------------------------------------------------------------------
# SECTION 3B: CONVERSATION CHECKPOINTS (Cross-assistant handoff: Claude -> ChatGPT ...)
# ------------------------------------------------------------------------------
# Each checkpoint is one structured snapshot of a conversation about a topic.
# SQLite keeps the exact, ordered history per topic; the txtai index gets a copy
# (id "ctx#<row id>") so `resume` can find a topic by meaning, not just by name.
CONTEXT_DB = os.path.join(APP_DATA_DIR, "contexts.db")
CTX_PREFIX = "ctx#"


def _ctx_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(CONTEXT_DB, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS contexts (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               topic TEXT NOT NULL,
               topic_key TEXT NOT NULL,
               source TEXT NOT NULL,
               summary TEXT NOT NULL,
               decisions TEXT NOT NULL DEFAULT '[]',
               open_questions TEXT NOT NULL DEFAULT '[]',
               next_steps TEXT NOT NULL DEFAULT '[]',
               created_at TEXT NOT NULL
           )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ctx_topic ON contexts(topic_key, id)")
    return conn


def _topic_key(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")


def _clean_list(items) -> list[str]:
    if not items:
        return []
    if isinstance(items, str):
        items = [items]
    return [str(i).strip() for i in items if str(i).strip()]


def _render_checkpoint(row: sqlite3.Row, full: bool = True) -> str:
    """Formats one checkpoint as readable text for the AI (and for indexing)."""
    lines = [f"Topic: {row['topic']}  |  saved {row['created_at']} from {row['source']}",
             f"Summary: {row['summary']}"]
    if full:
        for label, col in (("Decisions", "decisions"),
                           ("Open questions", "open_questions"),
                           ("Next steps", "next_steps")):
            items = json.loads(row[col] or "[]")
            if items:
                lines.append(f"{label}:\n" + "\n".join(f"  - {i}" for i in items))
    return "\n".join(lines)


# Semantic topic matching thresholds (MiniLM cosine scores). Measured on real
# checkpoints: related phrasings score ~0.30+, unrelated ones up to ~0.20.
RESUME_MATCH_SCORE = 0.28      # at/above: resume this topic directly
RESUME_SUGGEST_SCORE = 0.15    # between: offer as "possible matches" instead of guessing


def _index_doc(row: sqlite3.Row) -> dict:
    # Index only topic + summary: lists of decisions/steps dilute the embedding and
    # measurably lower match scores for natural "where was I with X" queries.
    return {"id": f"{CTX_PREFIX}{row['id']}", "source": f"context:{row['topic_key']}",
            "text": f"{row['topic']}. {row['summary']}"}


def _index_checkpoint(row: sqlite3.Row) -> None:
    """Copies a checkpoint into the txtai index so it is searchable by meaning."""
    with kb_lock:
        emb = shared_state["embeddings"]
        if emb is None:
            return  # Models still loading; backfill_checkpoint_index covers it at load
        emb.upsert([_index_doc(row)])
        emb.save(INDEX_DIR)


def backfill_checkpoint_index(emb) -> int:
    """(Re)indexes every checkpoint at startup so the index matches SQLite. Returns count."""
    with contextlib.closing(_ctx_conn()) as conn:
        rows = conn.execute("SELECT * FROM contexts").fetchall()
    if rows:
        emb.upsert([_index_doc(r) for r in rows])
        emb.save(INDEX_DIR)
    return len(rows)


def save_checkpoint(topic: str, summary: str, decisions=None, open_questions=None,
                    next_steps=None, source: str = "unknown") -> dict:
    topic, summary = (topic or "").strip(), (summary or "").strip()
    if not topic or not summary:
        raise ValueError("Both 'topic' and 'summary' are required.")
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    with contextlib.closing(_ctx_conn()) as conn, conn:
        cur = conn.execute(
            """INSERT INTO contexts (topic, topic_key, source, summary, decisions,
                                     open_questions, next_steps, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (topic, _topic_key(topic), (source or "unknown").strip().lower(), summary,
             json.dumps(_clean_list(decisions)), json.dumps(_clean_list(open_questions)),
             json.dumps(_clean_list(next_steps)), now),
        )
        row = conn.execute("SELECT * FROM contexts WHERE id = ?", (cur.lastrowid,)).fetchone()
    _index_checkpoint(row)
    with contextlib.closing(_ctx_conn()) as conn:
        count = conn.execute("SELECT COUNT(*) FROM contexts WHERE topic_key = ?",
                             (row["topic_key"],)).fetchone()[0]
    return {"id": row["id"], "topic": row["topic"], "topic_key": row["topic_key"],
            "checkpoints_for_topic": count, "saved_at": now}


_STOPWORDS = {"the", "and", "was", "were", "where", "what", "with", "from", "that", "this",
              "about", "left", "off", "pick", "resume", "continue", "my", "our", "your",
              "project", "thing", "work", "chat", "conversation", "were", "have", "had"}


def _find_topic_key(query: str) -> tuple[str | None, list[str]]:
    """Returns (topic_key, suggestions). Exact topic name first, then a confident semantic
    match, then a keyword match. If only weak semantic matches exist, returns them as
    suggestions (topic names) rather than guessing."""
    key = _topic_key(query)
    with contextlib.closing(_ctx_conn()) as conn:
        if key and conn.execute("SELECT 1 FROM contexts WHERE topic_key = ? LIMIT 1",
                                (key,)).fetchone():
            return key, []

    with kb_lock:
        emb = shared_state["embeddings"]
        hits = []
        if emb is not None and emb.count():
            hits = emb.search(
                "select id, score from txtai where similar(:q) and id like 'ctx#%'",
                10, parameters={"q": query},
            )

    scored: dict[str, tuple[float, str]] = {}  # topic_key -> (best score, topic name)
    with contextlib.closing(_ctx_conn()) as conn:
        for hit in hits:
            row = conn.execute("SELECT topic, topic_key FROM contexts WHERE id = ?",
                               (int(str(hit["id"])[len(CTX_PREFIX):]),)).fetchone()
            if row and hit["score"] > scored.get(row["topic_key"], (-1, ""))[0]:
                scored[row["topic_key"]] = (hit["score"], row["topic"])
    ranked = sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)
    if ranked and ranked[0][1][0] >= RESUME_MATCH_SCORE:
        return ranked[0][0], []

    words = [w for w in re.findall(r"[a-z0-9]+", query.lower())
             if len(w) > 2 and w not in _STOPWORDS]
    if words:
        clause = " OR ".join(["lower(topic || ' ' || summary) LIKE ?"] * len(words))
        with contextlib.closing(_ctx_conn()) as conn:
            row = conn.execute(f"SELECT topic_key FROM contexts WHERE {clause} "
                               "ORDER BY id DESC LIMIT 1",
                               [f"%{w}%" for w in words]).fetchone()
        if row:
            return row["topic_key"], []

    return None, [name for _, (score, name) in ranked if score >= RESUME_SUGGEST_SCORE][:3]


def list_checkpoint_topics(limit: int = 20) -> list[dict]:
    limit = _clamp(limit, 1, 100, 20)
    with contextlib.closing(_ctx_conn()) as conn:
        rows = conn.execute(
            """SELECT c.topic, c.topic_key, c.source, c.created_at, t.n
               FROM contexts c
               JOIN (SELECT topic_key, MAX(id) AS last_id, COUNT(*) AS n
                     FROM contexts GROUP BY topic_key) t ON c.id = t.last_id
               ORDER BY c.id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete_topic(topic: str) -> int:
    """Deletes every checkpoint for a topic and its ctx# index entries. Returns count."""
    key = _topic_key(topic or "")
    if not key:
        return 0
    with contextlib.closing(_ctx_conn()) as conn, conn:
        ids = [r[0] for r in conn.execute(
            "SELECT id FROM contexts WHERE topic_key = ?", (key,)).fetchall()]
        conn.execute("DELETE FROM contexts WHERE topic_key = ?", (key,))
    if ids:
        with kb_lock:
            emb = shared_state["embeddings"]
            if emb is not None and hasattr(emb, "delete"):
                try:
                    emb.delete([f"{CTX_PREFIX}{i}" for i in ids])
                    emb.save(INDEX_DIR)
                except Exception:
                    pass  # SQLite is the source of truth; index backfill reconciles
    return len(ids)


def cleanup_kb(emb=None) -> dict:
    """Auto-cleanup: drop duplicate chunks (same content hash) and orphan ctx# entries.

    Keeps the first copy of each unique text. Orphans are ctx# index entries whose
    checkpoint row no longer exists in SQLite. Returns counts; never raises on
    index-API differences, it reports what it could not do instead.
    """
    emb = emb if emb is not None else shared_state["embeddings"]
    result = {"duplicates_removed": 0, "orphans_removed": 0, "kept": 0, "note": ""}
    if emb is None or not emb.count():
        result["note"] = "Knowledge Base is empty or models are still loading."
        return result
    with contextlib.closing(_ctx_conn()) as conn:
        live_ctx = {f"{CTX_PREFIX}{r[0]}" for r in conn.execute("SELECT id FROM contexts")}
    try:
        rows = emb.search("select id, text from txtai", emb.count())
    except Exception as e:
        result["note"] = f"Cleanup could not scan the index: {e}"
        return result
    seen_hashes, drop = set(), []
    for row in rows:
        rid, text = str(row.get("id", "")), row.get("text") or ""
        if rid.startswith(CTX_PREFIX):
            if rid not in live_ctx:
                drop.append(rid)
                result["orphans_removed"] += 1
            continue
        h = _content_hash(text)
        if h in seen_hashes:
            drop.append(rid)
            result["duplicates_removed"] += 1
        else:
            seen_hashes.add(h)
    result["kept"] = len(rows) - len(drop)
    if drop:
        if hasattr(emb, "delete"):
            emb.delete(drop)
            emb.save(INDEX_DIR)
        else:
            result["note"] = "Index does not support delete; nothing was removed."
            result["duplicates_removed"] = result["orphans_removed"] = 0
            result["kept"] = len(rows)
    return result


def resume_context(query: str, history: int = 3, include_kb: bool = True) -> str:
    key, suggestions = _find_topic_key(query or "")
    if key is None:
        if suggestions:
            names = "\n".join(f"- {s}" for s in suggestions)
            return (f"No confident match for '{query}'. Possible matches:\n{names}\n"
                    "If one of these is what the user means, call resume again with that "
                    "exact topic; otherwise ask the user which topic to resume.")
        topics = list_checkpoint_topics()
        listing = "\n".join(f"- {t['topic']} (last saved {t['created_at']} from {t['source']})"
                            for t in topics) or "(none saved yet)"
        return (f"No saved context matches '{query}'. Saved topics:\n{listing}\n"
                "Call resume again with the exact topic the user means.")

    with contextlib.closing(_ctx_conn()) as conn:
        rows = conn.execute("SELECT * FROM contexts WHERE topic_key = ? ORDER BY id DESC LIMIT ?",
                            (key, _clamp(history, 1, 20, 3))).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM contexts WHERE topic_key = ?",
                             (key,)).fetchone()[0]

    latest, earlier = rows[0], rows[1:]
    out = [f"RESUMING '{latest['topic']}' ({total} checkpoint(s) saved; latest shown first).",
           "", "== Latest checkpoint ==", _render_checkpoint(latest)]
    if earlier:
        out += ["", "== Earlier checkpoints (oldest last) =="]
        out += [_render_checkpoint(r, full=False) for r in earlier]

    if include_kb:
        with kb_lock:
            emb = shared_state["embeddings"]
            related = []
            if emb is not None and emb.count():
                related = emb.search(
                    "select id, text, score from txtai where similar(:q) and id not like 'ctx#%'",
                    3, parameters={"q": f"{latest['topic']} {latest['summary']}"},
                )
        related = [r for r in related if r["score"] >= 0.3]
        if related:
            out += ["", "== Related knowledge-base material =="]
            out += [f"[{r['score']:.2f}] {r['text'][:600]}" for r in related]

    out += ["", "Continue from the latest checkpoint. When this conversation reaches a new "
                "decision or stopping point, call save_context with the same topic."]
    return "\n".join(out)



# ------------------------------------------------------------------------------
# SECTION 3C: CAUSE GATE (semantic cause + A2UI elicitation, no LLM required)
# ------------------------------------------------------------------------------
# MemBannk serves one cause, derived from semantic search over what is already
# stored. Incoming context is scored against that cause; ambiguous or
# incomplete submissions trigger structured questions (A2UI payload + JSON
# schema twin) instead of being stored raw. Only derived structure is kept.
import secrets as _secrets
import time as _time

CAUSE_GATE = os.environ.get("MEMBANNK_CAUSE_GATE", "on").lower() != "off"
CAUSE_ACCEPT_SCORE = float(os.environ.get("MEMBANNK_CAUSE_ACCEPT", "0.45"))
CAUSE_ELICIT_SCORE = float(os.environ.get("MEMBANNK_CAUSE_ELICIT", "0.25"))
ELICIT_TTL_SECONDS = 3600

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[baprs]-[A-Za-z0-9-]{10,})"
)


def _quarantine_conn() -> sqlite3.Connection:
    conn = _ctx_conn()
    conn.execute(
        """CREATE TABLE IF NOT EXISTS quarantine (
               elicitation_id TEXT PRIMARY KEY,
               topic TEXT NOT NULL,
               payload TEXT NOT NULL,
               status TEXT NOT NULL DEFAULT 'pending',
               created_at REAL NOT NULL
           )"""
    )
    return conn


def cause_score(text: str) -> tuple[float | None, list[str]]:
    """Relevance of text to the derived cause: best semantic match score.

    Returns (None, []) on cold start (empty index): the first checkpoints
    define the cause, so they are admitted as seeds.
    """
    with kb_lock:
        emb = shared_state["embeddings"]
        if emb is None or not emb.count():
            return None, []
        hits = emb.search(text, limit=5)
    if not hits:
        return 0.0, []
    topics = []
    with contextlib.closing(_ctx_conn()) as conn:
        for hit in hits:
            hid = str(hit.get("id", ""))
            if hid.startswith(CTX_PREFIX):
                row = conn.execute("SELECT topic FROM contexts WHERE id = ?",
                                   (int(hid[len(CTX_PREFIX):]),)).fetchone()
                if row and row[0] not in topics:
                    topics.append(row[0])
    return float(hits[0].get("score", 0.0)), topics[:3]


def _missing_fields(topic, summary, decisions, open_questions, next_steps) -> list[str]:
    missing = []
    if not (topic or "").strip():
        missing.append("topic")
    if len((summary or "").strip()) < 40:
        missing.append("summary")
    if not _clean_list(decisions):
        missing.append("decisions")
    if not _clean_list(open_questions) and not _clean_list(next_steps):
        missing.append("next_steps")
    return missing


_QUESTIONS = {
    "topic": "Which topic/thread does this context belong to?",
    "summary": "Summarise where things stand in 2-4 sentences a cold assistant could continue from.",
    "decisions": "What decisions were made? One per line, or 'none'.",
    "open_questions": "What is still unresolved?",
    "next_steps": "What are the concrete next steps?",
    "relevance": "How does this relate to the existing cause/topics in this MemBannk?",
}


def _a2ui_elicitation(elicitation_id: str, fields: list[str], nearest: list[str]) -> dict:
    """A2UI payload + JSON-schema twin: capable clients render the form,
    other agents answer the same questions as structured data."""
    components = [{"type": "text", "value":
                   "MemBannk needs structured context before storing this. "
                   + (f"Nearest existing topics: {', '.join(nearest)}. " if nearest else "")
                   + "Answer the questions; only the derived structure will be kept."}]
    for f in fields:
        components.append({"type": "textField", "name": f, "label": _QUESTIONS[f],
                           "multiline": f != "topic", "required": True})
    components.append({"type": "button", "label": "Save context",
                       "action": {"tool": "submit_context",
                                  "elicitation_id": elicitation_id}})
    return {
        "status": "elicitation_required",
        "elicitation_id": elicitation_id,
        "a2ui": {"version": "0.8", "surface": "membannk-cause-gate",
                 "components": components},
        "questions": [{"field": f, "question": _QUESTIONS[f]} for f in fields],
        "answer_schema": {"type": "object",
                          "properties": {f: {"type": "string"} for f in fields},
                          "required": fields},
        "nearest_topics": nearest,
        "expires_in_seconds": ELICIT_TTL_SECONDS,
    }


def gate_save(topic, summary, decisions, open_questions, next_steps, source):
    """Returns (decision, payload). decision: accept | elicit | reject."""
    if not CAUSE_GATE:
        return "accept", {}
    blob = " ".join([topic or "", summary or ""] + _clean_list(decisions)
                    + _clean_list(open_questions) + _clean_list(next_steps))
    if _SECRET_RE.search(blob):
        return "reject", {"status": "rejected",
                          "reason": "Content appears to contain a secret/credential. "
                                    "Secrets are never stored in MemBannk."}
    score, nearest = cause_score(f"{topic}. {summary}")
    missing = _missing_fields(topic, summary, decisions, open_questions, next_steps)
    if score is not None and score < CAUSE_ELICIT_SCORE and not missing:
        return "reject", {"status": "rejected", "score": round(score, 3),
                          "reason": "Off-cause: this does not match the semantic "
                                    "cause derived from existing MemBannk content.",
                          "nearest_topics": nearest}
    if missing or (score is not None and score < CAUSE_ACCEPT_SCORE):
        fields = list(missing)
        if score is not None and score < CAUSE_ACCEPT_SCORE and "relevance" not in fields:
            fields.append("relevance")
        if not fields:
            fields = ["summary"]
        eid = _secrets.token_hex(8)
        payload = _a2ui_elicitation(eid, fields, nearest)
        payload["score"] = None if score is None else round(score, 3)
        with contextlib.closing(_quarantine_conn()) as conn, conn:
            conn.execute(
                "INSERT INTO quarantine (elicitation_id, topic, payload, created_at) "
                "VALUES (?, ?, ?, ?)",
                (eid, topic or "", json.dumps({
                    "topic": topic, "summary": summary, "decisions": decisions,
                    "open_questions": open_questions, "next_steps": next_steps,
                    "source": source, "fields": fields}), _time.time()))
        return "elicit", payload
    return "accept", {"score": None if score is None else round(score, 3)}


def submit_elicited(elicitation_id: str, answers: dict) -> dict:
    """Derives a structured checkpoint from elicitation answers and stores it."""
    with contextlib.closing(_quarantine_conn()) as conn, conn:
        row = conn.execute(
            "SELECT payload, status, created_at FROM quarantine WHERE elicitation_id = ?",
            (elicitation_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown elicitation_id.")
        if row[1] != "pending":
            raise ValueError("This elicitation was already answered.")
        if _time.time() - row[2] > ELICIT_TTL_SECONDS:
            conn.execute("UPDATE quarantine SET status='expired' WHERE elicitation_id=?",
                         (elicitation_id,))
            raise ValueError("This elicitation expired; call save_context again.")
        conn.execute("UPDATE quarantine SET status='answered' WHERE elicitation_id=?",
                     (elicitation_id,))
    orig = json.loads(row[0])
    answers = answers or {}
    def pick(field, fallback):
        val = str(answers.get(field, "")).strip()
        return val if val and val.lower() != "none" else fallback
    topic = pick("topic", orig.get("topic") or "")
    summary = pick("summary", orig.get("summary") or "")
    relevance = str(answers.get("relevance", "")).strip()
    if relevance:
        summary = f"{summary} Relevance to cause: {relevance}".strip()
    def as_list(field, fallback):
        val = answers.get(field)
        if isinstance(val, list):
            return _clean_list(val)
        if isinstance(val, str) and val.strip() and val.strip().lower() != "none":
            return [ln.strip("- ").strip() for ln in val.splitlines() if ln.strip()]
        return fallback
    return save_checkpoint(
        topic, summary,
        as_list("decisions", orig.get("decisions")),
        as_list("open_questions", orig.get("open_questions")),
        as_list("next_steps", orig.get("next_steps")),
        orig.get("source") or "unknown")


def cause_status() -> dict:
    topics = list_checkpoint_topics(5)
    with kb_lock:
        emb = shared_state["embeddings"]
        chunks = emb.count() if emb else 0
    with contextlib.closing(_quarantine_conn()) as conn:
        pending = conn.execute(
            "SELECT COUNT(*) FROM quarantine WHERE status='pending'").fetchone()[0]
    return {
        "gate": "on" if CAUSE_GATE else "off",
        "accept_score": CAUSE_ACCEPT_SCORE,
        "elicit_score": CAUSE_ELICIT_SCORE,
        "indexed_chunks": chunks,
        "top_topics": [t["topic"] for t in topics],
        "pending_elicitations": pending,
        "purpose_hint": ("Derived from existing content; nearest topics above "
                         "approximate the cause." if topics else
                         "Cold start: first checkpoints will define the cause."),
    }



# ------------------------------------------------------------------------------
# NUKE: wipe all MemBannk memory (checkpoints, quarantine, KB index)
# ------------------------------------------------------------------------------
NUKE_CONFIRM_PHRASE = "NUKE MEMBANNK"


def _new_embeddings():
    from txtai import Embeddings
    return Embeddings(path="sentence-transformers/all-MiniLM-L6-v2", content=True)


def nuke_all(confirm: str, backup: bool = True) -> dict:
    """Permanently wipe every checkpoint, quarantine entry and KB chunk.

    Guarded by an exact confirmation phrase. By default a JSON backup of
    checkpoints + quarantine + scanned chunk texts is written under
    <data dir>/backups/ first. The index directory is removed and a fresh
    empty index created, so vector-only chunks (no stored text) go too.
    """
    if confirm != NUKE_CONFIRM_PHRASE:
        raise ValueError(
            f'Nuke refused. Pass confirm="{NUKE_CONFIRM_PHRASE}" exactly to wipe '
            "ALL MemBannk memory. This cannot be undone (a backup is written "
            "first unless backup=False).")
    import shutil
    from datetime import datetime, timezone

    with contextlib.closing(_quarantine_conn()) as conn:
        contexts = [dict(zip(("id", "topic", "topic_key", "source", "summary",
                               "decisions", "open_questions", "next_steps",
                               "created_at"), row))
                    for row in conn.execute(
                        "SELECT id, topic, topic_key, source, summary, decisions, "
                        "open_questions, next_steps, created_at FROM contexts")]
        quarantine = [dict(zip(("elicitation_id", "topic", "payload", "status",
                                 "created_at"), row))
                      for row in conn.execute(
                          "SELECT elicitation_id, topic, payload, status, created_at "
                          "FROM quarantine")]
    with kb_lock:
        emb = shared_state["embeddings"]
        chunks_before = emb.count() if emb else 0
        scanned = []
        if emb and chunks_before:
            try:
                scanned = emb.search("select id, text from txtai", chunks_before)
            except Exception:
                scanned = []

        backup_path = None
        if backup:
            backup_dir = os.path.join(APP_DATA_DIR, "backups")
            os.makedirs(backup_dir, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = os.path.join(backup_dir, f"nuke-{stamp}.json")
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump({"nuked_at": stamp, "chunks_before": chunks_before,
                           "contexts": contexts, "quarantine": quarantine,
                           "scanned_chunks": scanned}, f, ensure_ascii=False)

        with contextlib.closing(_quarantine_conn()) as conn, conn:
            conn.execute("DELETE FROM contexts")
            conn.execute("DELETE FROM quarantine")

        if os.path.isdir(INDEX_DIR):
            shutil.rmtree(INDEX_DIR)
        fresh = _new_embeddings()
        os.makedirs(INDEX_DIR, exist_ok=True)
        fresh.save(INDEX_DIR)
        shared_state["embeddings"] = fresh

    return {"checkpoints_deleted": len(contexts),
            "quarantine_deleted": len(quarantine),
            "chunks_before": chunks_before,
            "backup_path": backup_path}



# ------------------------------------------------------------------------------
# SELF-HEAL: data fixer that pulls orphaned data back into MemBannk
# ------------------------------------------------------------------------------
def heal_kb(emb=None) -> dict:
    """Repair drift between SQLite (source of truth) and the txtai index.

    - Checkpoints missing from the index are re-indexed (orphaned data
      recovered back into semantic search).
    - Orphan ctx# index entries (checkpoint deleted) are removed.
    - Duplicate chunks (same content hash) are removed via cleanup.
    - topic_key values that no longer match their topic are recomputed.
    - Expired pending elicitations are marked expired.
    - Vector-only chunks (counted by the index, no stored text row) cannot
      have their text recovered; they are reported, not silently dropped.
    Safe to run anytime; also runs at startup.
    """
    report = {"checkpoints_reindexed": 0, "orphans_removed": 0,
              "duplicates_removed": 0, "topic_keys_fixed": 0,
              "elicitations_expired": 0, "vector_only_chunks": 0, "note": ""}
    with kb_lock:
        emb = emb if emb is not None else shared_state["embeddings"]
        if emb is None:
            report["note"] = "Models still loading; heal will run at startup."
            return report
        total = emb.count()
        try:
            scanned = emb.search("select id, text from txtai", total) if total else []
        except Exception as e:
            scanned = []
            report["note"] = f"Index scan failed: {e}"
        scanned_ids = {str(r.get("id", "")) for r in scanned}
        report["vector_only_chunks"] = max(0, total - len(scanned))

        with contextlib.closing(_quarantine_conn()) as conn, conn:
            rows = conn.execute("SELECT * FROM contexts").fetchall()
            missing = [r for r in rows if f"{CTX_PREFIX}{r['id']}" not in scanned_ids]
            for r in rows:
                correct = _topic_key(r["topic"])
                if r["topic_key"] != correct:
                    conn.execute("UPDATE contexts SET topic_key = ? WHERE id = ?",
                                 (correct, r["id"]))
                    report["topic_keys_fixed"] += 1
            cur = conn.execute(
                "UPDATE quarantine SET status = 'expired' "
                "WHERE status = 'pending' AND created_at < ?",
                (_time.time() - ELICIT_TTL_SECONDS,))
            report["elicitations_expired"] = cur.rowcount

        if missing:
            emb.upsert([_index_doc(r) for r in missing])
            emb.save(INDEX_DIR)
            report["checkpoints_reindexed"] = len(missing)

    cleaned = cleanup_kb(emb)
    report["orphans_removed"] = cleaned["orphans_removed"]
    report["duplicates_removed"] = cleaned["duplicates_removed"]
    if cleaned.get("note") and not report["note"]:
        report["note"] = cleaned["note"]
    return report


# ------------------------------------------------------------------------------
# SECTION 4: FASTAPI & MCP (MODEL CONTEXT PROTOCOL) SERVER SETUP
# ------------------------------------------------------------------------------
# Create an MCP v2 server instance named "LocalKB". AI assistants like Claude or
# Cursor can connect to this to discover and call the @mcp.tool() functions below.
mcp = MCPServer(
    "MemBannk",
    instructions=(
        "MemBannk is the user's personal memory shared across all their AI assistants "
        "(Claude, ChatGPT, Gemini, Grok). When the user says resume / continue / pick up "
        "where I left off, or refers to earlier work you have no context for, call resume "
        "first. When they say save / checkpoint / hand off, or a conversation reaches a "
        "decision or stopping point, call save_context with a concise, self-contained "
        "summary that another assistant could continue from without this chat."
    ),
)


@mcp.tool()
def search_kb(query: str, limit: int = 3) -> str:
    """MCP Tool: Search the local macOS Knowledge Base by meaning (semantic search).

    Checkpoint chunks (ctx#) are excluded so results do not duplicate resume.
    """
    limit = _clamp(limit, 1, 20, 3)
    with kb_lock:
        emb = shared_state["embeddings"]
        if not emb or not emb.count():
            return "Knowledge Base is currently empty."
        try:
            results = emb.search(
                "select id, text, score, source from txtai "
                "where similar(:q) and id not like 'ctx#%'",
                limit, parameters={"q": query},
            )
        except Exception:
            results = [r for r in emb.search(query, limit=limit * 2)
                       if not str(r.get("id", "")).startswith(CTX_PREFIX)][:limit]

    if not results:
        return "No matching results found."

    # Format the matching results into clean, readable text for the AI agent
    formatted = []
    for r in results:
        formatted.append(f"[{r['score']:.2f}] Source: {r.get('source', r.get('id'))}\n{r['text']}")
    return "\n\n---\n\n".join(formatted)


@mcp.tool()
def ingest_paths(paths: list[str]) -> str:
    """MCP Tool: Ingest local files, folders, or .zip archives into the Knowledge Base."""
    valid_paths = [
        os.path.expanduser(p) for p in paths if os.path.exists(os.path.expanduser(p))
    ]
    if not valid_paths:
        return "Error: None of the provided file, folder, or .zip paths exist on disk."
    try:
        return run_ingestion_workflows(valid_paths)
    except Exception as e:
        return f"Ingestion failed: {e}"


@mcp.tool()
def kb_stats() -> str:
    """MCP Tool: Check how many text chunks are currently stored in the Knowledge Base."""
    with kb_lock:
        emb = shared_state["embeddings"]
        count = emb.count() if emb else 0
    return f"Total indexed chunks: {count}"


@mcp.tool()
def save_context(
    topic: str,
    summary: str,
    decisions: list[str] | None = None,
    open_questions: list[str] | None = None,
    next_steps: list[str] | None = None,
    source: str = "unknown",
) -> str:
    """Save a checkpoint of the current conversation so any AI assistant can resume it later.

    Call when the user says "save this", "checkpoint", "hand off", "remember where we are",
    or when the conversation reaches a decision or natural stopping point.

    Args:
        topic: Short, stable name for the thread (e.g. "MemBannk launch plan"). Reuse the
            exact same topic for later checkpoints of the same thread.
        summary: Self-contained summary of where things stand: goal, context, what was
            done and concluded. Write it so another assistant with no chat history can
            continue. A few paragraphs at most.
        decisions: Decisions made so far, one per item.
        open_questions: Unresolved questions, one per item.
        next_steps: Concrete next actions, one per item.
        source: Which assistant is saving: "claude", "chatgpt", "gemini", "grok", ...
    """
    decision, payload = gate_save(topic, summary, decisions, open_questions,
                                  next_steps, source)
    if decision != "accept":
        return json.dumps(payload)
    try:
        r = save_checkpoint(topic, summary, decisions, open_questions, next_steps, source)
    except ValueError as e:
        return f"Error: {e}"
    return (f"Saved checkpoint #{r['id']} for '{r['topic']}' "
            f"({r['checkpoints_for_topic']} checkpoint(s) on this topic). "
            f"Resume anywhere with: resume('{r['topic']}').")


@mcp.tool()
def resume(query: str, history: int = 3, include_kb: bool = True) -> str:
    """Load the saved context for a conversation thread started in any AI assistant.

    Call FIRST when the user says "resume", "continue", "pick up where I left off", or
    mentions earlier work you have no context for. Matches the topic by exact name,
    then by meaning, then by keyword. Returns the latest checkpoint, earlier checkpoints,
    and related knowledge-base material. If nothing matches, lists the saved topics.

    Args:
        query: Topic name or a description of the thread (e.g. "the memory bank launch").
        history: How many recent checkpoints to include (latest first).
        include_kb: Also include related chunks from ingested documents.
    """
    return resume_context(query, history, include_kb)


@mcp.tool()
def list_topics(limit: int = 20) -> str:
    """List saved conversation topics, most recently updated first."""
    topics = list_checkpoint_topics(limit)
    if not topics:
        return "No conversation checkpoints saved yet."
    return "\n".join(f"- {t['topic']}: {t['n']} checkpoint(s), last saved {t['created_at']} "
                     f"from {t['source']}" for t in topics)


@mcp.tool(name="delete_topic")
def delete_topic_tool(topic: str) -> str:
    """Delete all saved checkpoints for a topic, including their index entries.

    Use when the user asks to forget or remove a saved thread. This is permanent.
    """
    n = delete_topic(topic)
    return (f"Deleted {n} checkpoint(s) for '{topic}'." if n
            else f"No saved checkpoints found for '{topic}'.")


@mcp.tool(name="cleanup_kb")
def cleanup_kb_tool() -> str:
    """Auto-clean the Knowledge Base: remove duplicate chunks and orphan entries.

    Duplicates are chunks with identical content hash; orphans are checkpoint
    index entries whose checkpoint was deleted. Safe to run anytime; it also
    runs automatically at startup.
    """
    with kb_lock:
        r = cleanup_kb()
    msg = (f"Cleanup done: removed {r['duplicates_removed']} duplicate chunk(s) and "
           f"{r['orphans_removed']} orphan entr(ies); {r['kept']} chunk(s) kept.")
    return msg + (f" {r['note']}" if r["note"] else "")


@mcp.tool()
def submit_context(elicitation_id: str, answers: dict) -> str:
    """Answer a MemBannk elicitation (A2UI questions) to store derived context.

    Call with the elicitation_id from a save_context elicitation_required
    response and answers keyed by the question fields.
    """
    try:
        r = submit_elicited(elicitation_id, answers)
    except ValueError as e:
        return f"Error: {e}"
    return (f"Saved checkpoint #{r['id']} for '{r['topic']}' from elicited context "
            f"({r['checkpoints_for_topic']} checkpoint(s) on this topic).")


@mcp.tool(name="cause_status")
def cause_status_tool() -> str:
    """Show the derived cause: gate thresholds, top topics, pending elicitations.

    Call before saving to self-filter: content far from these topics will be
    elicited or rejected instead of stored.
    """
    return json.dumps(cause_status())


@mcp.tool(name="nuke_kb")
def nuke_kb_tool(confirm: str, backup: bool = True) -> str:
    """PERMANENTLY wipe ALL MemBannk memory: checkpoints, quarantine, KB index.

    Only call when the user explicitly asks to nuke/wipe/reset everything.
    Requires confirm="NUKE MEMBANNK" exactly. Writes a JSON backup under the
    data dir first unless backup=False.
    """
    try:
        r = nuke_all(confirm, backup)
    except ValueError as e:
        return f"Error: {e}"
    return (f"Nuked: {r['checkpoints_deleted']} checkpoint(s), "
            f"{r['quarantine_deleted']} quarantine entr(ies), index reset "
            f"({r['chunks_before']} chunk(s) before)."
            + (f" Backup: {r['backup_path']}" if r["backup_path"] else " No backup written."))


@mcp.tool(name="heal_kb")
def heal_kb_tool() -> str:
    """Self-heal MemBannk: re-index orphaned checkpoints, drop orphan/duplicate
    index entries, fix topic keys, expire stale elicitations, report
    vector-only chunks. Safe to run anytime; also runs at startup.
    """
    r = heal_kb()
    return (f"Healed: {r['checkpoints_reindexed']} checkpoint(s) re-indexed, "
            f"{r['orphans_removed']} orphan(s) removed, "
            f"{r['duplicates_removed']} duplicate(s) removed, "
            f"{r['topic_keys_fixed']} topic key(s) fixed, "
            f"{r['elicitations_expired']} elicitation(s) expired, "
            f"{r['vector_only_chunks']} vector-only chunk(s) (text not recoverable)."
            + (f" Note: {r['note']}" if r["note"] else ""))


# Build the HTTP sub-application for MCP. Doing this first initializes
# `mcp.session_manager`, which we start inside FastAPI's lifespan below.
# streamable_http_path="/" so the endpoint is /mcp (mounted below), not /mcp/mcp.
mcp_app = mcp.streamable_http_app(streamable_http_path="/")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Starts and cleanly shuts down the MCP session manager alongside FastAPI."""
    async with mcp.session_manager.run():
        yield


# Create the main FastAPI web application and attach the MCP server at "/mcp"
api = FastAPI(title="LocalKB API & MCP", lifespan=lifespan)
api.mount("/mcp", mcp_app)


class PathTokenGate:
    """ASGI wrapper. When MEMBANNK_PATH_TOKEN is set, only /<token>/... is served (with the
    token stripped before routing); everything else, including /health, returns 404.
    It also serves /mcp directly as /mcp/, so clients are never redirected (a redirect
    would drop the token from the URL)."""

    def __init__(self, app, prefix: str):
        self.app, self.prefix = app, prefix

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            if path != self.prefix and not path.startswith(self.prefix + "/"):
                if scope["type"] == "http":
                    await send({"type": "http.response.start", "status": 404,
                                "headers": [(b"content-type", b"text/plain")]})
                    await send({"type": "http.response.body", "body": b"Not Found"})
                return
            inner = path[len(self.prefix):] or "/"
            if inner == "/mcp":
                inner = "/mcp/"
            scope = dict(scope, path=inner, raw_path=inner.encode())
        await self.app(scope, receive, send)


server_app = PathTokenGate(api, BASE_PATH)


# Pydantic model defining the expected JSON body for POST /ingest requests
class IngestRequest(BaseModel):
    paths: list[str]


@api.post("/ingest")
def api_ingest(req: IngestRequest):
    """Standard HTTP REST endpoint to ingest files, folders, or .zip archives."""
    valid_paths = [
        os.path.expanduser(p) for p in req.paths if os.path.exists(os.path.expanduser(p))
    ]
    if not valid_paths:
        raise HTTPException(status_code=400, detail="No valid local paths provided.")
    try:
        message = run_ingestion_workflows(valid_paths)
        return {"status": "ok", "message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api.get("/search")
def api_search(query: str, limit: int = 3):
    """Standard HTTP REST endpoint for semantic search."""
    with kb_lock:
        emb = shared_state["embeddings"]
        if not emb or not emb.count():
            return {"results": []}
        return {"results": emb.search(query, limit=limit)}


@api.get("/health")
def health():
    """Simple health-check endpoint to verify the server is running."""
    with kb_lock:
        emb = shared_state["embeddings"]
        return {"status": "ok", "indexed_chunks": emb.count() if emb else 0}


def start_tunnel() -> str:
    """Opens an ngrok tunnel to the local server using ngrok's Python SDK (no separate
    ngrok binary needed). Returns the public MCP URL to paste into ChatGPT / Gemini / Claude."""
    import ngrok  # imported lazily: only needed when the tunnel is on

    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    token_file = os.path.expanduser("~/.membannk/ngrok_auth")
    if not token and os.path.exists(token_file):
        with open(token_file) as f:
            token = f.read().strip()
    if not token:
        raise RuntimeError("No ngrok authtoken. Run `membannk --set-ngrok-token <token>` "
                           "or set NGROK_AUTHTOKEN.")
    options = {"authtoken": token}
    domain = os.environ.get("MEMBANNK_NGROK_DOMAIN", "").strip()
    if domain:
        options["domain"] = domain.removeprefix("https://").strip("/")
    listener = ngrok.forward(f"{HOST}:{PORT}", **options)
    return f"{listener.url()}{BASE_PATH}/mcp"


def start_api_server():
    """Runs the FastAPI + MCP web server (default http://127.0.0.1:8000)."""
    uvicorn.run(server_app, host=HOST, port=PORT, log_level="warning")


# ------------------------------------------------------------------------------
# SECTION 5: BACKGROUND WORKER THREADS (Keeping the Desktop UI Responsive)
# ------------------------------------------------------------------------------
# In desktop apps, if you download models or transcribe a video on the main UI
# thread, the macOS spinning beachball appears. QThread runs heavy work in the
# background and uses 'Signal' to safely send updates back to the UI window.

class ModelLoader(QThread):
    """Downloads/loads txtai models in the background right after the window opens."""
    loaded = Signal(object, object, object)  # Emits (embeddings, doc_workflow, media_workflow)
    status = Signal(str)                     # Emits progress text to display in the UI

    def run(self):
        self.status.emit("Loading txtai, FileTask workflows & models...")

        # Import txtai inside the background thread so the window pops open instantly
        from txtai import Embeddings
        from txtai.pipeline import Textractor, Transcription
        from txtai.workflow import Workflow, FileTask

        # Initialize the embeddings database (downloads ~80 MB MiniLM model on first run)
        embeddings = Embeddings(path="sentence-transformers/all-MiniLM-L6-v2", content=True)
        if os.path.exists(INDEX_DIR):
            embeddings.load(INDEX_DIR)  # Reload existing Knowledge Base from disk if present
        with kb_lock:  # Index any conversation checkpoints saved before models were ready
            backfill_checkpoint_index(embeddings)
            try:  # Self-heal: re-index orphans, drop duplicates/orphans
                heal_kb(embeddings)
            except Exception:
                pass  # Healing must never block startup

        # Initialize Docling parser (for documents) and Whisper (for video/audio)
        textractor = Textractor(sections=True, backend="docling")
        transcriber = Transcription("openai/whisper-base")

        # Wrap pipelines in txtai FileTask workflows with regex file filters.
        # `unpack=True` tells txtai to automatically unzip .zip/.tar archives.
        doc_workflow = Workflow([
            FileTask(textractor, r"\.(md|txt|pdf)$", unpack=True)
        ])
        media_workflow = Workflow([
            FileTask(transcriber, r"\.(mp4|mov|mkv|mp3|wav)$", unpack=True)
        ])

        # Notify the main window that everything is loaded and ready
        self.loaded.emit(embeddings, doc_workflow, media_workflow)


class IngestWorker(QThread):
    """Runs file/zip ingestion in the background when you drop files into the window."""
    finished = Signal(str)  # Emits completion message when done

    def __init__(self, file_paths):
        super().__init__()
        self.file_paths = file_paths

    def run(self):
        try:
            msg = run_ingestion_workflows(self.file_paths)
            self.finished.emit(msg)
        except Exception as e:
            self.finished.emit(f"Workflow error: {e}")


# ------------------------------------------------------------------------------
# SECTION 6: MAIN DESKTOP CHAT WINDOW (PySide6 GUI)
# ------------------------------------------------------------------------------
class KBChatWindow(QMainWindow):
    """The standalone macOS window containing the status bar, chat log, and input controls."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MemBannk")
        self.resize(750, 600)
        self.setAcceptDrops(True)  # Allow dragging files/folders onto this window

        # Create the main layout container
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # 1. Top status label
        self.status_label = QLabel("Starting up...")
        layout.addWidget(self.status_label)

        # 2. Middle scrollable chat history area
        self.chat_display = QTextBrowser()
        self.chat_display.setAcceptDrops(False)  # Pass drag events up to QMainWindow
        layout.addWidget(self.chat_display)

        # 3. Bottom horizontal row: [+ Add Files button] [Question input box] [Ask button]
        input_row = QHBoxLayout()

        self.add_btn = QPushButton("+ Add Files / Zip / Videos")
        self.add_btn.setEnabled(False)  # Disabled until models finish loading
        self.add_btn.clicked.connect(self.select_files)
        input_row.addWidget(self.add_btn)

        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText(
            "Drag & drop files, folders, or .zip archives, or ask a question..."
        )
        self.input_box.setEnabled(False)
        self.input_box.returnPressed.connect(self.handle_query)  # Trigger search on Enter key
        input_row.addWidget(self.input_box)

        self.send_btn = QPushButton("Ask")
        self.send_btn.setEnabled(False)
        self.send_btn.clicked.connect(self.handle_query)
        input_row.addWidget(self.send_btn)

        layout.addLayout(input_row)

        # Start loading txtai models in the background right away
        self.loader = ModelLoader()
        self.loader.status.connect(self.on_status)
        self.loader.loaded.connect(self.on_models_ready)
        self.loader.start()

    # --- Drag-and-Drop Event Handlers ---
    def dragEnterEvent(self, event):
        """Accepts the drag hover if it contains local files and models are ready."""
        if event.mimeData().hasUrls() and shared_state["embeddings"] is not None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Extracts local file/folder paths when dropped and starts ingestion."""
        files = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if files:
            self.start_ingestion(files)

    # --- UI Helper & Callback Methods ---
    def append_chat(self, sender: str, html_text: str):
        """Appends a formatted message block to the chat window."""
        self.chat_display.append(f"<p><b>{sender}:</b><br>{html_text}</p><hr>")

    def on_status(self, msg: str):
        """Updates the top status bar and chat log during startup."""
        self.status_label.setText(msg)
        self.append_chat("System", msg)

    def on_models_ready(self, embeddings, doc_workflow, media_workflow):
        """Called once ModelLoader finishes; enables controls and starts the MCP server."""
        with kb_lock:
            shared_state["embeddings"] = embeddings
            shared_state["doc_workflow"] = doc_workflow
            shared_state["media_workflow"] = media_workflow

        # Start FastAPI + MCP server in a background daemon thread (auto-closes when app exits)
        threading.Thread(target=start_api_server, daemon=True).start()

        public_note = ""
        if os.environ.get("MEMBANNK_TUNNEL") == "1":
            try:
                public_url = start_tunnel()
                print(f"MemBannk public MCP URL: {public_url}", flush=True)
                public_note = (f"<b>Public MCP URL (keep it secret):</b> "
                               f"<code>{public_url}</code><br>")
            except Exception as e:
                print(f"MemBannk: ngrok tunnel failed: {e}", flush=True)
                public_note = f"<b>ngrok tunnel failed:</b> {e}<br>"

        # Enable the UI buttons and text box
        self.add_btn.setEnabled(True)
        self.input_box.setEnabled(True)
        self.send_btn.setEnabled(True)

        self.status_label.setText(f"Ready | MCP: {MCP_URL} | REST: /ingest, /search")
        self.append_chat(
            "System",
            "Ready! Drag & drop files, folders, or <b>.zip</b> archives into this window.<br>"
            + public_note +
            f"<b>MCP Endpoint:</b> <code>{MCP_URL}</code> "
            "(tools: <code>resume</code>, <code>save_context</code>, <code>list_topics</code>, "
            "<code>search_kb</code>, <code>ingest_paths</code>, <code>kb_stats</code>)<br>"
            "<b>REST Endpoints:</b> <code>POST /ingest</code>, <code>GET /search</code>, <code>GET /health</code>",
        )

    def select_files(self):
        """Opens the native macOS Finder dialog to choose files or .zip archives."""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Markdown, PDFs, Zip Archives, or Videos",
            "",
            "Supported Files (*.md *.txt *.pdf *.zip *.mp4 *.mov *.mkv *.mp3 *.wav)",
        )
        if files:
            self.start_ingestion(files)

    def start_ingestion(self, files: list[str]):
        """Disables the add button and launches IngestWorker in the background."""
        self.add_btn.setEnabled(False)
        self.status_label.setText(f"Ingesting {len(files)} item(s)...")
        self.append_chat("System", f"Ingesting {len(files)} item(s) via txtai FileTask workflow...")

        self.worker = IngestWorker(files)
        self.worker.finished.connect(self.on_ingest_done)
        self.worker.start()

    def on_ingest_done(self, message: str):
        """Re-enables the add button and displays the ingestion summary."""
        self.add_btn.setEnabled(True)
        self.status_label.setText(f"Ready | MCP: {MCP_URL} | REST: /ingest, /search")
        self.append_chat("System", message)

    def handle_query(self):
        """Runs a semantic search on the user's typed question and shows top 3 matches."""
        query = self.input_box.text().strip()
        if not query:
            return

        self.input_box.clear()
        self.append_chat("You", query)

        # Safely query the shared txtai embeddings database
        with kb_lock:
            emb = shared_state["embeddings"]
            if not emb or not emb.count():
                self.append_chat(
                    "KB", "Knowledge Base is empty. Drag & drop files or a .zip archive first."
                )
                return
            results = emb.search(query, limit=3)

        # Format each search hit with its similarity score, source name, and text snippet
        formatted = []
        for r in results:
            snippet = r["text"].replace("\n", " ")[:350]
            formatted.append(f"<b>[{r['score']:.2f}] {r['source']}</b><br><i>{snippet}...</i>")

        self.append_chat("KB", "<br><br>".join(formatted))


# ------------------------------------------------------------------------------
# SECTION 7: APPLICATION ENTRY POINT
# ------------------------------------------------------------------------------
def main():
    # Create the Qt application, show our main window, and start the event loop
    app = QApplication(sys.argv)
    window = KBChatWindow()
    window.show()
    window.raise_()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
