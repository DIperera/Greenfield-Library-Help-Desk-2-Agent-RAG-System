"""
rag_store.py - ChromaDB vector store backed by Gemini embeddings.

* One persistent ChromaDB client (./chroma_db) with two collections:
    - "student_guide"    <- data/student_reading_guide.txt         (Student Agent)
    - "library_catalog"  <- data/library_catalog_and_policies.txt  (Librarian Agent)
* A custom GeminiEmbeddingFunction is attached to every collection, so ChromaDB
  never downloads its default ONNX model (all-MiniLM-L6-v2).
* Documents are embedded with task_type=RETRIEVAL_DOCUMENT and queries with
  task_type=RETRIEVAL_QUERY, always with the SAME model and dimensionality.
* Chunking follows the structural markers in the data files
  (SECTION / BOOK ID: / STUDENT ID: / MODULE: / SCENARIO / Waiting list for ...),
  and each chunk carries metadata (book_id, student_id, module, kind) so agents
  can do exact lookups in addition to semantic search.
* Collections are rebuilt automatically when a source file changes (SHA-256 check).
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent          # library-2agent-rag/
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("GEMINI_EMBED_DIM", "768"))
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Tried in order if the main model is overloaded (503), unavailable (404) or has used its
# daily free-tier quota (free tier = ~20 requests/day PER MODEL, so a chain multiplies it).
FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS",
    "gemini-3.5-flash-lite,gemini-3.7-flash,gemini-3.8-flash,gemini-3.1-flash-lite",
).split(",") if m.strip()]
REFERENCE_DATE = os.getenv("REFERENCE_DATE", "2026-12-01")

STUDENT_FILE = DATA_DIR / "student_reading_guide.txt"
CATALOG_FILE = DATA_DIR / "library_catalog_and_policies.txt"

STUDENT_COLLECTION = "student_guide"
CATALOG_COLLECTION = "library_catalog"

MAX_CHUNK_CHARS = 2200
# Free tier counts every text in a batch as one request (limit 100/min), so keep batches
# small; _with_retries() waits out any 429. First index build takes ~1-2 min, then it's cached.
EMBED_BATCH = int(os.getenv("GEMINI_EMBED_BATCH", "20"))

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Put it in library-2agent-rag/.env")

_client = genai.Client(api_key=GEMINI_API_KEY)


def get_genai_client() -> genai.Client:
    """Single shared google-genai client (used by both agents)."""
    return _client


# --------------------------------------------------------------------------- #
# Gemini embedding function for ChromaDB
# --------------------------------------------------------------------------- #
class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding function that calls the Gemini embeddings API.

    ChromaDB calls this for `add`/`upsert` (documents) and for `query_texts`.
    We pass the task type explicitly so documents and queries are embedded
    with the right asymmetric task while sharing the same model + dimension.
    """

    def __init__(self, task_type: str = "RETRIEVAL_DOCUMENT",
                 model: str = EMBED_MODEL, dim: int = EMBED_DIM) -> None:
        self.task_type = task_type
        self.model = model
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (Chroma API name)
        texts = list(input)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start:start + EMBED_BATCH]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        def _call():
            result = _client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=self.task_type,
                    output_dimensionality=self.dim,
                ),
            )
            return [list(e.values) for e in result.embeddings]
        return _with_retries(_call, retries=6)


# Same model/dim for both; only the task type differs.
DOC_EMBEDDER = GeminiEmbeddingFunction("RETRIEVAL_DOCUMENT")
QUERY_EMBEDDER = GeminiEmbeddingFunction("RETRIEVAL_QUERY")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


SECTION_RE = re.compile(r"^={20,}\s*\n(SECTION \d+:[^\n]*)\n={20,}\s*$", re.M)
RULE_LINE_RE = re.compile(r"^-{20,}\s*$", re.M)
RECORD_START_RE = re.compile(
    r"^(BOOK ID: |STUDENT ID: |MODULE: |SCENARIO \d+|Waiting list for |"
    r"Titles with NO waiting list|\d+\.\d+ [A-Z])",
    re.M,
)
BOOK_ID_RE = re.compile(r"\bB0\d{2}\b")
STUDENT_ID_RE = re.compile(r"\bSTU-\d{4}-\d{4}\b")


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split oversize text on blank lines, keeping pieces under `limit`."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) + 2 > limit:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


def _meta_for(text: str, section: str, source: str) -> dict[str, Any]:
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    meta: dict[str, Any] = {"source": source, "section": section, "kind": "text"}

    if first.startswith("BOOK ID:"):
        meta["kind"] = "book"
        meta["book_id"] = first.split(":", 1)[1].strip()
        m = re.search(r"^Title: (.+)$", text, re.M)
        if m:
            meta["title"] = m.group(1).strip()
    elif first.startswith("STUDENT ID:"):
        meta["kind"] = "student_profile"
        meta["student_id"] = first.split(":", 1)[1].strip()
        m = re.search(r"^Name: (.+)$", text, re.M)
        if m:
            meta["student_name"] = m.group(1).strip()
    elif first.startswith("MODULE:"):
        meta["kind"] = "module"
        meta["module"] = first.split(":", 1)[1].strip().split()[0]
    elif first.startswith("SCENARIO"):
        meta["kind"] = "scenario"
    elif first.startswith("Waiting list for"):
        meta["kind"] = "waiting_list"
        m = BOOK_ID_RE.search(first)
        if m:
            meta["book_id"] = m.group(0)
    elif "QUICK LOOKUP: STUDENT BORROWING SUMMARY" in text:
        meta["kind"] = "student_summary"

    # Every book ID mentioned, as a space-padded string (Chroma metadata must be scalar).
    ids = sorted(set(BOOK_ID_RE.findall(text)))
    if ids:
        meta["mentions"] = " " + " ".join(ids) + " "
    return meta


def chunk_file(path: Path, source: str) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    raw = raw.replace("\r\n", "\n")

    # Split into (section_title, body) pairs; text before SECTION 1 is the preamble.
    pieces: list[tuple[str, str]] = []
    matches = list(SECTION_RE.finditer(raw))
    preamble = raw[: matches[0].start()] if matches else raw
    pieces.append(("FILE OVERVIEW", preamble))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        pieces.append((m.group(1).strip(), raw[m.end():end]))

    chunks: list[Chunk] = []
    for section, body in pieces:
        body = RULE_LINE_RE.sub("", body).replace("=" * 80, "")
        starts = [m.start() for m in RECORD_START_RE.finditer(body)]
        blocks: list[str] = []
        if not starts:
            blocks = [body]
        else:
            if body[: starts[0]].strip():
                blocks.append(body[: starts[0]])
            for i, s in enumerate(starts):
                e = starts[i + 1] if i + 1 < len(starts) else len(body)
                blocks.append(body[s:e])

        for block in blocks:
            block = re.sub(r"\n{3,}", "\n\n", block).strip()
            if len(block) < 40:
                continue
            for j, part in enumerate(_split_long(block)):
                text = f"[{source} | {section}]\n{part}"
                meta = _meta_for(part, section, source)
                cid = f"{source}-{len(chunks):03d}" + (f"-{j}" if j else "")
                chunks.append(Chunk(cid, text, meta))
    return chunks


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RAGStore:
    def __init__(self) -> None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        self.collections: dict[str, Any] = {}
        self.catalog_index: dict[str, str] = {}      # book_id -> title
        self.student_index: dict[str, str] = {}      # student_id -> name

    # -- indexing ---------------------------------------------------------- #
    def _signature(self, path: Path) -> str:
        return f"{_file_hash(path)}|{EMBED_MODEL}|{EMBED_DIM}"

    def _load_collection(self, name: str, path: Path, source: str) -> int:
        sig = self._signature(path)
        coll = self.client.get_or_create_collection(
            name=name,
            embedding_function=DOC_EMBEDDER,
            metadata={"hnsw:space": "cosine"},
        )
        if (coll.metadata or {}).get("signature") == sig and coll.count() > 0:
            self.collections[name] = coll
            return coll.count()

        # (Re)build: source changed or first run.
        self.client.delete_collection(name)
        coll = self.client.create_collection(
            name=name,
            embedding_function=DOC_EMBEDDER,
            metadata={"hnsw:space": "cosine", "signature": sig},
        )
        chunks = chunk_file(path, source)
        coll.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        self.collections[name] = coll
        return len(chunks)

    def build(self) -> dict[str, int]:
        counts = {
            STUDENT_COLLECTION: self._load_collection(STUDENT_COLLECTION, STUDENT_FILE, "student_reading_guide"),
            CATALOG_COLLECTION: self._load_collection(CATALOG_COLLECTION, CATALOG_FILE, "library_catalog_and_policies"),
        }
        self._build_indexes()
        return counts

    def _build_indexes(self) -> None:
        books = self.collections[CATALOG_COLLECTION].get(where={"kind": "book"}, include=["metadatas"])
        self.catalog_index = {m["book_id"]: m.get("title", "") for m in books["metadatas"]}
        studs = self.collections[STUDENT_COLLECTION].get(where={"kind": "student_profile"}, include=["metadatas"])
        self.student_index = {m["student_id"]: m.get("student_name", "") for m in studs["metadatas"]}

    # -- retrieval --------------------------------------------------------- #
    def search(self, collection: str, query: str, k: int = 6,
               where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Semantic search. The query is embedded with QUERY_EMBEDDER (same model/dim)."""
        coll = self.collections[collection]
        q_emb = QUERY_EMBEDDER([query])
        res = coll.query(query_embeddings=q_emb, n_results=k, where=where,
                         include=["documents", "metadatas", "distances"])
        out = []
        for i, cid in enumerate(res["ids"][0]):
            out.append({
                "id": cid,
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": round(1 - res["distances"][0][i], 4),
            })
        return out

    def get_where(self, collection: str, where: dict[str, Any]) -> list[dict[str, Any]]:
        """Exact metadata lookup (no embedding call)."""
        res = self.collections[collection].get(where=where, include=["documents", "metadatas"])
        return [{"id": cid, "text": res["documents"][i], "metadata": res["metadatas"][i], "score": 1.0}
                for i, cid in enumerate(res["ids"])]

    def find_book_ids(self, text: str) -> list[str]:
        """Book IDs mentioned explicitly (B001) or by title keywords."""
        found = set(BOOK_ID_RE.findall(text.upper()))
        low = text.lower()
        for bid, title in self.catalog_index.items():
            short = re.split(r"[:(]", title)[0].strip().lower()
            if short and short in low:
                found.add(bid)
        return sorted(found)


_store: RAGStore | None = None


def get_store() -> RAGStore:
    global _store
    if _store is None:
        _store = RAGStore()
        _store.build()
    return _store


def format_context(chunks: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(f"(chunk {c['id']})\n{c['text']}" for c in chunks)


def dedupe(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for c in chunks:
        if c["id"] not in seen:
            seen.add(c["id"])
            out.append(c)
    return out


# --------------------------------------------------------------------------- #
# Privacy: hide other students' identities from agent context and answers
# --------------------------------------------------------------------------- #
_ID_WITH_NAME_RE = re.compile(r"\bSTU-\d{4}-\d{4}\b(?:\s*\(([^)]*)\))?")


def redact_other_students(text: str, allowed_id: str | None) -> str:
    """Replace any student ID (and the name after it) that isn't the requester's,
    plus the known names of other students, with a neutral placeholder."""
    store = get_store()

    def _sub(m: re.Match) -> str:
        sid = m.group(0)[:13]                     # "STU-YYYY-NNNN"
        return m.group(0) if sid == allowed_id else "[another member]"

    text = _ID_WITH_NAME_RE.sub(_sub, text)
    for sid, name in store.student_index.items():
        if sid == allowed_id or not name:
            continue
        text = re.sub(rf"\b{re.escape(name)}\b", "[another student]", text)
        for part in name.split():
            if len(part) > 3:
                text = re.sub(rf"\b{re.escape(part)}\b", "[another student]", text)
    return text


# --------------------------------------------------------------------------- #
# Gemini generation helpers (shared by both agents)
# --------------------------------------------------------------------------- #
def _with_retries(fn, retries: int = 4):
    """Retry transient Gemini errors. On 429 (free-tier rate limit) wait the delay the
    API suggests ("Please retry in 27.2s"); otherwise use exponential backoff."""
    delay = 1.5
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            code = getattr(exc, "code", None)
            if attempt == retries - 1 or code in (400, 401, 403, 404):
                raise
            if code == 429 and "PerDay" in str(exc):
                raise                      # daily quota: waiting won't help, try another model
            wait = delay
            if code == 429:
                m = re.search(r"retry in ([\d.]+)s", str(exc))
                wait = float(m.group(1)) + 1 if m else 30.0
                print(f"[gemini] rate limited, waiting {wait:.0f}s ...")
            time.sleep(wait)
            delay *= 2


def _generate(system: str, prompt: str, config_extra: dict[str, Any], temperature: float):
    """generate_content with retries, falling back to FALLBACK_MODELS on 503/404."""
    last_exc: Exception | None = None
    for model in [CHAT_MODEL, *FALLBACK_MODELS]:
        def _call(model=model):
            return _client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system, temperature=temperature, **config_extra),
            )
        try:
            return _with_retries(_call, retries=3)
        except Exception as exc:
            last_exc = exc
            code = getattr(exc, "code", None)
            daily_quota = code == 429 and "PerDay" in str(exc)
            if code not in (503, 404, 500) and not daily_quota:
                raise
            why = "daily free-tier quota used up" if daily_quota else f"unavailable ({code})"
            print(f"[gemini] {model} {why}, trying fallback ...")
    raise last_exc  # type: ignore[misc]


def generate_structured(system: str, prompt: str, schema, temperature: float = 0.1):
    """Ask Gemini for JSON matching a Pydantic `schema`; returns a schema instance."""
    resp = _generate(system, prompt, {"response_mime_type": "application/json",
                                      "response_schema": schema}, temperature)
    if isinstance(resp.parsed, schema):
        return resp.parsed
    return schema.model_validate_json(resp.text or "{}")


def generate_text(system: str, prompt: str, temperature: float = 0.3) -> str:
    return (_generate(system, prompt, {}, temperature).text or "").strip()


if __name__ == "__main__":
    s = get_store()
    print({n: c.count() for n, c in s.collections.items()})
    for hit in s.search(CATALOG_COLLECTION, "renewal denied because someone is waiting", k=3):
        print(hit["score"], hit["id"], hit["metadata"].get("kind"), hit["text"][:90].replace("\n", " "))
