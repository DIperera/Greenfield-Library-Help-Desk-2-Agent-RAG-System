"""
main.py - FastAPI app for the 2-agent Library RAG system.

Flow for POST /api/chat
    Student Agent.plan()  --(handoff packet)-->  Librarian Agent.decide()
            ^                                            |
            +------ Student Agent.compose() <-- decision-+
If the Student Agent can answer alone (reading lists, recommendations, own loans),
the Librarian Agent is skipped.

Run (from the backend/ folder):   uvicorn main:app --reload --port 8000
Then open http://localhost:8000   (the frontend is served from ../frontend)
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Allow both "uvicorn main:app" (inside backend/) and "uvicorn backend.main:app" (project root).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import rag_store  # noqa: E402
from librarian_agent import LibrarianAgent  # noqa: E402
from student_agent import StudentAgent  # noqa: E402

FRONTEND_DIR = rag_store.BASE_DIR / "frontend"
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.time()
    store = rag_store.get_store()               # builds / loads Chroma collections
    STATE["student"] = StudentAgent()
    STATE["librarian"] = LibrarianAgent()
    STATE["counts"] = {n: c.count() for n, c in store.collections.items()}
    print(f"[startup] RAG ready in {time.time() - t0:.1f}s -> {STATE['counts']}")
    yield


app = FastAPI(title="Library 2-Agent RAG", version="1.0.0", lifespan=lifespan)

# Allows opening frontend/index.html directly from disk (file://) or another port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    student_id: str | None = None
    history: list[Turn] = Field(default_factory=list)


def _source(c: dict[str, Any]) -> dict[str, Any]:
    m = c["metadata"]
    label = m.get("book_id") or m.get("module") or m.get("section", "")
    if m.get("kind") == "student_profile":
        label = "Your profile"
    return {"id": c["id"], "source": m.get("source"), "kind": m.get("kind"),
            "label": f"{label}" + (f" - {m['title']}" if m.get("title") else ""),
            "score": c.get("score")}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "chat_model": rag_store.CHAT_MODEL,
        "embedding_model": f"{rag_store.EMBED_MODEL} ({rag_store.EMBED_DIM}d)",
        "reference_date": rag_store.REFERENCE_DATE,
        "collections": STATE.get("counts", {}),
    }


@app.get("/api/students")
def students() -> list[dict[str, str]]:
    """Demo sign-in list (the sample dataset's student profiles)."""
    idx = rag_store.get_store().student_index
    return [{"id": sid, "name": name} for sid, name in sorted(idx.items(), key=lambda kv: kv[1])]


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    student: StudentAgent = STATE["student"]
    librarian: LibrarianAgent = STATE["librarian"]
    store = rag_store.get_store()

    sid = (req.student_id or "").strip().upper() or None
    if sid and sid not in store.student_index:
        raise HTTPException(404, f"Unknown student ID {sid}")
    history = [t.model_dump() for t in req.history]
    trace: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        plan, s_chunks = student.plan(req.message, sid, history)
        trace.append({"agent": "Student Agent", "step": "plan",
                      "detail": {"needs_librarian": plan.needs_librarian, "action": plan.action,
                                 "book_ids": plan.book_ids},
                      "sources": [_source(c) for c in s_chunks]})

        librarian_out = None
        if plan.needs_librarian:
            trace.append({"agent": "Student Agent", "step": "handoff",
                          "detail": {"action": plan.action, "book_ids": plan.book_ids,
                                     "question": plan.handoff_question,
                                     "student_facts": plan.student_facts}})
            decision, l_chunks = librarian.decide(
                student_id=sid, action=plan.action, book_ids=plan.book_ids,
                question=plan.handoff_question or req.message,
                student_facts=plan.student_facts, original_message=req.message,
            )
            librarian_out = decision.model_dump()
            trace.append({"agent": "Librarian Agent", "step": "decide", "detail": librarian_out,
                          "sources": [_source(c) for c in l_chunks]})
            answer = student.compose(req.message, sid, plan, librarian_out, history)
            trace.append({"agent": "Student Agent", "step": "compose", "detail": {}})
        else:
            answer = plan.direct_answer or "Sorry, I couldn't work that out. Could you rephrase?"
    except HTTPException:
        raise
    except Exception as exc:  # Gemini errors, quota, network...
        raise HTTPException(502, f"Agent pipeline failed: {type(exc).__name__}: {exc}") from exc

    # Final privacy guard on everything we return.
    answer = rag_store.redact_other_students(answer, sid)
    return {
        "answer": answer,
        "handled_by": "Student Agent + Librarian Agent" if librarian_out else "Student Agent",
        "librarian": librarian_out,
        "trace": trace,
        "elapsed_s": round(time.time() - t0, 2),
    }


@app.post("/api/reindex")
def reindex() -> dict[str, Any]:
    """Re-embed the data files (only needed if you edited them while the server runs)."""
    store = rag_store.get_store()
    STATE["counts"] = store.build()
    return {"status": "ok", "collections": STATE["counts"]}


# Serve the plain HTML/CSS/JS frontend at "/" (mounted last so /api/* wins).
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
