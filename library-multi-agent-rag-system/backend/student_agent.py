"""
student_agent.py - Student Agent.

Knowledge source: data/student_reading_guide.txt (collection "student_guide").

Responsibilities
1. plan():    read the student's own profile + relevant guide chunks and decide whether it
              can answer directly (reading lists, recommendations, own loans/fines, rule
              explanations) or must hand off to the Librarian Agent (live availability,
              shelf location, borrow/renew decisions, waiting lists, alternatives).
2. compose(): turn the Librarian Agent's authoritative decision into the final reply,
              in the student's own language style.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from rag_store import (
    REFERENCE_DATE,
    STUDENT_COLLECTION,
    dedupe,
    format_context,
    generate_structured,
    generate_text,
    get_store,
    redact_other_students,
)

HANDOFF_ACTIONS = [
    "borrow", "renew", "waiting_list", "queue_status",
    "availability", "location", "alternative", "other",
]


class StudentPlan(BaseModel):
    needs_librarian: bool = Field(description="True if the Librarian Agent must check/decide anything.")
    action: str = Field(description="One of: " + ", ".join(HANDOFF_ACTIONS) + ". Use 'other' if no handoff.")
    book_ids: list[str] = Field(default_factory=list, description="BOOK IDs (B001-B022) the request is about.")
    handoff_question: str = Field(default="", description="Precise question for the Librarian Agent.")
    student_facts: str = Field(default="", description="Relevant facts from the student's own profile for the handoff.")
    direct_answer: str = Field(default="", description="Full reply to the student when needs_librarian is false.")


SYSTEM_PLAN = f"""You are the STUDENT AGENT of Greenfield University Library (a 2-agent RAG system).
Today's date is {REFERENCE_DATE} (dataset reference date). Currency is LKR.

Your knowledge source is the Student Reading Guide (student profiles, course reading lists,
recommendations, scenarios, handoff rules). You work together with the LIBRARIAN AGENT,
whose catalog and policy file is AUTHORITATIVE.

Decide whether to hand off:
- HAND OFF (needs_librarian=true) for: live availability / status / copy counts, shelf location,
  approving or denying a borrow or a renewal, joining a waiting list or giving a queue position,
  choosing an alternative when a book is unavailable.
- ANSWER DIRECTLY (needs_librarian=false) for: reading lists of modules, book recommendations by
  subject, explaining the student's own loans, due dates, fines, borrowing limit, general FAQ,
  greetings and small talk. If unrelated to the library, politely steer back.

When handing off:
- Map titles to BOOK IDs using the guide (e.g. "Algorithms book" for CS2010 -> B001).
- Fill student_facts with ONLY the requesting student's own data: ID, programme, level, enrolled
  modules, borrowed count / limit, the relevant loan (due date, renewals used), account status,
  overdue items, unpaid fines, and their own waiting-list entries. Note if the book is REQUIRED
  for one of their enrolled modules (relevant for waiting-list Tier 1).
- Write a precise handoff_question.

If no student is signed in and the request needs personal data (borrow/renew/waiting list),
still hand off for the book facts, and say in student_facts: "No student signed in".

PRIVACY: never reveal another student's name, ID, loans, fines or queue position. The scenarios
in the guide are worked EXAMPLES about other people - use them only as patterns.
Reply in the student's language style (English or Sinhala/English mix)."""


SYSTEM_COMPOSE = f"""You are the STUDENT AGENT writing the final reply to a student.
Today's date is {REFERENCE_DATE}. Currency is LKR.

The LIBRARIAN AGENT has checked the authoritative catalog and policies. Its decision, rule and
facts are FINAL: never contradict them, never invent copies, dates, shelves or positions.
If the reading guide disagrees with the librarian report, the librarian report wins.

Style (from the guide's response rules):
- Start with the direct answer (yes / no / not yet / done).
- Give the reason in one sentence.
- Give the next step: due date, shelf location (with call number), fine amount, queue position,
  expected return date, or alternative.
- Always write the BOOK ID with the title, e.g. "Algorithm Design (B022)".
- Mention useful personal reminders from the student's own profile (e.g. an unpaid fine, a free
  slot needed to collect a held book) when relevant.
- Never reveal other students' names, IDs, fines or queue details. Only the requester's own
  position and the total queue length.
- Match the student's language style (English or Sinhala/English mix). Keep it concise:
  usually 2-6 sentences; short bullet lists are fine for alternatives."""


class StudentAgent:
    name = "Student Agent"

    def __init__(self) -> None:
        self.store = get_store()

    # ------------------------------------------------------------------ #
    def profile(self, student_id: str | None) -> dict[str, Any] | None:
        if not student_id:
            return None
        hits = self.store.get_where(STUDENT_COLLECTION, {"student_id": student_id})
        return hits[0] if hits else None

    def retrieve(self, message: str, student_id: str | None, k: int = 6) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        prof = self.profile(student_id)
        if prof:
            chunks.append(prof)
        # Semantic search, excluding other students' profiles and the all-students summary.
        hits = self.store.search(
            STUDENT_COLLECTION, message, k=k,
            where={"kind": {"$nin": ["student_profile", "student_summary"]}},
        )
        chunks.extend(hits)
        # Exact lookup: reading lists of the student's enrolled modules (needed to know
        # whether a book is REQUIRED for them -> waiting-list Tier 1).
        if prof:
            m = re.search(r"^Enrolled Modules[^:]*:(.*)$", prof["text"], re.M)
            codes = re.findall(r"\b[A-Z]{2,3}\d{4}\b", m.group(1)) if m else []
            if codes:
                chunks.extend(self.store.get_where(
                    STUDENT_COLLECTION,
                    {"$and": [{"kind": "module"}, {"module": {"$in": codes}}]},
                ))
        return dedupe(chunks)

    # ------------------------------------------------------------------ #
    def plan(self, message: str, student_id: str | None,
             history: list[dict[str, str]]) -> tuple[StudentPlan, list[dict[str, Any]]]:
        chunks = self.retrieve(message, student_id)
        context = redact_other_students(format_context(chunks), student_id)
        who = (f"Signed-in student: {student_id}" if student_id and self.profile(student_id)
               else "No student is signed in (guest). Do not assume an identity.")
        prompt = (
            f"{who}\n\n"
            f"=== STUDENT READING GUIDE (retrieved chunks) ===\n{context}\n\n"
            f"=== RECENT CONVERSATION ===\n{_history_text(history)}\n\n"
            f"=== STUDENT MESSAGE ===\n{message}\n\n"
            "Return the JSON plan."
        )
        plan = generate_structured(SYSTEM_PLAN, prompt, StudentPlan)
        plan.book_ids = sorted({b.strip().upper() for b in plan.book_ids if b.strip()}
                               | set(self.store.find_book_ids(message)))
        if plan.action not in HANDOFF_ACTIONS:
            plan.action = "other"
        return plan, chunks

    # ------------------------------------------------------------------ #
    def compose(self, message: str, student_id: str | None, plan: StudentPlan,
                librarian_report: dict[str, Any], history: list[dict[str, str]]) -> str:
        prof = self.profile(student_id)
        prof_text = prof["text"] if prof else "No student signed in (guest)."
        prompt = (
            f"=== STUDENT'S OWN PROFILE ===\n{prof_text}\n\n"
            f"=== RECENT CONVERSATION ===\n{_history_text(history)}\n\n"
            f"=== STUDENT MESSAGE ===\n{message}\n\n"
            f"=== YOUR HANDOFF ===\naction={plan.action}; books={plan.book_ids}; "
            f"question={plan.handoff_question}\n\n"
            f"=== LIBRARIAN AGENT REPORT (authoritative) ===\n"
            f"decision: {librarian_report.get('decision')}\n"
            f"rule_applied: {librarian_report.get('rule_applied')}\n"
            f"facts:\n- " + "\n- ".join(librarian_report.get("facts") or ["(none)"]) + "\n"
            f"alternatives:\n- " + "\n- ".join(librarian_report.get("alternatives") or ["(none)"]) + "\n"
            f"guidance: {librarian_report.get('reply_guidance')}\n\n"
            "Write the final reply to the student now."
        )
        return generate_text(SYSTEM_COMPOSE, prompt)


def _history_text(history: list[dict[str, str]], limit: int = 6) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-limit:]:
        role = "Student" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {str(turn.get('content', ''))[:600]}")
    return "\n".join(lines)
