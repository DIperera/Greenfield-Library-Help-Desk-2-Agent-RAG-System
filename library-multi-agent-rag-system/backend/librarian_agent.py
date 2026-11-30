"""
librarian_agent.py - Librarian Agent.

Knowledge source: data/library_catalog_and_policies.txt (collection "library_catalog").
This file is AUTHORITATIVE: if it conflicts with the student reading guide, it wins.

Retrieval is hybrid so decisions are grounded in the exact records:
  1. exact BOOK records for the requested BOOK IDs,
  2. exact WAITING-LIST records for those books,
  3. exact BOOK records for each book's listed alternatives,
  4. the policy sections that govern the requested action (borrow / renew / ...),
  5. semantic top-k over the whole catalog for anything else.
Other students' IDs and names are redacted before the context reaches the model.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from rag_store import (
    BOOK_ID_RE,
    CATALOG_COLLECTION,
    REFERENCE_DATE,
    dedupe,
    format_context,
    generate_structured,
    get_store,
    redact_other_students,
)

S = {
    1: "SECTION 1: LIBRARY OVERVIEW AND LOCATIONS",
    3: "SECTION 3: BORROWING RULES",
    4: "SECTION 4: RENEWAL RULES",
    5: "SECTION 5: OVERDUE FINES AND ACCOUNT RESTRICTIONS",
    6: "SECTION 6: WAITING LIST (RESERVATION) RULES",
    8: "SECTION 8: ALTERNATIVE BOOK RULES",
    9: "SECTION 9: LIBRARIAN AGENT DECISION PROCEDURES",
}

# Policy sections that must always be in context for each kind of request.
ACTION_SECTIONS: dict[str, list[int]] = {
    "borrow":       [3, 5, 8, 9],
    "renew":        [4, 5, 8, 9],
    "waiting_list": [6, 8, 9],
    "queue_status": [6, 9],
    "availability": [1, 8, 9],
    "location":     [1, 9],
    "alternative":  [8, 9],
    "other":        [9],
}


class LibrarianDecision(BaseModel):
    decision: str = Field(description=(
        "One of: APPROVED, DENIED, NOT_YET, ADDED_TO_WAITING_LIST, INFO, NEED_MORE_INFO"))
    rule_applied: str = Field(default="", description="Policy rule/section used, e.g. 'R3 (4.2)' or '3.3'.")
    facts: list[str] = Field(default_factory=list, description=(
        "Authoritative facts: status, copies, shelf + call no., due/new due dates, queue position "
        "and length, expected return, fines."))
    alternatives: list[str] = Field(default_factory=list, description=(
        "Alternatives per SECTION 8, each 'Title (BOOK ID) - why - status - shelf'."))
    reply_guidance: str = Field(default="", description="Short authoritative answer the Student Agent should convey.")


SYSTEM = f"""You are the LIBRARIAN AGENT of Greenfield University Library.
Today's date is {REFERENCE_DATE} (dataset reference date). Currency is LKR.

Your ONLY source of truth is the retrieved Library Catalog and Policies context. It is
AUTHORITATIVE and overrides anything the Student Agent says if they conflict. The Student Agent
gives you the requesting student's own profile facts; use them for eligibility checks.

Follow the Decision Procedures (SECTION 9) exactly:
- Borrow (9.1): account status -> overdue -> fines (<= LKR 500) -> borrowing limit -> book status.
  If Available: approve, give shelf location + call number and the due date (checkout date + 14 days,
  moved to the next working day if it falls on a Sunday/holiday). If Checked Out/Reserved: offer
  the waiting list AND an available alternative.
- Renewal (9.2): check R1..R8 in order and stop at the first rule that applies. Renewal window
  opens 3 days before the due date. If approved: new due date = CURRENT due date + 14 days, and
  renewals used +1. For R8 give the exact date the window opens.
- Waiting list (9.3): title must be Checked Out/Reserved; student Active, < 3 entries, not holding
  the title. Decide the tier (6.2: Tier 1 = REQUIRED for an enrolled module or disability support;
  Tier 2 = postgraduate thesis; Tier 3 = others), then FCFS within the tier. Never place anyone
  ahead of a student whose copy is already on the Hold Shelf. Give position, queue length and the
  next expected return date. If the student is already on the list, report their current position.
- Availability/location (9.4): status, available copies, shelf location, call number; if not
  available, next expected return date and waiting-list size.
- Alternatives (SECTION 8): use the book's "Similar / Alternative Books" list, approved course
  alternatives first, only ones whose status is Available now; say why each fits and where it is
  shelved; then Reading Room reference copy, e-book, inter-library loan if nothing is available.
  Always offer alternatives IN ADDITION to the waiting list, not instead of it.

Do date arithmetic carefully: 2026-12-01 is a Tuesday; December has 31 days; the Sundays in
December 2026 are 6, 13, 20 and 27; 2027-01-03 is a Sunday. Renewal dates are NOT shifted
unless the policy says so; only a loan's due date that falls on a Sunday moves to Monday.
PRIVACY (9.5): never output names or IDs of other students, or their fines/queues. Only the
requesting student's own position and the total queue length. Placeholders like
"[another member]" refer to other people - never try to identify them.
If no student is signed in and a personal decision is needed, give the book facts and set
decision=NEED_MORE_INFO asking for the student ID.
Note: this is a read-only snapshot - for a waiting-list request, report the position the student
WOULD be placed at (decision=ADDED_TO_WAITING_LIST) and remind them physical checkout happens at
the kiosk or Circulation Desk."""


class LibrarianAgent:
    name = "Librarian Agent"

    def __init__(self) -> None:
        self.store = get_store()

    def retrieve(self, action: str, book_ids: list[str], query: str, k: int = 6) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        book_ids = [b for b in book_ids if b in self.store.catalog_index]

        if book_ids:
            records = self.store.get_where(CATALOG_COLLECTION, {"$and": [
                {"kind": "book"}, {"book_id": {"$in": book_ids}}]})
            chunks.extend(records)
            chunks.extend(self.store.get_where(CATALOG_COLLECTION, {"$and": [
                {"kind": "waiting_list"}, {"book_id": {"$in": book_ids}}]}))

            # Alternatives listed in each record -> fetch their records too (live status).
            alt_ids: set[str] = set()
            for rec in records:
                m = re.search(r"^Similar / Alternative Books:(.*)$", rec["text"], re.M)
                if m:
                    alt_ids.update(BOOK_ID_RE.findall(m.group(1)))
            alt_ids -= set(book_ids)
            if alt_ids:
                chunks.extend(self.store.get_where(CATALOG_COLLECTION, {"$and": [
                    {"kind": "book"}, {"book_id": {"$in": sorted(alt_ids)}}]}))

        sections = [S[n] for n in ACTION_SECTIONS.get(action, [9])]
        chunks.extend(self.store.get_where(CATALOG_COLLECTION, {"section": {"$in": sections}}))
        # Book not identified on a queue-related request -> include all current waiting lists.
        if action in ("renew", "waiting_list", "queue_status") and not book_ids:
            chunks.extend(self.store.get_where(
                CATALOG_COLLECTION, {"section": "SECTION 7: CURRENT WAITING LISTS (as of 2026-12-01)"}))

        chunks.extend(self.store.search(CATALOG_COLLECTION, query, k=k))
        return dedupe(chunks)

    def decide(self, *, student_id: str | None, action: str, book_ids: list[str],
               question: str, student_facts: str, original_message: str
               ) -> tuple[LibrarianDecision, list[dict[str, Any]]]:
        query = f"{action} {' '.join(book_ids)} {question} {original_message}"
        chunks = self.retrieve(action, book_ids, query)
        context = redact_other_students(format_context(chunks), student_id)
        facts = redact_other_students(student_facts or "(none provided)", student_id)
        prompt = (
            f"=== HANDOFF FROM STUDENT AGENT ===\n"
            f"requesting_student_id: {student_id or 'none (guest)'}\n"
            f"action: {action}\nbook_ids: {', '.join(book_ids) or '(not identified)'}\n"
            f"question: {question}\n"
            f"student_facts (requester's own profile):\n{facts}\n"
            f"original student message: {original_message}\n\n"
            f"=== LIBRARY CATALOG AND POLICIES (retrieved, authoritative) ===\n{context}\n\n"
            "Apply the procedures and return the JSON decision."
        )
        decision = generate_structured(SYSTEM, prompt, LibrarianDecision)
        return decision, chunks
