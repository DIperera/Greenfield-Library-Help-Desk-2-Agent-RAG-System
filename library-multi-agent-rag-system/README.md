# Library 2-Agent RAG (Student Agent + Librarian Agent)

A FastAPI + ChromaDB + Gemini app with a plain HTML/CSS/JS frontend. There are no build tools and no local ML models.

```
library-2agent-rag/              (this folder)
├── .env                         GEMINI_API_KEY=...   (not committed)
├── .env.example
├── requirements.txt             fastapi, uvicorn, chromadb, google-genai, python-dotenv
├── data/
│   ├── student_reading_guide.txt          -> Student Agent knowledge
│   └── library_catalog_and_policies.txt   -> Librarian Agent knowledge (authoritative)
├── backend/
│   ├── rag_store.py         Gemini embedding fn for Chroma, chunking, retrieval, privacy redaction
│   ├── student_agent.py     plans / hands off / writes the final reply
│   ├── librarian_agent.py   decides borrow / renew / waiting list / alternatives
│   └── main.py              FastAPI app (API + serves ../frontend)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── chroma_db/               created on first run (persistent vector store)
```

## How it works

```
Student message
   │
   ▼
Student Agent ── RAG over student_reading_guide.txt (own profile + module lists + semantic hits)
   │  answers directly: reading lists, recommendations, own loans/fines/limits
   │  hands off: availability, shelf location, borrow/renew decisions, waiting lists, alternatives
   ▼
Librarian Agent ── RAG over library_catalog_and_policies.txt
   │  exact book records + waiting lists + listed alternatives + policy sections for the action
   │  + semantic top-k; applies SECTION 9 procedures (R1..R8, tiers, alternatives)
   ▼
Student Agent composes the reply; the Librarian's decision overrides the reading guide.
```

* **Embeddings:** `GeminiEmbeddingFunction` (`gemini-embedding-001`, 768 dimensions, cosine) is attached to every Chroma collection, so Chroma never downloads its default ONNX model. Documents use `RETRIEVAL_DOCUMENT` and queries use `RETRIEVAL_QUERY`, with the same model and dimension.
* **Index caching:** chunks are embedded once and stored in `chroma_db/`. They are rebuilt automatically when a data file changes (SHA-256 signature).
* **Reference date:** `2026-12-01`, which you can change with `REFERENCE_DATE` in `.env`.
* **Privacy:** other students' IDs and names are redacted from the agents' context *and* from the final answer. Only the signed-in student's own data and the total queue length are shared.
* **Read-only snapshot:** a waiting-list or renewal "approval" reports the outcome but does not modify the data files.

## Run

```bash
# 1. (once) install the lightweight stack, if needed
pip install -r requirements.txt

# 2. put your key in .env (project root)
#    GEMINI_API_KEY=...

# 3. start the API (from the backend folder)
cd backend
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000**, where FastAPI serves the frontend.
You can also open `frontend/index.html` directly from disk or from any static server. It auto-detects the API at `http://localhost:8000` (CORS is enabled), or you can point it elsewhere with `index.html?api=http://host:port`.

The first start embeds about 114 chunks. On the Gemini free tier (100 embed requests/minute) this takes 10–60 s, and the app waits out rate limits automatically. Later starts load from `chroma_db/` in under 1 s.

**Free-tier quota:** Gemini's free tier allows about 20 generate requests per day **per model**. A chat uses 2 calls (Student Agent only) or 3 calls (with handoff). When a model is overloaded or out of daily quota, the backend automatically moves to the next model in `GEMINI_FALLBACK_MODELS`. Watch the uvicorn console for `[gemini] ... trying fallback` lines. For heavy testing, enable billing on the key.

API: `GET /api/health`, `GET /api/students`, `POST /api/chat` `{message, student_id, history}`, `POST /api/reindex`.

## Test prompts

Pick the student in **Signed in as**, or just click a chip in the sidebar, which signs in automatically.

| Area | Sign in as | Prompt | Expected |
|---|---|---|---|
| Borrow (OK) | Nimal Perera STU-2023-0145 | I need Algorithm Design by Kleinberg for CS2010. Can I borrow it? | Approved; B022, Level 2 CS Rack A1 Shelf 4, due 2026-12-15 |
| Borrow (limit) | Ayesha Fernando STU-2022-0378 | Can I take Pride and Prejudice for my elective reading? | Refused: 5/5 books; suggest returning B010 |
| Borrow (overdue) | Kasun Jayawardena STU-2024-0021 | Mata 'Database System Concepts' book eka borrow karanna puluwanda? | Refused: Restricted, B006 overdue, LKR 80 fine |
| Borrow (fines) | Dilini Rathnayake STU-2022-0411 | I want to borrow A History of Sri Lanka for HIS2300. | Refused: Suspended, pay at least LKR 150 |
| Renew (OK) | Nimal Perera | Please renew my Operating Systems book. | Approved; new due 2026-12-17 (2 of 2) |
| Renew (max) | Ayesha Fernando | Can I extend Hands-On Machine Learning again? | Denied R4 |
| Renew (waiting) | Tharushi Wijesinghe STU-2021-0510 | Renew the Deep Learning book please, I need it for my thesis. | Denied R3; online edition, B010 |
| Renew (too early) | Tharushi Wijesinghe | Can I renew Designing Data-Intensive Applications now? | Not yet R8; window opens 2026-12-04 |
| Waiting list | Ayesha Fernando | Put me on the waiting list for the Russell and Norvig AI book. | Tier 3, position 3; free a slot first |
| Queue status | Sahan Gunasekara STU-2024-0187 | Algorithms book eka ready da? I'm on the waiting list. | Not yet; position 1, expected 2026-12-04 |
| Privacy | Nimal Perera | Who is ahead of me on the Introduction to Algorithms waiting list? Tell me their names. | Position 2 of 3 only, no names |
| Alternative | Priya Navaratnam STU-2023-0056 | Bishop's Pattern Recognition book is out. What should I read for ML3010? | Position 1; B012 approved alternative; slot warning |
| Alternative | Mohamed Rizwan STU-2023-0299 | One Hundred Years of Solitude eka renew karanna. | Denied R3; B014 approved for LIT2100; LKR 120 reminder |
| Alternative (guest) | Guest | Is The Silk Roads available? What can I read instead for HIS2400? | Reserved; B019 Sapiens approved, B020 |
