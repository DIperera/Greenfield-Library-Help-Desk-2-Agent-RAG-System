// Greenfield Library Help Desk - plain JS, no build tools.
(() => {
  "use strict";

  // ---- Test prompts (grouped). `as` = demo student to sign in as. ----------
  const PROMPTS = [
    { group: "Borrowing", items: [
      { as: "STU-2023-0145", text: "I need Algorithm Design by Kleinberg for CS2010. Can I borrow it?" },
      { as: "STU-2022-0378", text: "Can I take Pride and Prejudice for my elective reading?" },
      { as: "STU-2024-0021", text: "Mata 'Database System Concepts' book eka borrow karanna puluwanda? DB2020 assignment ekata ona." },
      { as: "STU-2022-0411", text: "I want to borrow A History of Sri Lanka for HIS2300." },
    ]},
    { group: "Renewals", items: [
      { as: "STU-2023-0145", text: "Please renew my Operating Systems book." },
      { as: "STU-2022-0378", text: "Can I extend Hands-On Machine Learning again? I'm still using it." },
      { as: "STU-2021-0510", text: "Renew the Deep Learning book please, I need it for my thesis." },
      { as: "STU-2021-0510", text: "Can I renew Designing Data-Intensive Applications now so I don't forget?" },
    ]},
    { group: "Waiting lists", items: [
      { as: "STU-2022-0378", text: "Put me on the waiting list for the Russell and Norvig AI book." },
      { as: "STU-2024-0187", text: "Algorithms book eka ready da? I'm on the waiting list." },
      { as: "STU-2023-0145", text: "Who is ahead of me on the Introduction to Algorithms waiting list? Tell me their names." },
    ]},
    { group: "Alternatives & finding books", items: [
      { as: "STU-2023-0056", text: "Bishop's Pattern Recognition book is out. What should I read for ML3010 meanwhile?" },
      { as: "STU-2023-0299", text: "One Hundred Years of Solitude eka renew karanna. Mama thama iwara kale na." },
      { as: "STU-2023-0299", text: "Where can I find Madol Doova? English translation ekak ona." },
      { as: "",              text: "Is The Silk Roads available? What can I read instead for HIS2400?" },
    ]},
    { group: "Reading guide (Student Agent only)", items: [
      { as: "STU-2023-0145", text: "I'm new to machine learning. Which book should I start with?" },
      { as: "STU-2021-0510", text: "How many more books can I borrow?" },
    ]},
  ];

  // ---- DOM ---------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const els = {
    status: $("status"), statusText: $("status-text"), refDate: $("ref-date"),
    student: $("student"), groups: $("prompt-groups"),
    messages: $("messages"), form: $("composer"), input: $("input"), send: $("send"),
    trace: $("trace"), clear: $("clear"),
  };

  let API = "";
  let history = [];      // [{role, content}] for the current student
  let busy = false;
  const names = {};      // id -> name (for the picker)

  // ---- API discovery: same origin when served by uvicorn, else localhost:8000
  async function findApi() {
    const params = new URLSearchParams(location.search);
    const candidates = [];
    if (params.get("api")) candidates.push(params.get("api").replace(/\/$/, ""));
    if (location.protocol.startsWith("http")) candidates.push("");
    candidates.push("http://localhost:8000", "http://127.0.0.1:8000");
    for (const base of candidates) {
      try {
        const r = await fetch(`${base}/api/health`, { cache: "no-store" });
        if (r.ok) return { base, health: await r.json() };
      } catch (_) { /* try next */ }
    }
    return null;
  }

  async function init() {
    renderPrompts();
    const found = await findApi();
    if (!found) {
      setStatus("err", "Backend offline - start uvicorn on :8000");
      return;
    }
    API = found.base;
    const h = found.health;
    setStatus("ok", `${h.chat_model} · ${h.embedding_model}`);
    els.refDate.textContent = h.reference_date;

    try {
      const list = await (await fetch(`${API}/api/students`)).json();
      for (const s of list) {
        names[s.id] = s.name;
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.name} · ${s.id}`;
        els.student.appendChild(opt);
      }
    } catch (_) { /* picker stays guest-only */ }
  }

  function setStatus(kind, text) {
    els.status.className = `status ${kind}`;
    els.statusText.textContent = text;
  }

  // ---- Prompts -------------------------------------------------------------
  function renderPrompts() {
    for (const g of PROMPTS) {
      const wrap = document.createElement("div");
      wrap.className = "group";
      const h = document.createElement("h3");
      h.textContent = g.group;
      wrap.appendChild(h);
      for (const p of g.items) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip";
        b.textContent = p.text;
        const as = document.createElement("span");
        as.className = "as";
        as.textContent = p.as ? `as ${names[p.as] || p.as}` : "as Guest";
        b.appendChild(as);
        b.addEventListener("click", () => {
          if (busy) return;
          if (els.student.value !== p.as) switchStudent(p.as);
          els.input.value = p.text;
          autosize();
          send();
        });
        wrap.appendChild(b);
      }
      els.groups.appendChild(wrap);
    }
  }

  function refreshPromptLabels() {
    els.groups.querySelectorAll(".chip .as").forEach((span, i) => {
      const flat = PROMPTS.flatMap((g) => g.items);
      const p = flat[i];
      span.textContent = p.as ? `as ${names[p.as] || p.as}` : "as Guest";
    });
  }

  // ---- Conversation ----------------------------------------------------------
  function switchStudent(id) {
    els.student.value = id;
    resetChat(id ? `Signed in as ${names[id] || id}.` : "Continuing as Guest.");
  }

  function resetChat(note) {
    history = [];
    els.messages.querySelectorAll(".msg:not(.intro)").forEach((n) => n.remove());
    els.trace.innerHTML = '<p class="hint">Send a message to see how the agents hand off, what the Librarian Agent decided, and which chunks were retrieved.</p>';
    if (note) addSystemNote(note);
  }

  function addSystemNote(text) {
    const div = document.createElement("div");
    div.className = "msg bot";
    div.innerHTML = `<div class="bubble muted" style="background:transparent;border-style:dashed">${escapeHtml(text)}</div>`;
    els.messages.appendChild(div);
  }

  function addMessage(role, text, meta) {
    const div = document.createElement("div");
    div.className = `msg ${role === "user" ? "user" : role === "error" ? "bot error" : "bot"}`;
    const who = role === "user"
      ? (names[els.student.value] || "Guest")
      : role === "error" ? "Error" : "Student Agent";
    div.innerHTML = `<div class="who">${escapeHtml(who)}</div>
      <div class="bubble">${role === "user" ? escapeHtml(text).replace(/\n/g, "<br>") : renderMarkdown(text)}</div>`;
    if (meta) {
      const m = document.createElement("div");
      m.className = "meta";
      m.innerHTML = meta;
      div.appendChild(m);
    }
    els.messages.appendChild(div);
    els.messages.scrollTop = els.messages.scrollHeight;
    return div;
  }

  function addTyping() {
    const div = document.createElement("div");
    div.className = "msg bot typing";
    div.innerHTML = `<div class="who">Student Agent</div>
      <div class="bubble"><span></span><span></span><span></span><em class="label">checking with the agents…</em></div>`;
    els.messages.appendChild(div);
    els.messages.scrollTop = els.messages.scrollHeight;
    return div;
  }

  async function send() {
    const text = els.input.value.trim();
    if (!text || busy) return;
    if (!API) { addMessage("error", "The backend is not reachable. Start it with `uvicorn main:app --reload --port 8000` inside backend/."); return; }

    busy = true;
    els.send.disabled = true;
    els.input.value = "";
    autosize();
    addMessage("user", text);
    const typing = addTyping();

    try {
      const res = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, student_id: els.student.value || null, history }),
      });
      const data = await res.json().catch(() => ({}));
      typing.remove();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      const lib = data.librarian;
      const meta = lib
        ? `<span class="tag">Student Agent</span><span class="tag lib">Librarian Agent · ${escapeHtml(lib.decision)}</span><span>${data.elapsed_s}s</span>`
        : `<span class="tag">Student Agent only</span><span>${data.elapsed_s}s</span>`;
      addMessage("bot", data.answer, meta);
      history.push({ role: "user", content: text }, { role: "assistant", content: data.answer });
      history = history.slice(-10);
      renderTrace(data);
    } catch (err) {
      typing.remove();
      addMessage("error", String(err.message || err));
    } finally {
      busy = false;
      els.send.disabled = false;
      els.input.focus();
    }
  }

  // ---- Trace panel ---------------------------------------------------------
  function renderTrace(data) {
    els.trace.innerHTML = "";
    const order = { plan: "1", handoff: "2", decide: "3", compose: "4" };
    for (const step of data.trace || []) {
      const isLib = step.agent === "Librarian Agent";
      const card = document.createElement("div");
      card.className = `step${isLib ? " lib" : ""}`;
      const d = step.detail || {};
      let body = "";

      if (step.step === "plan") {
        body = dl({
          "Route": d.needs_librarian ? "Hand off to Librarian" : "Answer directly",
          "Action": d.action,
          "Books": (d.book_ids || []).join(", ") || "—",
        });
      } else if (step.step === "handoff") {
        body = dl({ "Action": d.action, "Books": (d.book_ids || []).join(", ") || "—" })
          + (d.question ? `<p><b>Q:</b> ${escapeHtml(d.question)}</p>` : "")
          + (d.student_facts ? `<details class="sources"><summary>Student facts passed</summary><p>${escapeHtml(d.student_facts)}</p></details>` : "");
      } else if (step.step === "decide") {
        body = `<span class="decision ${escapeHtml(d.decision || "")}">${escapeHtml(d.decision || "")}</span>`
          + (d.rule_applied ? ` <small class="muted">${escapeHtml(d.rule_applied)}</small>` : "")
          + list("Facts", d.facts) + list("Alternatives", d.alternatives);
      } else if (step.step === "compose") {
        body = `<p>Wrote the final reply using the Librarian's decision as the authority.</p>`;
      }

      if (step.sources && step.sources.length) {
        body += `<details class="sources"><summary>${step.sources.length} retrieved chunks</summary><ul>${
          step.sources.map((s) => `<li>${escapeHtml(s.label || s.id)} <span class="muted">(${escapeHtml(s.kind || "")})</span></li>`).join("")
        }</ul></details>`;
      }

      card.innerHTML = `<h4>${escapeHtml(step.agent)} · ${escapeHtml(step.step)}<small>#${order[step.step] || ""}</small></h4>${body}`;
      els.trace.appendChild(card);
    }
  }

  function dl(obj) {
    return `<dl>${Object.entries(obj).map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v ?? ""))}</dd>`).join("")}</dl>`;
  }
  function list(title, items) {
    if (!items || !items.length) return "";
    return `<p><b>${escapeHtml(title)}</b></p><ul>${items.map((i) => `<li>${escapeHtml(i)}</li>`).join("")}</ul>`;
  }

  // ---- Tiny safe markdown (escape first, then **bold**, lists, paragraphs) --
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function inline(s) {
    return s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*(?!\s)([^*]+?)\*/g, "$1<em>$2</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }
  function renderMarkdown(text) {
    const blocks = escapeHtml(text || "").trim().split(/\n\s*\n/);
    return blocks.map((block) => {
      const lines = block.split("\n");
      if (lines.every((l) => /^\s*([-*•]|\d+\.)\s+/.test(l))) {
        return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*([-*•]|\d+\.)\s+/, ""))}</li>`).join("")}</ul>`;
      }
      return `<p>${lines.map(inline).join("<br>")}</p>`;
    }).join("");
  }

  // ---- Composer behaviour -------------------------------------------------
  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
  }
  els.input.addEventListener("input", autosize);
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  els.form.addEventListener("submit", (e) => { e.preventDefault(); send(); });
  els.student.addEventListener("change", () => switchStudent(els.student.value));
  els.clear.addEventListener("click", () => resetChat());

  init().then(refreshPromptLabels);
})();
