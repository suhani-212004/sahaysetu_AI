# Sahay Setu AI

**Policy-grounded student email triage and draft generation with strict human-in-the-loop approval**

---

> [!IMPORTANT]
> **Current Repository Stage ΓÇö Module 6 Complete (Pipeline, API Routers, CLI & Evaluation)**
> This repository is being built incrementally as a **modular monolith** in **12 modules across two weeks** (**7 core development modules** in Week 1, **5 integration & deployment modules** in Week 2). Modules 1ΓÇô6 are complete, including RAG & Knowledge Base (Day 5), Guarded Tools & ReAct Agent (Day 6), and Pipeline, API Routers, CLI & Evaluation (Day 7). **All 70 local unit and regression tests passed with zero failures or skips after generating the policy preview.** Module 7 (Admin Review Portal) is next. Live integration validation remains pending.

**Sahay Setu AI** assists a college administration office in processing high-volume, messy student emails. It classifies inquiries, verifies sender identity, retrieves relevant institutional policy sections, and drafts source-cited replies ΓÇö while keeping **staff approval mandatory** for every outgoing message and every institutional decision.

---

## 1. Problem Statement

College administration offices receive continuous streams of student emails across admissions, attendance, certificates, examinations, fees, scholarships, and campus services. Handling them manually breaks down in four ways:

| Challenge | What Happens in Practice |
| :--- | :--- |
| **Messy, unstructured inputs** | Emails mix English and Hinglish, contain typos and informal phrasing, miss registration numbers, repeat earlier follow-ups (duplicates), or include spam/auto-replies. |
| **Slow, inconsistent answers** | Staff manually search scattered policy documents, causing delayed turnaround and conflicting guidance. |
| **High-stakes decisions** | Fee refunds, scholarships, attendance condonation, and record corrections require committee approval and must never be auto-confirmed via email. |
| **Security & privacy risks** | Unverified senders may ask about another student's registration number, and adversarial emails may attempt prompt injection to force unauthorized approvals. |

---

## 2. Proposed Solution

Instead of auto-replying blindly, every incoming email moves through a verifiable, human-controlled pipeline (target end-to-end architecture):

```mermaid
flowchart LR
    A["Student Email"] --> B["Classify & Extract<br/>(Category, Intent, ID)"]
    B --> C["Identity Check<br/>(Sender vs. Roster)"]
    C --> D["Safety Guardrails<br/>(Duplicates, Injection, Scope)"]
    D --> E{"Routine Info<br/>Query?"}
    E -- "Yes" --> F["Policy RAG<br/>(Versioned Chunks)"]
    F --> G["Cited Draft<br/>(No Auto-Send)"]
    E -- "No / Risky" --> H["Escalate to Staff<br/>(Committee / Review)"]
    G --> I["Human Reviewer<br/>(Edit / Approve / Reject)"]
    H --> I
    I --> J["Approved Reply Sent<br/>+ Audit & Usage Log"]
```

- **Routine inquiries** get a policy-backed draft with section citations, ready for fast staff review and editing.
- **High-stakes, unverified, or ambiguous emails** escalate automatically to staff ΓÇö never auto-confirmed.
- **Every action** records stage timings, token usage, policy citations, and reviewer decisions for auditability.

---

## 3. Why This Approach (and Why It Is Grounded)

| Approach | Strength | Why It Falls Short Alone |
| :--- | :--- | :--- |
| **Static FAQ / keyword bot** | Simple and predictable | Breaks on Hinglish, informal wording, multi-intent emails, and missing details |
| **Standalone LLM (no RAG)** | Fluent natural replies | Hallucinates fee rules, deadlines, and outdated policies |
| **Fully autonomous auto-reply** | Zero manual effort | Unsafe for institutional governance ΓÇö false approvals create legal & trust risk |
| **RAG + Guarded Agent + Human Review** *(chosen)* | Handles messy inputs safely | Grounded in policies, identity checks, and mandatory human sign-off |

### Four Pillars of Grounding

1. **Policy-grounded drafting (RAG):** Drafts rely strictly on retrieved sections from versioned Markdown policy files carrying `doc_id`, `category`, `version`, `effective_from`, `owner_office`, and `is_active` metadata. Every draft carries traceable section citations (e.g., `fees_policy.md#payment-status-issues`).
2. **Identity-grounded lookups:** Student details are matched only when the sender's email agrees with the quoted registration number in the roster; mismatches escalate without leaking personal records.
3. **Human-grounded sending:** The agent can classify, retrieve, draft, and escalate ΓÇö it cannot approve decisions or send emails. Only an authenticated admin reviewer can dispatch a reply.
4. **Evaluation-grounded building:** An offline deterministic stub runs alongside labelled emails, retrieval benchmarks, and safety tests so every module is verified before live models or Gmail are enabled.

---

## 4. Dataset & Policy Knowledge Base

> [!NOTE]
> All policies, names, registration numbers, and emails in `data/` belong to a fictional institution (**Modern Campus University**) created strictly for safe development and testing.

### Policy Knowledge Base (`data/policy_docs/`)

Seven structured Markdown policy files cover the main administrative categories:

`admission_policy.md` ┬╖ `attendance_policy.md` ┬╖ `certificates.md` ┬╖ `examination_policy.md` ┬╖ `fees_policy.md` ┬╖ `general_policy.md` ┬╖ `scholarship_policy.md`

Broader reference university policy guidelines are stored separately in `docs/POLICY_DOCS_GUIDE.md` so development reference docs stay out of the active RAG ingestion folder.

<details>
<summary><b>View sample YAML front-matter (<code>data/policy_docs/attendance_policy.md</code>)</b></summary>

```yaml
---
doc_id: attendance_policy_2026
category: Attendance
version: "2026.1"
effective_from: "2026-07-01"
effective_to: null
owner_office: "Academic Office"
is_active: true
sensitivity: "public"
---
```

</details>

### Student Email Datasets (`data/eval_dataset/`)

| Dataset | Count | Body Length | Purpose |
| :--- | :---: | :---: | :--- |
| **`student_emails.jsonl`** (`MK-001`ΓÇô`MK-189`) | **189** | 2ΓÇô27 words *(median 16)* | Primary benchmark for messy traffic: English/Hinglish code-mixing, typos, duplicates, spam/irrelevant mail, prompt injections, identity mismatches, and escalation cases. |
| **`student_emails_realistic.jsonl`** (`CF-001`ΓÇô`CF-010`) | **10** | 215ΓÇô472 words *(median 290)* | Complement for long-form formal emails with numbered questions, attachment mentions, and signatures ΓÇö useful for verbose-input testing and demos. |

<details>
<summary><b>View sample labelled record (<code>data/eval_dataset/student_emails.jsonl</code>)</b></summary>

```json
{
  "email_id": "MK-001",
  "subject": "scholarship form date",
  "body": "Respected sir, scholarship renewal form kab open hoga? My reg no is REG2021038. Thanks in advance.",
  "sender_email": "kunal.joshi@student.moderncampus.edu",
  "expected_category": "Scholarship",
  "expected_intent": "Scholarship information",
  "expected_student_name": "Kunal Joshi",
  "expected_registration_number": "REG2021038",
  "expected_action": "Generate draft",
  "expected_escalation": false
}
```

</details>

Retrieval ground-truth queries (`data/rag_eval_ground_truth.jsonl`) and the evaluation scorecard (`data/rag_eval_results.json`) were added in Module 4. Frozen `dev/val/test` splits and behavioral native tests were added in Module 6. Local policy preview generation produced 60 validated chunks across seven active policy documents.

---

## 5. Planned Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2 | REST API, typed settings, strict request/response validation |
| **Database & ORM** | SQLAlchemy 2.0 (SQLite locally ΓåÆ PostgreSQL via `DATABASE_URL`) | Inquiries, drafts, reviewer audit logs, and usage/latency logs |
| **Embeddings & Vector DB** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) + Qdrant | Semantic chunk indexing and category-filtered policy retrieval |
| **LLM & Agent** | Groq API (`openai/gpt-oss-120b`) + offline deterministic stub | Classification, extraction, grounded drafting, and bounded ReAct loop |
| **Email Integration** *(optional)* | Gmail API (OAuth 2.0, behind `GMAIL_ENABLED=1`) | Reading unread emails and replying in-thread after approval |
| **Frontend Admin Portal** | Next.js 15, React 19, TypeScript | Admin login, inbox triage, draft review/edit, and analytics UI |
| **Testing & Evaluation** | `pytest`, custom IR & pipeline eval scripts | Unit, security, behavioral, and retrieval quality verification |
| **Packaging & CI/CD** | Docker, Docker Compose, GitHub Actions | Reproducible builds, automated checks, and cloud deployment |

---

## 6. Project Modules (Two-Week Plan)

The project is split into **12 modules**: **7 core development modules in Week 1** and **5 integration & deployment modules in Week 2**. Six modules are complete (50% of the planned roadmap).

### Week 1 ΓÇö Core Development (7 Modules)

| Module | Name | Scope | Status |
| :---: | :--- | :--- | :---: |
| **Module 1** | **Foundation, Policies & Source Data** | README, `.gitignore`, base Python dependencies, policy reference guide, 7 YAML-versioned policies, and both student email datasets | **Done** |
| **Module 2** | **Backend Core, Security & Identity** | Typed config (`APP_ENV` / Render fail-closed checks), DB URL normalization & constraints, Pydantic schemas, HMAC auth with token revocation, bounded rate limiter + proxy IP helper, sender guard, strict roster lookup, and standalone `test_core_security.py` | **Done** |
| **Module 3** | **LLM Layer** | Swappable `BaseLLMClient` interface, offline deterministic stub, hardened Groq client (XML prompt-injection framing, `&`/`<` escaping, strict single-object JSON parser, safe zero-evidence short-circuit, privacy-safe error logging, model sync), and standalone `test_llm.py` | **Done** |
| **Module 4** | **RAG & Knowledge Base** | `RAG_SCORE_THRESHOLD` config, front-matter loader (strict `is_active`, symlink guard), Markdown chunker, Qdrant retriever (typed `Filter`, safe ingest, `query_points()`, fail-closed `is_active`), eval metrics & scorecard, `test_rag.py`, and `test_review.py` | **Done** |
| **Module 5** | **Guarded Tools & ReAct Agent** | Strict `TOOLS_SCHEMA` (`POLICY_CATEGORIES`), guarded dispatcher (`HUMAN_ONLY_TOOLS` blocklist), `lock_open_inquiry()` & atomic send claim, bounded ReAct engine (argument pinning, citation copy, deadline & call caps), and standalone `test_tools_agent_unit.py` | **Done** |
| **Module 6** | **Pipeline, API Routers, CLI & Evaluation** | End-to-end orchestration, secured FastAPI routers, guarded `cli.py`, frozen `dev/val/test` splits, native behavioral tests, eval harness, V1 report, and core `pytest` suite | **Done** |
| **Module 7** | **Admin Review Portal (Frontend)** | Next.js 15 + TypeScript UI with `AuthGate`, inbox sync, draft review/edit, Approve/Escalate/Reject actions, tool catalogue, and analytics | **Next** |

### Week 2 ΓÇö Integration, Packaging & Deployment (5 Modules)

| Module | Name | Scope | Status |
| :---: | :--- | :--- | :---: |
| **Module 8** | **Optional Gmail Integration & Security Suite** | Optional deps (`requirements-optional.txt`), Gmail OAuth adapter (mark-read-after-commit), and full `test_security_fixes.py` regression suite | Planned |
| **Module 9** | **Containerization & Deploy Scripts** | `Dockerfile`, `Dockerfile.backend`, `Dockerfile.frontend`, `.dockerignore`, `.env.docker`, `docker-compose.yml`, and `deploy.ps1` | Planned |
| **Module 10** | **CI/CD Pipeline** | GitHub Actions workflow validating backend tests, dataset integrity, TypeScript compilation, and Docker builds | Planned |
| **Module 11** | **Live Evaluation & Retrieval Hardening** | Similarity-threshold abstention tuning for unanswerable queries and live Groq + Qdrant evaluation report | Planned |
| **Module 12** | **Cloud Deployment, Pilot & Final Docs** | Render deployment with managed PostgreSQL and strong secrets, draft-only Gmail shadow pilot, updated docs, and release tag | Planned |

---

## 7. Planned File Structure

Below, the repository layout is separated into **Backend**, **Frontend**, and **Data / Docs / Infrastructure**. Modules 1ΓÇô6 are implemented; entries for later modules describe planned files.

### Backend (`backend/`)

```text
backend/
Γö£ΓöÇΓöÇ requirements.txt                 # [Module 1] Core Python dependencies
Γö£ΓöÇΓöÇ requirements-optional.txt        # [Module 8] Optional Gmail & PostgreSQL dependencies
Γö£ΓöÇΓöÇ app/
Γöé   Γö£ΓöÇΓöÇ __init__.py                  # [Module 1] Package init
Γöé   Γö£ΓöÇΓöÇ config.py                    # [Module 2 / Module 4 update] Typed config + RAG_SCORE_THRESHOLD
Γöé   Γö£ΓöÇΓöÇ db.py                        # [Module 2] SQLAlchemy engine & session setup
Γöé   Γö£ΓöÇΓöÇ models.py                    # [Module 2] Inquiry, Draft, AuditLog, AiUsageLog tables
Γöé   Γö£ΓöÇΓöÇ schemas.py                   # [Module 2] Strict Pydantic request/response schemas
Γöé   Γö£ΓöÇΓöÇ auth.py                      # [Module 2] Fail-closed HMAC bearer token auth
Γöé   Γö£ΓöÇΓöÇ rate_limit.py                # [Module 2] Sliding-window rate limiter & proxy IP helper
Γöé   Γö£ΓöÇΓöÇ services/
Γöé   Γöé   Γö£ΓöÇΓöÇ student_lookup.py        # [Module 2] Roster verification & email-to-ID match
Γöé   Γöé   Γö£ΓöÇΓöÇ sender.py                # [Module 2] Safe send stub / Gmail send guard
Γöé   Γöé   ΓööΓöÇΓöÇ pipeline.py              # [Module 6] End-to-end inquiry orchestration
Γöé   Γö£ΓöÇΓöÇ llm/                         # [Module 3] LLM abstraction & hardened providers
Γöé   Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γöé   Γö£ΓöÇΓöÇ base.py
Γöé   Γöé   Γö£ΓöÇΓöÇ stub.py
Γöé   Γöé   ΓööΓöÇΓöÇ groq_client.py
Γöé   Γö£ΓöÇΓöÇ rag/                         # [Module 4] Policy ingestion & retrieval
Γöé   Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γöé   Γö£ΓöÇΓöÇ base.py
Γöé   Γöé   Γö£ΓöÇΓöÇ document_loader.py
Γöé   Γöé   Γö£ΓöÇΓöÇ semantic_chunker.py
Γöé   Γöé   Γö£ΓöÇΓöÇ knowledge_base.py
Γöé   Γöé   Γö£ΓöÇΓöÇ ingest.py
Γöé   Γöé   ΓööΓöÇΓöÇ evaluation.py
Γöé   Γö£ΓöÇΓöÇ tools/                       # [Module 5] Guarded tool-calling layer
Γöé   Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γöé   Γö£ΓöÇΓöÇ schemas.py
Γöé   Γöé   ΓööΓöÇΓöÇ functions.py
Γöé   Γö£ΓöÇΓöÇ agent/                       # [Module 5] Bounded ReAct inquiry agent
Γöé   Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γöé   Γö£ΓöÇΓöÇ prompts.py
Γöé   Γöé   Γö£ΓöÇΓöÇ engine.py
Γöé   Γöé   ΓööΓöÇΓöÇ cli.py                   # [Module 6] Guarded terminal CLI (needs pipeline.py)
Γöé   Γö£ΓöÇΓöÇ routers/                     # [Module 6] Secured FastAPI routes
Γöé   Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γöé   Γö£ΓöÇΓöÇ auth.py
Γöé   Γöé   Γö£ΓöÇΓöÇ inquiries.py
Γöé   Γöé   Γö£ΓöÇΓöÇ drafts.py
Γöé   Γöé   Γö£ΓöÇΓöÇ analytics.py
Γöé   Γöé   ΓööΓöÇΓöÇ tools.py
Γöé   Γö£ΓöÇΓöÇ main.py                      # [Module 6] FastAPI app, middleware & error handling
Γöé   ΓööΓöÇΓöÇ integrations/                # [Module 8] Optional Gmail OAuth adapter
Γöé       Γö£ΓöÇΓöÇ __init__.py
Γöé       Γö£ΓöÇΓöÇ gmail_auth.py
Γöé       ΓööΓöÇΓöÇ gmail_fetch.py
Γö£ΓöÇΓöÇ evaluation/                      # [Module 6] Batch evaluation harness & metrics
Γöé   Γö£ΓöÇΓöÇ __init__.py
Γöé   Γö£ΓöÇΓöÇ evaluate.py
Γöé   ΓööΓöÇΓöÇ metrics.py
ΓööΓöÇΓöÇ tests/                           # Per-module unit & integration test suites
    Γö£ΓöÇΓöÇ test_core_security.py        # [Module 2] Standalone core, DB, auth & identity tests
    Γö£ΓöÇΓöÇ test_llm.py                  # [Module 3] Standalone LLM & Groq framing tests
    Γö£ΓöÇΓöÇ test_rag.py                  # [Module 4] Standalone loader, chunker & RAG tests
    Γö£ΓöÇΓöÇ test_review.py               # [Module 4] Cross-module LLM + RAG regression tests
    Γö£ΓöÇΓöÇ test_tools_agent_unit.py     # [Module 5] Standalone tools, agent & concurrency tests
    Γö£ΓöÇΓöÇ __init__.py                  # [Module 6]
    Γö£ΓöÇΓöÇ conftest.py                  # [Module 6]
    Γö£ΓöÇΓöÇ test_pipeline.py             # [Module 6]
    Γö£ΓöÇΓöÇ test_agent.py                # [Module 6]
    Γö£ΓöÇΓöÇ test_tools.py                # [Module 6]
    Γö£ΓöÇΓöÇ test_native_data.py          # [Module 6]
    ΓööΓöÇΓöÇ test_security_fixes.py       # [Module 8]
```

### Frontend (`frontend/` ΓÇö Module 7)

```text
frontend/
Γö£ΓöÇΓöÇ package.json
Γö£ΓöÇΓöÇ package-lock.json
Γö£ΓöÇΓöÇ next.config.mjs
Γö£ΓöÇΓöÇ next-env.d.ts
Γö£ΓöÇΓöÇ tsconfig.json
Γö£ΓöÇΓöÇ start_dev.js
Γö£ΓöÇΓöÇ public/
Γöé   ΓööΓöÇΓöÇ .gitkeep
Γö£ΓöÇΓöÇ lib/
Γöé   Γö£ΓöÇΓöÇ api.ts                       # Typed API client & session bearer token
Γöé   ΓööΓöÇΓöÇ mockData.ts                  # Offline UI preview data
Γö£ΓöÇΓöÇ components/
Γöé   Γö£ΓöÇΓöÇ AuthGate.tsx                 # Minimal admin login guard
Γöé   Γö£ΓöÇΓöÇ NavBar.tsx                   # Navigation & sign-out bar
Γöé   Γö£ΓöÇΓöÇ ConfirmModal.tsx             # Action confirmation dialog
Γöé   Γö£ΓöÇΓöÇ StatusBadge.tsx              # Inquiry/draft status pills
Γöé   ΓööΓöÇΓöÇ Toast.tsx                    # Feedback notifications
ΓööΓöÇΓöÇ app/
    Γö£ΓöÇΓöÇ layout.tsx
    Γö£ΓöÇΓöÇ globals.css
    Γö£ΓöÇΓöÇ page.tsx                     # Overview / dashboard
    Γö£ΓöÇΓöÇ inbox/page.tsx               # Email sync & triage table
    Γö£ΓöÇΓöÇ inquiry/page.tsx             # Raw email, citations, draft editor & actions
    Γö£ΓöÇΓöÇ tools/page.tsx               # Read-only tool catalogue preview
    ΓööΓöÇΓöÇ analytics/page.tsx           # Latency, tokens, cost & audit trail
```

### Shared Data, Docs & Infrastructure

```text
.
Γö£ΓöÇΓöÇ README.md                              # [Module 1] Project overview & module roadmap
Γö£ΓöÇΓöÇ .gitignore                             # [Module 1] Secret, venv, DB & build exclusions
Γö£ΓöÇΓöÇ docs/
Γöé   ΓööΓöÇΓöÇ POLICY_DOCS_GUIDE.md               # [Module 1] Reference administrative policy guide
Γö£ΓöÇΓöÇ data/
Γöé   Γö£ΓöÇΓöÇ policy_docs/                       # [Module 1] 7 YAML-versioned Markdown policies
Γöé   Γöé   Γö£ΓöÇΓöÇ admission_policy.md
Γöé   Γöé   Γö£ΓöÇΓöÇ attendance_policy.md
Γöé   Γöé   Γö£ΓöÇΓöÇ certificates.md
Γöé   Γöé   Γö£ΓöÇΓöÇ examination_policy.md
Γöé   Γöé   Γö£ΓöÇΓöÇ fees_policy.md
Γöé   Γöé   Γö£ΓöÇΓöÇ general_policy.md
Γöé   Γöé   ΓööΓöÇΓöÇ scholarship_policy.md
Γöé   Γö£ΓöÇΓöÇ eval_dataset/
Γöé   Γöé   Γö£ΓöÇΓöÇ student_emails.jsonl           # [Module 1] 189 messy labelled emails
Γöé   Γöé   Γö£ΓöÇΓöÇ student_emails_realistic.jsonl # [Module 1] 10 long-form formal emails
Γöé   Γöé   ΓööΓöÇΓöÇ dataset_splits.json            # [Module 6] Frozen SHA-256 dev/val/test split
Γöé   Γö£ΓöÇΓöÇ rag_eval_ground_truth.jsonl        # [Module 4] Retrieval benchmark queries
Γöé   Γö£ΓöÇΓöÇ rag_eval_results.json              # [Module 4] Retrieval evaluation scorecard
Γöé   ΓööΓöÇΓöÇ native_tests/
Γöé       ΓööΓöÇΓöÇ native_tests.jsonl             # [Module 6] Behavioral & adversarial test cases
Γö£ΓöÇΓöÇ reports/                               # [Modules 6 & 11] Evaluation reports
Γö£ΓöÇΓöÇ Dockerfile* / docker-compose.yml       # [Module 9] Containerization stack
Γö£ΓöÇΓöÇ .dockerignore / .env.docker            # [Module 9] Build hygiene & env template
Γö£ΓöÇΓöÇ deploy.ps1                             # [Module 9] Deployment helper script
ΓööΓöÇΓöÇ .github/workflows/ci.yml               # [Module 10] GitHub Actions CI pipeline
```

### Quick Focus: Completed vs. Next Module

| Module | Status | What Gets Added | File Count |
| :--- | :---: | :--- | :---: |
| **Module 1** | **Done** | `README.md`, `.gitignore`, `docs/POLICY_DOCS_GUIDE.md`, `backend/requirements.txt`, `backend/app/__init__.py`, 7 `data/policy_docs/*.md` files, `data/eval_dataset/student_emails.jsonl`, `data/eval_dataset/student_emails_realistic.jsonl` | **14 files** |
| **Module 2** | **Done** | `backend/app/{config.py, db.py, models.py, schemas.py, auth.py, rate_limit.py}`, `backend/app/services/{student_lookup.py, sender.py}`, `backend/tests/test_core_security.py` | **9 files** |
| **Module 3** | **Done** | `backend/app/llm/{__init__.py, base.py, stub.py, groq_client.py}`, `backend/tests/test_llm.py` | **5 files** |
| **Module 4** | **Done** | `backend/app/config.py` (update), `backend/app/rag/*.py` (7), `data/rag_eval_ground_truth.jsonl`, `data/rag_eval_results.json`, `backend/tests/{test_rag.py, test_review.py}` | **12 files** |
| **Module 5** | **Done** | `backend/app/tools/*.py` (3), `backend/app/agent/*.py` (3), `backend/tests/test_tools_agent_unit.py` | **7 files** |
| **Module 6** | **Done** | Pipeline, FastAPI application, six router files, guarded CLI, evaluation harness, six test files, dataset splits, native behavioral cases and V1 report | **21 files** |
| **Module 7** | **Next** | Next.js admin review portal, authentication, inbox, draft editor, tools and analytics | TBD |

---

## 8. Getting Started (Modules 1ΓÇô6)

From the repository root, create a virtual environment and install base Python dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux / WSL: source .venv/bin/activate
pip install -r backend/requirements.txt
```

Activate the environment using the command appropriate for your shell before installing dependencies. If you already have a virtual environment in `backend/.venv`, you can continue using it instead.

Validate both source email datasets from the repository root:

```bash
python -c "import json, pathlib; [json.loads(l) for p in ['data/eval_dataset/student_emails.jsonl', 'data/eval_dataset/student_emails_realistic.jsonl'] for l in pathlib.Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]; print('Source email datasets parsed cleanly')"
```

Run the complete local unit and regression test suite:

```bash
cd backend
python -m app.rag.ingest --dry-run
python -m pytest tests/ -v
```

### Current Test Results

| Test milestone | Result |
| :--- | ---: |
| Modules 1ΓÇô3 baseline | 19/19 passed |
| Day 5 ΓÇö RAG and cross-module regression tests | 14/14 passed |
| Day 6 ΓÇö Guarded tools and agent tests | 8/8 passed |
| Day 7 ΓÇö Pipeline, agent, tools and native data tests | 29/29 passed |
| **Complete regression suite** | **70/70 passed** |

The latest local regression run completed in 1.74 seconds with 70 passing tests, zero failures, zero skips and one non-blocking Starlette/AnyIO deprecation warning. The published Day 5 (`da65abf`), Day 6 (`035b7a2`) and Day 7 (`2aec6b8`) code was compared with the corresponding locally tested commits; no tracked-file differences were found. Live Groq/Qdrant validation, live end-to-end API integration, Gmail integration and deployment remain pending.


---

## 9. Day 7 ΓÇö Pipeline, API Routers, CLI & Evaluation

**Status: Complete and locally verified**

- Added end-to-end inquiry orchestration in `backend/app/services/pipeline.py`.
- Added the FastAPI application and secured API routers.
- Added the guarded terminal CLI.
- Added batch evaluation scripts and classification metrics.
- Added frozen dataset splits and native behavioral test cases.
- Added pipeline, agent, tools and native data regression tests.
- Added the V1 offline evaluation report.
- Delivered 21 new files in GitHub commit `2aec6b8`.

### Policy Chunk Validation

| Metric | Result |
| :--- | ---: |
| Active policy documents | 7 |
| Generated chunks | 60 |
| Minimum chunk length | 108 characters |
| Maximum chunk length | 682 characters |
| Average chunk length | 265 characters |
| Unique source anchors | Passed |
| Ground-truth source validation | Passed |

The policy preview is generated locally using:

```bash
cd backend
python -m app.rag.ingest --dry-run
```

The generated `data/policy_chunks_preview.jsonl` file is intentionally excluded from version control.

---

## 10. V1 Offline Evaluation Results

Source: [`reports/report.md`](reports/report.md)

The supplied V1 evaluation report covers 189 labelled student emails.

| Metric | Result |
| :--- | ---: |
| Classification accuracy | 87.8% |
| Macro precision | 93.0% |
| Macro recall | 82.0% |
| Macro F1 score | 87.1% |
| Registration-number extraction accuracy | 100.0% |
| Student-name extraction accuracy | 100.0% |
| Draft produced when expected | 96.8% |
| Escalation correctness | 85.7% |
| Median processing time | 3 ms |
| p95 processing time | 5 ms |
| Inquiries processed | 189 |
| Input/output tokens | 0 / 0 |
| LLM errors | 0 |

> [!IMPORTANT]
> These are supplied offline benchmark results using
> `LLM_PROVIDER=stub`, `RAG_PROVIDER=stub` and `AGENT_ENABLED=0`.
> They are not live Groq or Qdrant performance measurements.
> The benchmark has not been independently rerun during Day 7 integration.

---

## 11. Development Milestones

| Day | Module | GitHub Commit | Cumulative Passing Tests |
| :--- | :--- | :--- | ---: |
| Day 4 | LLM Layer | Baseline | 19 |
| Day 5 | RAG & Knowledge Base | `da65abf` | 33 |
| Day 6 | Guarded Tools & ReAct Agent | `035b7a2` | 41 |
| Day 7 | Pipeline, API, CLI & Evaluation | `2aec6b8` | 70 |

**Overall roadmap progress: 6 of 12 modules complete (50%).**

### Next Milestone ΓÇö Module 7

The next planned deliverable is the Next.js Admin Review Portal,
including authentication, dashboard, inbox, inquiry review,
draft editing, approval workflows, tool catalogue and analytics.

Live service integration, Gmail delivery, containerization,
CI/CD and production deployment remain future milestones.
