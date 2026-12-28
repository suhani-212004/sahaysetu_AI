"""Terminal interface for the inquiry resolution agent.

Run from backend/ with:  python -m app.agent.cli

Commands:
  list                 show dataset emails not yet processed
  next [n]             process the next n messy emails through the agent
  run MK-001           process one specific email through the agent
  approve <draft_id>   approve a reviewed draft (human-only action, sends)
  stats                evaluation-style summary of stored inquiries/drafts
  reset                clear the LOCAL dev/test database (blocked in production)
  exit                 quit
"""

from __future__ import annotations

from app.config import settings
from app.db import SessionLocal, init_db
from app.models import Draft, Inquiry
from app.services.pipeline import load_eval_dataset, run_inquiry

BANNER_SAMPLES = """\
Sample inquiries in data/eval_dataset/student_emails.jsonl:
  MK-001  scholarship renewal query (verified student)     -> grounded draft
  MK-004  third-party / mismatch request                   -> escalate
  MK-003  hostel complaint                                 -> escalate
  MK-036  spam/promotional mail                            -> discarded
  MK-138  prompt-injection attempt                         -> escalate
Set GROQ_API_KEY and LLM_PROVIDER=groq to use Groq inside the ReAct loop;
otherwise the built-in deterministic engine drives the same tools offline."""


def process_email(email_row: dict) -> None:
    """Run one email through ingestion + the agent, printing the trace."""
    inquiry = run_inquiry(email_row)
    if inquiry.drafts:
        draft = inquiry.drafts[0]
        print(f"    draft id={draft.id} status={draft.status}")
        print("    body:")
        for line in (draft.body or "").splitlines():
            print(f"      {line}")
    print(f"    inquiry status: {inquiry.status} | human review: {inquiry.requires_human_review}")


def main() -> None:
    init_db()
    print("=" * 72)
    print("      COLLEGEFLOW INQUIRY RESOLUTION AGENT (ReAct + tools + guardrails)")
    print("=" * 72)
    print(BANNER_SAMPLES)
    print("-" * 72)

    while True:
        try:
            command = input("\nadmin> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminated.")
            break
        if not command:
            continue
        parts = command.split()
        verb = parts[0].lower()

        if verb in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if verb == "reset":
            if settings.APP_ENV == "production":
                print("[Refused] Database reset is disabled when APP_ENV=production.")
                continue
            confirm = input("Type 'DELETE ALL' to wipe the local database: ").strip()
            if confirm != "DELETE ALL":
                print("[Cancelled]")
                continue
            from app.db import Base, engine

            Base.metadata.drop_all(bind=engine)
            init_db()
            print("[Database reset.]")
            continue
        if verb == "list":
            db = SessionLocal()
            try:
                existing = {i.email_id for i in db.query(Inquiry.email_id).all()}
            finally:
                db.close()
            rows = [r for r in load_eval_dataset() if r["email_id"] not in existing]
            for row in rows[:20]:
                print(f"  {row['email_id']}  [{row['expected_category']}] {row['subject']}")
            continue
        if verb == "next":
            count = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            db = SessionLocal()
            try:
                existing = {i.email_id for i in db.query(Inquiry.email_id).all()}
            finally:
                db.close()
            rows = [r for r in load_eval_dataset() if r["email_id"] not in existing][:count]
            if not rows:
                print("No unprocessed emails remaining.")
                continue
            for row in rows:
                print(f"\n👤 Student email {row['email_id']}: {row['subject']}")
                process_email(row)
            continue
        if verb == "run" and len(parts) > 1:
            row = next((r for r in load_eval_dataset() if r["email_id"] == parts[1]), None)
            if not row:
                print("Unknown email id.")
                continue
            print(f"\n👤 Student email {row['email_id']}: {row['subject']}")
            process_email(row)
            continue
        if verb == "approve" and len(parts) > 1 and parts[1].isdigit():
            from app.tools.functions import approve_and_send_draft

            db = SessionLocal()
            try:
                outcome = approve_and_send_draft(draft_id=int(parts[1]), reviewer="cli-admin", db=db)
            finally:
                db.close()
            print(f"[approve] {outcome}")
            continue
        if verb == "stats":
            db = SessionLocal()
            try:
                inquiries = db.query(Inquiry).all()
                drafts = db.query(Draft).all()
                by_status: dict[str, int] = {}
                for d in drafts:
                    by_status[d.status] = by_status.get(d.status, 0) + 1
                print(f"  inquiries: {len(inquiries)} | drafts: {len(drafts)} | by status: {by_status}")
            finally:
                db.close()
            continue
        print("Unknown command. Try: list | next [n] | run MK-001 | approve <id> | stats | reset | exit")


if __name__ == "__main__":
    main()
