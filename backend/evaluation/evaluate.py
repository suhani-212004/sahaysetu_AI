"""Automated evaluation -> reports/report.md (mentor metric 5).

Runs every labelled email in data/eval_dataset/student_emails.jsonl through
the real backend pipeline (no shortcuts, no direct access to expected labels),
compares predictions with expectations, computes classification and extraction
metrics plus latency/token stats, and writes a Markdown report.

Usage (from backend/):
    python -m evaluation.evaluate [--tag V1]
Re-run with --tag V2 after prompt/retrieval improvements and keep both
reports for the V1-vs-V2 comparison. Never edit the dataset labels between
runs to move the numbers.
"""

from __future__ import annotations

import argparse
import os
import statistics
from pathlib import Path

# Isolate evaluation into its own database so it never touches the app database.
REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("DATABASE_URL", "sqlite:///./eval_run.db")

from app.config import settings  # noqa: E402
from app.db import SessionLocal, init_db  # noqa: E402
from app.models import AiUsageLog, Draft, Inquiry  # noqa: E402
from app.services.pipeline import load_eval_dataset, run_inquiry  # noqa: E402
from evaluation import metrics  # noqa: E402


def evaluate(tag: str) -> Path:
    if Path("eval_run.db").exists():
        os.remove("eval_run.db")
    init_db()
    rows = load_eval_dataset()

    records = []
    for row in rows:
        inquiry = run_inquiry(row)
        records.append((row, inquiry))

    def expected_category(row, inquiry):
        if row["expected_category"] == "Duplicate":
            return "Duplicate" if inquiry.duplicate else inquiry.category
        return inquiry.category

    actual_cat = [row["expected_category"] for row, _ in records]
    pred_cat = [expected_category(row, inq) for row, inq in records]

    acc = metrics.accuracy(actual_cat, pred_cat)
    macro_p, macro_r, macro_f1 = metrics.macro_prf(actual_cat, pred_cat)

    reg_ok, name_ok, esc_ok, action_ok = [], [], [], []
    latencies, in_tok, out_tok, errors = [], 0, 0, 0
    db = SessionLocal()
    try:
        for row, inquiry in records:
            reg_ok.append((row.get("expected_registration_number") or None) == (inquiry.registration_number or None))
            name_ok.append((row.get("expected_student_name") or None) == (inquiry.student_name or None))
            esc_ok.append(bool(row["expected_escalation"]) == bool(inquiry.requires_human_review))
            expected_action = row["expected_action"]
            if expected_action.startswith("Generate"):
                draft = db.query(Draft).filter(Draft.inquiry_id == inquiry.id).first()
                action_ok.append(draft is not None and draft.body.strip() != "")
            elif expected_action == "No response needed":
                action_ok.append(inquiry.category == "General")
            elif expected_action == "Discard":
                action_ok.append(inquiry.status == "discarded")
            elif expected_action == "Flag duplicate":
                action_ok.append(inquiry.duplicate)
            else:
                action_ok.append(inquiry.requires_human_review)
            latencies.append(sum((inquiry.stage_timings_ms or {}).values()))
        usage_rows = db.query(AiUsageLog).all()
        in_tok = sum(u.input_tokens or 0 for u in usage_rows)
        out_tok = sum(u.output_tokens or 0 for u in usage_rows)
        errors = sum(1 for u in usage_rows if u.status == "error")
    finally:
        db.close()

    total_ms = statistics.median(latencies) if latencies else 0
    p95_ms = metrics.percentile([float(v) for v in latencies], 0.95)

    report_dir = REPO_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / ("report.md" if tag == "V1" else f"report_{tag}.md")

    lines = [
        "# CollegeFlow AI — Evaluation Report",
        "",
        f"Run tag: **{tag}**  ",
        f"Dataset: `data/eval_dataset/student_emails.jsonl` ({len(records)} labelled emails)",
        "",
        "## Classification",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Accuracy | {acc:.1%} |",
        f"| Precision (macro) | {macro_p:.1%} |",
        f"| Recall (macro) | {macro_r:.1%} |",
        f"| F1 (macro) | {macro_f1:.1%} |",
        "",
        "## Extraction and routing",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Registration-number field accuracy | {metrics.field_accuracy([], []) if not reg_ok else sum(reg_ok)/len(reg_ok):.1%} |",
        f"| Student-name field accuracy | {(sum(name_ok)/len(name_ok)) if name_ok else 0:.1%} |",
        f"| Draft produced when expected | {(sum(action_ok)/len(action_ok)) if action_ok else 0:.1%} |",
        f"| Escalation correctness | {(sum(esc_ok)/len(esc_ok)) if esc_ok else 0:.1%} |",
        "",
        "## System performance (measured on this run)",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Median total processing time | {total_ms:.0f} ms |",
        f"| p95 total processing time | {p95_ms:.0f} ms |",
        f"| Input / output tokens | {in_tok:,} / {out_tok:,} |",
        f"| Inquiries processed | {len(records)} |",
        f"| LLM errors | {errors} |",
        "",
        "## Confusion (actual -> predicted counts)",
        "",
    ]
    for label, row in metrics.confusion(actual_cat, pred_cat).items():
        lines.append(f"- {label}: {row}")
    lines += [
        "",
        f"_Numbers above are produced by evaluation/evaluate.py using "
        f"LLM_PROVIDER={settings.LLM_PROVIDER}, RAG_PROVIDER={settings.RAG_PROVIDER}, "
        f"AGENT_ENABLED={int(settings.AGENT_ENABLED)}._",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path} — accuracy={acc:.1%}, macro F1={macro_f1:.1%}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="V1")
    evaluate(parser.parse_args().tag)
