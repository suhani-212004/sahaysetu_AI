# CollegeFlow AI — Evaluation Report

Run tag: **V1**

Dataset: `data/eval_dataset/student_emails.jsonl` (189 labelled emails)

## Classification

| Metric | Result |
|---|---|
| Accuracy | 87.8% |
| Precision (macro) | 93.0% |
| Recall (macro) | 82.0% |
| F1 (macro) | 87.1% |

## Extraction and routing

| Metric | Result |
|---|---|
| Registration-number field accuracy | 100.0% |
| Student-name field accuracy | 100.0% |
| Draft produced when expected | 96.8% |
| Escalation correctness | 85.7% |

## System performance (measured on this run)

| Metric | Result |
|---|---|
| Median total processing time | 3 ms |
| p95 total processing time | 5 ms |
| Input / output tokens | 0 / 0 |
| Inquiries processed | 189 |
| LLM errors | 0 |

## Confusion (actual -> predicted counts)

- Scholarship: {'Scholarship': 15, 'Certificate': 2}
- General: {'General': 23, 'Examination': 1, 'Certificate': 1}
- Fees: {'Fees': 37, 'General': 4}
- Certificate: {'Certificate': 28, 'General': 3}
- Admission: {'General': 3, 'Admission': 8}
- Examination: {'Examination': 28, 'General': 4}
- Irrelevant: {'General': 4, 'Irrelevant': 1, 'Attendance': 1}
- Attendance: {'Attendance': 16}
- Duplicate: {'Duplicate': 10}

_Numbers above are produced by evaluation/evaluate.py using LLM_PROVIDER=stub, RAG_PROVIDER=stub, AGENT_ENABLED=0._