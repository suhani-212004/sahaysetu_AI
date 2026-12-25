"""StubRetriever — built-in policy snippets for offline use.

Used when RAG_PROVIDER=stub (default). No external service needed.
Keeps tests, CI and demos deterministic.
"""

from __future__ import annotations

STUB_POLICIES: list[dict] = [
    {
        "source": "Bonafide Policy",
        "category": "Certificate",
        "text": "Bonafide certificates, NOC, character certificates and transcript requests must be submitted through the student portal under Certificates section. Standard processing takes 3 working days. For urgent cases like education loans or visa applications, processing can be expedited to 1 working day. Students must provide their registration number in the application.",
    },
    {
        "source": "Examination Policy",
        "category": "Examination",
        "text": "Admit cards and hall tickets become available on the exam portal 10 days before the examination date. If you encounter any display errors or issues downloading your admit card, the Exam Cell will resolve these within 2 working days. Students wishing to apply for revaluation must submit their application within 7 days of result publication using the prescribed form along with the applicable fee.",
    },
    {
        "source": "Fee Payment Policy",
        "category": "Fees",
        "text": "When fee payments show as pending after a successful bank transaction, our system automatically reconciles these discrepancies within 48 hours. If you need a duplicate fee receipt, you can download it from the Accounts section of the student portal. Refund requests are processed only after the Refund Committee verifies your application and transaction reference. Please note that refund confirmations are not sent via email - check the portal for status updates.",
    },
    {
        "source": "Attendance Policy",
        "category": "Attendance",
        "text": "Students whose attendance falls below 75% may apply for condonation by submitting the prescribed form along with supporting documents. Medical leave applications require a registered medical certificate to be submitted within 7 days of returning to campus. All condonation requests are reviewed and approved by the Attendance Committee based on the genuineness of the circumstances presented.",
    },
    {
        "source": "Scholarship Policy",
        "category": "Scholarship",
        "text": "Merit-based scholarships require students to maintain a minimum CGPA of 8.0 throughout their enrollment. Renewal applications are opened at the beginning of each academic year through the scholarship portal. Students must submit their latest marksheet and updated income certificate with their renewal application. All scholarship approval and disbursement decisions are made by the Scholarship Committee.",
    },
    {
        "source": "Admission Policy",
        "category": "Admission",
        "text": "Document verification for newly admitted students is completed within 15 working days of submission. You can check your verification status anytime on the admission portal. If you need to cancel your admission, please submit a cancellation request to the Registrar's office using the official cancellation form.",
    },
    {
        "source": "General Policy",
        "category": "General",
        "text": "Complaints regarding college facilities should be directed to the Facilities Desk for prompt resolution. Requests for corrections to student records must be submitted to the Records Office using the official form along with valid ID proof. Please note that emails that cannot be clearly identified as student inquiries may not receive a response.",
    },
]


class BaseRetriever:
    def retrieve(self, category: str, query: str, k: int = 2) -> list[tuple[str, str]]:
        raise NotImplementedError


class StubRetriever(BaseRetriever):
    """Keyword-scored retriever over the built-in policy snippets."""

    def retrieve(self, category: str, query: str, k: int = 2) -> list[tuple[str, str]]:
        qwords = set((query or "").lower().split())
        cat_norm = (category or "").strip().lower()
        scored = []
        for p in STUB_POLICIES:
            score = 1 if p["category"].strip().lower() == cat_norm else 0
            score += len(qwords & set(p["text"].lower().split()))
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [p for s, p in scored[:k] if s > 0]
        if not top:
            top = [p for _, p in scored if p["category"].strip().lower() == cat_norm][:1]
        return [(p["source"], p["text"]) for p in top]
