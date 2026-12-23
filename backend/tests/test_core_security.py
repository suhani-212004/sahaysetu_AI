"""Standalone unit tests for Module 2 (Backend Core, Security & Identity).

Runs cleanly on its own without app.main, pipeline.py, LLM/RAG providers, or
conftest.py (e.g. `pytest tests/test_core_security.py --noconftest -v`).
"""

from __future__ import annotations

import os
import tempfile
import time
import types

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app import auth, config, db as app_db, models, rate_limit, schemas
from app.services import sender, student_lookup


@pytest.fixture()
def isolated_db():
    """Fresh temporary SQLite DB with foreign keys enabled."""
    tmp_dir = tempfile.mkdtemp(prefix="sahay-mod2-test-")
    db_path = os.path.join(tmp_dir, "mod2.db")
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record) -> None:
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    models.Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------
def test_config_rejects_invalid_app_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(ValueError, match="Invalid APP_ENV"):
        config.load_settings()


def test_config_render_defaults_to_production_and_enforces_secrets(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("ADMIN_PASSWORD", "short")
    monkeypatch.setenv("AUTH_SECRET", "x" * 40)
    with pytest.raises((ValueError, ValidationError)):
        config.load_settings()


def test_config_production_rejects_short_secret_and_wildcard_cors(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ADMIN_PASSWORD", "StrongAdminPass!2026")
    monkeypatch.setenv("AUTH_SECRET", "too-short")
    monkeypatch.setenv("CORS_ORIGINS", "https://sahaysetu-ai.onrender.com")
    with pytest.raises((ValueError, ValidationError)):
        config.load_settings()

    monkeypatch.setenv("AUTH_SECRET", "s" * 40)
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises((ValueError, ValidationError)):
        config.load_settings()

    monkeypatch.setenv("CORS_ORIGINS", "https://sahaysetu-ai.onrender.com")
    prod = config.load_settings()
    assert prod.APP_ENV == "production"


# ---------------------------------------------------------------------------
# db.py & models.py
# ---------------------------------------------------------------------------
def test_normalize_database_url():
    assert app_db.normalize_database_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert app_db.normalize_database_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert (
        app_db.normalize_database_url("postgresql+psycopg://u:p@h/db")
        == "postgresql+psycopg://u:p@h/db"
    )
    assert app_db.normalize_database_url("sqlite:///./collegeflow.db") == "sqlite:///./collegeflow.db"


def test_models_enforce_status_checks_and_foreign_keys(isolated_db):
    ok_inq = models.Inquiry(email_id="MOD2-001", status="processed", sender_email="a@b.edu")
    isolated_db.add(ok_inq)
    isolated_db.commit()

    isolated_db.add(models.Inquiry(email_id="MOD2-BAD", status="bogus_status"))
    with pytest.raises(IntegrityError):
        isolated_db.commit()
    isolated_db.rollback()

    isolated_db.add(models.Draft(inquiry_id=ok_inq.id, body="hi", status="invalid_draft_status"))
    with pytest.raises(IntegrityError):
        isolated_db.commit()
    isolated_db.rollback()

    isolated_db.add(models.Draft(inquiry_id=999999, body="orphan", status="pending"))
    with pytest.raises(IntegrityError):
        isolated_db.commit()
    isolated_db.rollback()

    isolated_db.add(models.AiUsageLog(inquiry_id="MOD2-001", operation="verify", status="weird"))
    with pytest.raises(IntegrityError):
        isolated_db.commit()
    isolated_db.rollback()


# ---------------------------------------------------------------------------
# schemas.py
# ---------------------------------------------------------------------------
def test_schemas_validate_enums_and_reject_extra_fields():
    ok = schemas.ClassificationResult(category="  fees ", intent="check status", urgency="high")
    assert ok.category == "Fees" and ok.urgency == "High"

    with pytest.raises(ValidationError):
        schemas.ClassificationResult(category="FakeCategory", intent="test")

    with pytest.raises(ValidationError):
        schemas.DraftUpdate(body="   ")

    with pytest.raises(ValidationError):
        schemas.ActionNoteRequest(reason="ok", reviewer="spoofed")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        schemas.InboxSyncRequest(email_ids=["../../etc/passwd"])


# ---------------------------------------------------------------------------
# auth.py
# ---------------------------------------------------------------------------
def test_auth_login_verify_revocation_and_malformed_tokens(monkeypatch):
    monkeypatch.setattr(auth.settings, "ADMIN_USERNAME", "unit-admin")
    monkeypatch.setattr(auth.settings, "ADMIN_PASSWORD", "UnitTestPass!2026")
    monkeypatch.setattr(auth.settings, "AUTH_SECRET", "a" * 40)

    token, exp = auth.authenticate_admin("unit-admin", "UnitTestPass!2026")
    assert exp > int(time.time())
    assert auth.verify_access_token(token)["sub"] == "unit-admin"

    with pytest.raises(HTTPException) as exc:
        auth.authenticate_admin("unit-admin", "wrong-password")
    assert exc.value.status_code == 401

    for bad_token in ("héllo.sig", "abc.✓", "abc!.def", "a..b", "", "a." + "b" * 1100):
        with pytest.raises(HTTPException) as exc:
            auth.verify_access_token(bad_token)
        assert exc.value.status_code == 401

    # Rotating ADMIN_PASSWORD revokes previously issued tokens
    monkeypatch.setattr(auth.settings, "ADMIN_PASSWORD", "RotatedStrongPass!2026")
    with pytest.raises(HTTPException) as exc:
        auth.verify_access_token(token)
    assert exc.value.status_code == 401

    # Empty ADMIN_PASSWORD fails closed with 503
    monkeypatch.setattr(auth.settings, "ADMIN_PASSWORD", "")
    with pytest.raises(HTTPException) as exc:
        auth.authenticate_admin("unit-admin", "anything")
    assert exc.value.status_code == 503


# ---------------------------------------------------------------------------
# rate_limit.py
# ---------------------------------------------------------------------------
def test_rate_limiter_sliding_window_and_bounded_keys():
    limiter = rate_limit.SlidingWindowRateLimiter(max_requests=2, window_seconds=0.05, max_keys=2)
    assert limiter.allow("ip1")[0] is True
    assert limiter.allow("ip2")[0] is True

    # Fail closed for brand-new key while table is full of active keys
    allowed, retry_after = limiter.allow("ip3")
    assert allowed is False and retry_after >= 1

    # Existing key still gets its own remaining quota
    assert limiter.allow("ip1")[0] is True
    assert limiter.allow("ip1")[0] is False

    # Expired buckets are pruned so new keys are allowed again
    time.sleep(0.08)
    assert limiter.allow("ip3")[0] is True
    assert len(limiter._hits) == 1


def test_get_client_ip_proxy_safety():
    req = types.SimpleNamespace(
        client=types.SimpleNamespace(host="10.0.0.5"),
        headers={"X-Forwarded-For": "1.2.3.4, 203.0.113.9"},
    )
    assert rate_limit.get_client_ip(req, trust_proxy_headers=False) == "10.0.0.5"
    assert rate_limit.get_client_ip(req, trust_proxy_headers=True) == "203.0.113.9"

    bad = types.SimpleNamespace(
        client=types.SimpleNamespace(host="10.0.0.5"),
        headers={"X-Forwarded-For": "not-an-ip"},
    )
    assert rate_limit.get_client_ip(bad, trust_proxy_headers=True) == "10.0.0.5"


# ---------------------------------------------------------------------------
# services/student_lookup.py
# ---------------------------------------------------------------------------
def test_student_lookup_strict_identity_verification():
    lookup = student_lookup.RosterLookup()

    # Legitimate student with noisy casing/whitespace passes
    rec, probs = lookup.match(
        "  reg2021001  ",
        "  Aarav   Sharma ",
        "  AARAV.SHARMA@student.moderncampus.edu ",
    )
    assert rec is not None and rec.registration_number == "REG2021001" and not probs

    # Sender mismatch rejected and clears record
    rec, probs = lookup.match("REG2021001", "Aarav Sharma", "attacker@gmail.com")
    assert rec is None and "Sender does not match registration number" in probs

    # Substring / partial names rejected and clear record
    for partial in ("a", "Sharma", "Aarav"):
        rec, probs = lookup.match("REG2021001", partial, "aarav.sharma@student.moderncampus.edu")
        assert rec is None and "Claimed name does not match roster record" in probs

    # Unknown explicit reg number does NOT silently fall back to sender email
    rec, probs = lookup.match("REG2021099", "Aarav Sharma", "aarav.sharma@student.moderncampus.edu")
    assert rec is None and "Registration number not found in roster" in probs

    # Blank inputs treated as missing
    rec, probs = lookup.match("   ", "   ", "   ")
    assert rec is None and "No identity information available" in probs


# ---------------------------------------------------------------------------
# services/sender.py
# ---------------------------------------------------------------------------
def test_sender_guards_approval_state_and_headers():
    inquiry = models.Inquiry(
        email_id="SND-1", subject="Bonafide", sender_email="a@b.edu", status="processed"
    )
    pending = models.Draft(body="hello", status="pending", reviewed_by=None, version=1)
    approved = models.Draft(body="hello", status="approved", reviewed_by="admin", version=1)

    with pytest.raises(PermissionError):
        sender.SafeSendStub().send_reply(inquiry, pending)

    assert sender.SafeSendStub().send_reply(inquiry, approved) == "stub-sent::SND-1::v1"

    sent_inquiry = models.Inquiry(
        email_id="SND-2", subject="Bonafide", sender_email="a@b.edu", status="sent"
    )
    with pytest.raises(PermissionError):
        sender.SafeSendStub().send_reply(sent_inquiry, approved)

    crlf_inquiry = models.Inquiry(
        email_id="SND-3",
        subject="Hi\r\nBcc: evil@x.com",
        sender_email="a@b.edu",
        status="processed",
    )
    with pytest.raises(ValueError):
        sender.GmailOAuthSender().send_reply(crlf_inquiry, approved)

    multi_inquiry = models.Inquiry(
        email_id="SND-4",
        subject="Hi",
        sender_email="a@b.edu,evil@x.com",
        status="processed",
    )
    with pytest.raises(ValueError):
        sender.GmailOAuthSender().send_reply(multi_inquiry, approved)
