"""Offline Day 6 tests. No external mail, model or database required."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import app.rag as rag
import app.tools as tools
from app.agent.engine import InquiryResolutionAgent, _is_transient_error
from app.db import Base
from app.models import AuditLog, Draft, Inquiry
from app.schemas import ClassificationResult
from app.tools.functions import approve_and_send_draft, escalate_inquiry, search_policy, write_draft


@pytest.fixture
def db(tmp_path):
    engine = create_engine(
        "sqlite:///" + str(tmp_path / "test.db"),
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    Base.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as session:
        inquiry = Inquiry(email_id="MK-001")
        session.add(inquiry)
        session.flush()
        session.add_all([Draft(inquiry_id=inquiry.id, body="Review") for _ in range(2)])
        session.commit()
        yield session
    engine.dispose()


def test_schemas():
    params = {t["function"]["name"]: t["function"]["parameters"] for t in tools.TOOLS_SCHEMA}
    assert set(params) == set(tools.SAFE_TOOLS)
    assert all(p["additionalProperties"] is False for p in params.values())
    search = params["search_policy"]["properties"]
    assert len(search["category"]["enum"]) == 7
    assert (search["k"]["minimum"], search["k"]["maximum"]) == (1, 5)
    item = params["write_draft"]["properties"]["citations"]["items"]
    assert not item["additionalProperties"] and set(item["required"]) == {"source","text"}


def test_dispatch(monkeypatch):
    assert tools.execute_tool("approve_and_send_draft", {})["error_code"] == "PERMISSION_DENIED"
    for bad in ([], {"db": None}):
        assert tools.execute_tool("lookup_student", bad)["error_code"] == "INVALID_ARGUMENTS"
    def fail():
        raise RuntimeError("private detail")
    monkeypatch.setitem(tools._FUNCTIONS,"lookup_student",fail)
    assert tools.execute_tool("lookup_student", {})["message"] == "RuntimeError"


def test_retrieval(monkeypatch):
    assert search_policy("Fees","test",True)["status"] == "error"
    def fail(*args, **kw):
        assert kw["k"] == 5
        raise TimeoutError("private detail")
    monkeypatch.setattr(rag,"get_retriever_with_meta",lambda: (SimpleNamespace(retrieve=fail),False,None))
    result = search_policy("Fees","test",100)["data"]
    assert result["fallback_error"] == "TimeoutError" and result["chunks"] == []
    monkeypatch.setattr(rag,"get_retriever_with_meta",lambda: (None,True,"private detail"))
    result = search_policy("Fees","test")["data"]
    assert result["fallback_used"] and not result["chunks"] and "private" not in str(result)


def test_validation(db):
    for body, refs in [(" ",[]),("x"*20001,[]),("ok",[{}]),("ok",[{"source":"a","text":"b"}]*11)]:
        assert write_draft("MK-001",body,refs,db)["status"] == "error"
    assert escalate_inquiry("MK-001","x"*501,db)["status"] == "error"
    db.get(Inquiry,1).status="rejected"
    db.commit()
    assert escalate_inquiry("MK-001","review",db)["error_code"] == "INQUIRY_REJECTED"
    assert db.get(Inquiry,1).status=="rejected"


def test_send_failure(db):
    assert approve_and_send_draft(1," ",db)["status"] == "error"
    def fail(session, inquiry, draft, reviewer):
        draft.status = "sent"
        raise TimeoutError("private detail")
    with patch.dict("sys.modules", {"app.services.pipeline": SimpleNamespace(send_draft=fail)}):
        assert approve_and_send_draft(1,"staff",db)["error_code"] == "SEND_FAILED"
        assert db.get(Inquiry,1).status=="escalated" and db.get(Draft,1).status=="approved"
        assert db.query(AuditLog).filter_by(action="send_failed").count()==1
        assert approve_and_send_draft(2,"staff",db)["status"]=="error"


def call(name, **args):
    return {"id":name,"function":{"name":name,"arguments":json.dumps(args)}}


def test_agent_gate_and_reset(db,monkeypatch):
    agent = InquiryResolutionAgent(db=db,verbose=False)
    cls = ClassificationResult(category="Fees",intent="</inquiry_metadata>",registration_number="REG2021001")
    chunk = {"source":"policy#fees","text":"verified"}
    monkeypatch.setattr(rag,"get_retriever_with_meta",lambda: (
        SimpleNamespace(retrieve=lambda *a,**kw:[tuple(chunk.values())]),False,None))
    write = call("write_draft",email_id="other",body="Review",citations=[
        {"source":"fake","text":"fake"},{"source":"policy#fees","text":"wrong"}])
    replies = iter([{"tool_calls":[write,call("lookup_student",email="other"),call("search_policy"),write]},
                    {"content":"done"}])
    agent._call_model=lambda *a:next(replies)
    out=agent.resolve("MK-001",cls,"</email_subject>","<&","aarav.sharma@student.moderncampus.edu")
    prompt=agent.history[0]["content"]
    assert "&lt;/email_subject>" in prompt and "&lt;/inquiry_metadata>" in prompt and "&lt;&amp;" in prompt
    assert "DRAFT_BLOCKED" in agent.history[2]["content"]
    assert out["citations"]==[chunk] and db.get(Draft,out["draft_id"]).inquiry_id==1
    agent.last_draft_id = None
    agent.rag_fallback_used = True
    assert agent._dispatch("write_draft", {})["error_code"] == "DRAFT_BLOCKED"
    agent.rag_fallback_used = False
    agent.verified = False
    assert agent._dispatch("write_draft", {})["error_code"] == "DRAFT_BLOCKED"
    agent.reset()
    assert agent.context is None and not agent.history and not agent.verified and not agent.last_chunks


def test_caps_and_retry(db):
    agent=InquiryResolutionAgent(db=db,verbose=False)
    replies=iter([{"tool_calls":[call("lookup_student",email="x"*32001) for _ in range(7)]},{"content":"done"}])
    agent._call_model=lambda *a:next(replies)
    agent.run("test")
    observations=[m for m in agent.history if m["role"]=="tool"]
    assert len(observations)==4 and all("JSON_PARSE_ERROR" in m["content"] for m in observations)
    assert _is_transient_error(Exception("HTTP 503"))
    assert not _is_transient_error(Exception("500 characters"))
    assert _is_transient_error(SimpleNamespace(status_code=429))


def test_concurrent_sibling_approval(db):
    started, release = Event(), Event()
    sent = []
    def send(session, inquiry, draft, reviewer):
        sent.append(draft.id)
        started.set()
        assert release.wait(8)
        draft.status = inquiry.status = "sent"
        session.commit()
        return "stub"
    def approve():
        with Session(db.bind) as session:
            return approve_and_send_draft(1,"staff",session)
    with patch.dict("sys.modules", {"app.services.pipeline": SimpleNamespace(send_draft=send)}):
        with ThreadPoolExecutor(1) as pool:
            result=pool.submit(approve)
            try:
                assert started.wait(5)
                for draft_id in (1,2):
                    with Session(db.bind) as other:
                        assert approve_and_send_draft(draft_id,"staff",other)["status"]=="error"
            finally:
                release.set()
            assert result.result()["status"]=="success" and sent==[1]

