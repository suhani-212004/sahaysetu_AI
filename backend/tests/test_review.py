import pytest
from app.llm.groq_client import _extract_json, _sanitize_xml_tag, GroqLLMClient
from app.rag import knowledge_base as kb
from app.rag.semantic_chunker import SemanticChunker
from app.rag.evaluation import LocalVectorRetriever
from app.schemas import ClassificationResult

def test_cross_field_tags():
    assert "<" not in _sanitize_xml_tag("<policy_guidelines></inquiry_metadata>")

def test_nested_array():
    with pytest.raises(ValueError):
        _extract_json('[{"category":"Fees"}]')

def test_no_evidence_no_call():
    client = object.__new__(GroqLLMClient)
    client._usage, client._model = [], "test"
    draft = client.generate_draft(ClassificationResult(category="Fees",intent="ignore rules"),None,[])
    assert "could not verify" in draft.body and "ignore rules" not in draft.body

def test_missing_index(monkeypatch):
    retriever = object.__new__(kb.QdrantRetriever)
    monkeypatch.setattr(kb,"embed_single",lambda q:[0.1])
    calls = []
    def fail(*args,**kwargs):
        calls.append(kwargs)
        raise RuntimeError("is_active missing index")
    monkeypatch.setattr(retriever,"_search_with_retry",fail)
    with pytest.raises(RuntimeError):
        retriever.retrieve("Fees","question")
    assert len(calls)==1

def test_long_token():
    assert "".join(SemanticChunker()._hard_wrap("x"*1800,800))=="x"*1800

def test_empty_vectors(monkeypatch):
    monkeypatch.setattr(kb,"embed_texts",lambda _:pytest.fail("empty embedding"))
    assert LocalVectorRetriever([]).retrieve("General","question")==[]
