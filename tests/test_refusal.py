from app.rag import process_question
import pytest
from types import SimpleNamespace
from app.rag import generation

def test_refusal_fallback(monkeypatch):
    calls = []
    generation_calls = []

    def fake_retrieve(question, n_results):
        calls.append(n_results)
        return (
        ["Example FAQ"],
        ["faq-1"],
        [0.2],
        "fake-embedding-model",
        10.0,
        5.0,
        8,
        "fake-request-1",
        )

    def fake_generation(question, retrieved_strings):
        generation_calls.append(question)

        if len(generation_calls) == 1:
            return ("The available FAQ information is insufficient to answer your question.", True,  10.0, 20, 10, 30, "fake-llm-model", "fake-generation-1")
        if len(generation_calls) == 2: 
            return ("The gym allows guest passes.", False, 12.0, 25, 10, 35, "fake-llm-model", "fake-generation-2")

    monkeypatch.setattr("app.rag.retrieve", fake_retrieve)
    monkeypatch.setattr("app.rag.generation", fake_generation)

    result = process_question("Can I bring a guest?", request_id="test-123")
    
    assert calls == [2,20]
    assert len(generation_calls) == 2
    assert result["request_id"] == "test-123"
    assert result["fallback_used"] is True
    assert result["refused"] is False
    assert result["answer"] == "The gym allows guest passes."

def test_normal_answer(monkeypatch):
    calls = []
    generation_calls = []

    def fake_retrieve(question, n_results):
        calls.append(n_results)
        return (
        ["Example FAQ"],
        ["faq-1"],
        [0.2],
        "fake-embedding-model",
        10.0,
        5.0,
        8,
        "fake-request-1",
        )

    def fake_generation(question, retrieved_strings):
        generation_calls.append(question)

        if len(generation_calls) == 1:
            return ("The gym allows guest passes.", False, 10.0, 20, 10, 30, "fake-llm-model", "fake-generation-1")

    monkeypatch.setattr("app.rag.retrieve", fake_retrieve)
    monkeypatch.setattr("app.rag.generation", fake_generation)

    result = process_question("Can I bring a guest?")
    assert calls == [2]
    assert result["refused"] is False
    assert len(generation_calls) == 1

    assert result["fallback_used"] is False
    assert result["answer"] == "The gym allows guest passes."

def test_refusal_after_fallback(monkeypatch):
    calls = []
    generation_calls = []

    def fake_retrieve(question, n_results):
        calls.append(n_results)
        return (
        ["Example FAQ"],
        ["faq-1"],
        [0.2],
        "fake-embedding-model",
        10.0,
        5.0,
        8,
        "fake-request-1",
        )

    def fake_generation(question, retrieved_strings):
        generation_calls.append(question)

        if len(generation_calls) == 1:
            return ("The available FAQ information is insufficient to answer your question.", True,  10.0, 20, 10, 30, "fake-llm-model", "fake-generation-1")
        if len(generation_calls) == 2: 
            return ("The FAQ still contains insufficient information.", True, 12.0, 25, 10, 35, "fake-llm-model", "fake-generation-2")

    monkeypatch.setattr("app.rag.retrieve", fake_retrieve)
    monkeypatch.setattr("app.rag.generation", fake_generation)

    result = process_question("Can I bring a guest?", request_id="test-123")
    
    assert calls == [2,20]
    assert len(generation_calls) == 2
    assert result["request_id"] == "test-123"
    assert result["fallback_used"] is True
    assert result["refused"] is True
    assert result["answer"] == "The FAQ still contains insufficient information."

def test_missing_parsed_response(monkeypatch):
    fake_response = SimpleNamespace(model="fake-llm-model", _request_id="fake-request-123", output_parsed=None)
    def fake_parse(model, instructions, input, text_format):
        return fake_response
    monkeypatch.setattr("app.rag.client.responses.parse", fake_parse)
    with pytest.raises(RuntimeError, match="Parsed response is missing."):
        question = "Can I bring a guest"
        retrieved_strings = ["Example FAQ"]
        generation(question, retrieved_strings)
        