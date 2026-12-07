from app.rag import process_question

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
            return ("I don’t have enough information in the gym FAQ to answer that.", 10.0, 20, 10, 30, "fake-llm-model", "fake-generation-1")
        if len(generation_calls) == 2: 
            return ("The gym allows guest passes.", 12.0, 25, 10, 35, "fake-llm-model", "fake-generation-2")

    monkeypatch.setattr("app.rag.retrieve", fake_retrieve)
    monkeypatch.setattr("app.rag.generation", fake_generation)

    result = process_question("Can I bring a guest?", request_id="test-123")
    
    assert calls == [2,20]
    assert len(generation_calls) == 2
    assert result["request_id"] == "test-123"
    assert result["fallback_used"] is True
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
            return ("The gym allows guest passes.", 10.0, 20, 10, 30, "fake-llm-model", "fake-generation-1")

    monkeypatch.setattr("app.rag.retrieve", fake_retrieve)
    monkeypatch.setattr("app.rag.generation", fake_generation)

    result = process_question("Can I bring a guest?")
    assert calls == [2]
    assert len(generation_calls) == 1

    assert result["fallback_used"] is False
    assert result["answer"] == "The gym allows guest passes."