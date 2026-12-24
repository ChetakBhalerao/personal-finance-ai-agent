import chromadb
import insurance_rag


def test_split_text_creates_overlapping_chunks():
    text = "A" * 1000
    chunks = insurance_rag.split_text(text, chunk_size=400, overlap=100)

    assert len(chunks) == 4
    assert len(chunks[0]) == 400


def test_ask_insurance_question_with_in_memory_chroma(monkeypatch):
    temp_client = chromadb.EphemeralClient()
    temp_collection = temp_client.get_or_create_collection("test_insurance")

    temp_collection.add(
        ids=["doc1-p3-c0"],
        documents=[
            "Aspire Insurance Certificate\nPlan Opted: Family Floater\nBase Sum Insured: INR 10,00,000"
        ],
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        metadatas=[{"document_id": "doc1", "page": 3}],
    )

    monkeypatch.setattr(insurance_rag, "collection", temp_collection)
    monkeypatch.setattr(
        insurance_rag.ollama,
        "embed",
        lambda **kwargs: {"embeddings": [[0.1, 0.2, 0.3, 0.4]]},
    )

    class DummyMessage:
        content = "- **Plan Type:** Family Floater\n- **Base Sum Insured:** INR 10,00,000 (Page 3)"

    class DummyResponse:
        message = DummyMessage()

    monkeypatch.setattr(
        insurance_rag.ollama,
        "chat",
        lambda **kwargs: DummyResponse(),
    )

    answer = insurance_rag.ask_insurance_question("What is my sum insured?")
    assert "10,00,000" in answer
    assert "Page 3" in answer
