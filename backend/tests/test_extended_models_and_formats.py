"""Extended backend tests covering DOCX uploads, raw text generation, BART-base switching, and error states."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from backend.app.core.config import BackendSettings, PROJECT_ROOT
from backend.app.main import create_app


@pytest.fixture
def client(tmp_path: Path):
    cfg = BackendSettings()
    cfg.temp_upload_dir = tmp_path / "temp_uploads_ext"
    cfg.temp_upload_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(app_settings=cfg)
    with TestClient(app) as test_client:
        yield test_client


def test_docx_upload_and_bart_base_lazy_model_generation(client: TestClient):
    """Verifies DOCX extraction and lazy loading of the fresh BART-base rerun checkpoint."""
    docx_bytes = (PROJECT_ROOT / "tests" / "fixtures" / "earth_space_biology_notes.docx").read_bytes()
    upload_resp = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "earth_space_biology_notes.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload_resp.status_code == 200
    doc_data = upload_resp.json()
    assert doc_data["file_type"] == ".docx"
    assert doc_data["sentence_count"] >= 5

    gen_resp = client.post(
        "/api/v1/generate",
        json={
            "document_id": doc_data["document_id"],
            "model_id": "bart-base",
            "num_questions": 2,
            "difficulty": "Any",
        },
    )
    assert gen_resp.status_code == 200
    payload = gen_resp.json()
    assert payload["model_id"] == "bart-base"
    assert payload["generated_count"] >= 1

    bart_status = client.get("/api/v1/models/bart-base/status").json()
    assert bart_status["loaded"] is True
    assert bart_status["available"] is True


def test_generation_error_states(client: TestClient):
    """Checks 404/422 sanitized error responses for missing documents and short text."""
    missing_doc = client.post(
        "/api/v1/generate",
        json={
            "document_id": "nonexistent_doc_999",
            "model_id": "flan-t5-base",
            "num_questions": 3,
        },
    )
    assert missing_doc.status_code == 404
    assert "detail" in missing_doc.json()

    short_text = client.post(
        "/api/v1/generate",
        json={
            "raw_text": "Too short.",
            "model_id": "flan-t5-base",
            "num_questions": 3,
        },
    )
    assert short_text.status_code == 422

    missing_quiz = client.get("/api/v1/quizzes/does_not_exist")
    assert missing_quiz.status_code == 404


def test_topic_targeted_rag_generation_and_citations(client: TestClient):
    """Verifies Hybrid RAG retrieves topic-specific chunks and exposes citations post-submit."""
    multi_topic_text = (
        "Third normal form eliminates transitive functional dependencies in relational schemas. "
        "ACID database transactions ensure atomicity, consistency, isolation, and durability. "
        "B-tree indexes speed up range queries in PostgreSQL tables. "
        "\n\n"
        "Photosynthesis occurs inside plant chloroplasts using chlorophyll pigments to absorb sunlight. "
        "The Calvin cycle converts carbon dioxide into glucose molecules in green leaves. "
        "Stomata regulate gas exchange across plant leaf surfaces."
    )
    gen_resp = client.post(
        "/api/v1/generate",
        json={
            "raw_text": multi_topic_text,
            "document_name": "cs_and_bio_notes.txt",
            "model_id": "t5-small",
            "num_questions": 1,
            "topic_query": "ACID database transactions and normal form",
            "retrieval_mode": "hybrid",
            "retrieval_top_k": 2,
        },
    )
    assert gen_resp.status_code == 200
    payload = gen_resp.json()
    assert payload["stats"]["rag_enabled"] is True
    assert payload["stats"]["topic_query"] == "ACID database transactions and normal form"
    assert payload["stats"]["retrieval_mode"] == "hybrid"
    assert payload["stats"]["retrieved_chunks_count"] >= 1
    assert payload["stats"]["total_indexed_chunks"] >= 1

    quiz_resp = client.get(f"/api/v1/quizzes/{payload['quiz_id']}")
    assert quiz_resp.status_code == 200
    q_id = quiz_resp.json()["questions"][0]["question_id"]

    submit_resp = client.post(
        f"/api/v1/quizzes/{payload['quiz_id']}/submit",
        json={"answers": {q_id: quiz_resp.json()["questions"][0]["options"][0]}},
    )
    assert submit_resp.status_code == 200
    first_result = submit_resp.json()["results"][0]
    assert first_result["source_document"] == "cs_and_bio_notes.txt"
    assert first_result["source_chunk_id"] is not None
    assert isinstance(first_result["retrieval_score"], float)
