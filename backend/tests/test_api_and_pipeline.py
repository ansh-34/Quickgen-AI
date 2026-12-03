"""Backend API, security validation, lazy model loading, and real FLAN-T5 integration tests."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from backend.app.core.config import BackendSettings, PROJECT_ROOT
from backend.app.main import create_app
from backend.app.services.model_service import is_checkpoint_available


@pytest.fixture
def isolated_app(tmp_path: Path):
    """Creates a FastAPI app with an isolated temporary upload directory."""
    cfg = BackendSettings()
    cfg.temp_upload_dir = tmp_path / "temp_uploads"
    cfg.temp_upload_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(app_settings=cfg)
    with TestClient(app) as client:
        yield app, client, cfg


def test_health_and_lazy_startup(isolated_app):
    """Verifies health API and confirms no large Seq2Seq model is eagerly loaded on startup."""
    _, client, _ = isolated_app
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["default_model_id"] == "flan-t5-base"
    assert body["available_models_count"] == 4
    assert body["loaded_model_id"] is None
    assert body["model_service_status"] == "ready"


def test_model_registry_paths_and_status(isolated_app):
    """Checks all 4 model entries, BART rerun checkpoint path, and status endpoint."""
    _, client, cfg = isolated_app
    registry = cfg.get_model_registry()
    assert registry["bart-base"].checkpoint_dir.parts[-2:] == ("bart_base_sciq_rerun", "best_model")
    for model_id, entry in registry.items():
        assert is_checkpoint_available(entry.checkpoint_dir), f"Missing checkpoint for {model_id}"

    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["default_model_id"] == "flan-t5-base"
    ids = {m["model_id"]: m for m in payload["models"]}
    assert set(ids.keys()) == {"flan-t5-base", "t5-base", "t5-small", "bart-base"}
    assert ids["flan-t5-base"]["is_default"] is True
    assert all(m["available"] is True and m["loaded"] is False for m in ids.values())

    status_resp = client.get("/api/v1/models/bart-base/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["available"] is True
    assert status_resp.json()["loaded"] is False

    missing_resp = client.get("/api/v1/models/nonexistent-model/status")
    assert missing_resp.status_code == 404


def test_upload_validation_extraction_and_cleanup(isolated_app):
    """Tests PDF extraction, invalid/empty/traversal/oversized rejections, and temp cleanup."""
    _, client, cfg = isolated_app

    pdf_bytes = (PROJECT_ROOT / "sample_lecture_notes.pdf").read_bytes()
    ok_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample_lecture_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert ok_resp.status_code == 200
    doc_data = ok_resp.json()
    assert doc_data["filename"] == "sample_lecture_notes.pdf"
    assert doc_data["word_count"] > 20
    assert doc_data["sentence_count"] > 0
    assert doc_data["suggested_max_questions"] >= 1
    assert list(cfg.temp_upload_dir.glob("upload_*")) == []

    # Path traversal blocked
    trav_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../secret.txt", b"Hello world sample sentence for testing quizgen.", "text/plain")},
    )
    assert trav_resp.status_code == 400

    # Unsupported extension blocked
    ext_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert ext_resp.status_code == 400

    # Spoofed PDF bytes blocked
    fake_pdf = client.post(
        "/api/v1/documents/upload",
        files={"file": ("fake.pdf", b"not actually a pdf header", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # Whitespace-only TXT rejected cleanly
    empty_txt = client.post(
        "/api/v1/documents/upload",
        files={"file": ("blank.txt", b"   \n\t   ", "text/plain")},
    )
    assert empty_txt.status_code == 422


def test_upload_size_limit_enforced(tmp_path: Path):
    """Enforces configurable maximum upload size with HTTP 413."""
    cfg = BackendSettings()
    cfg.temp_upload_dir = tmp_path / "temp_small"
    cfg.max_upload_size_bytes = 64
    app = create_app(app_settings=cfg)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("large.txt", b"A" * 200, "text/plain")},
        )
        assert resp.status_code == 413


def test_quiz_creation_answer_hiding_and_scoring(isolated_app):
    """Unit-tests QuizService answer hiding before submit and exact grading breakdown."""
    app, client, _ = isolated_app
    quiz = app.state.quiz_service.create_quiz(
        document_name="physics.txt",
        model_id="flan-t5-base",
        model_name="FLAN-T5-base",
        validated_mcqs=[
            {
                "question": "Which subatomic particle carries a positive electric charge?",
                "options": ["Electron", "Proton", "Neutron", "Photon"],
                "correct_answer": "Proton",
                "difficulty": "Easy",
                "explanation": "Protons carry a positive electric charge inside the nucleus.",
                "source_context": "Protons carry a positive electric charge inside the atomic nucleus.",
            },
            {
                "question": "Which particle orbits outside the atomic nucleus?",
                "options": ["Electron", "Quark", "Proton", "Neutron"],
                "correct_answer": "Electron",
                "difficulty": "Medium",
                "explanation": "Electrons orbit the nucleus.",
                "source_context": "Negatively charged electrons orbit the atomic nucleus.",
            },
            {
                "question": "Which particle has zero electric charge?",
                "options": ["Electron", "Proton", "Neutron", "Positron"],
                "correct_answer": "Neutron",
                "difficulty": "Easy",
                "explanation": "Neutrons are electrically neutral.",
                "source_context": "Neutrons carry no electric charge.",
            },
        ],
    )

    public_resp = client.get(f"/api/v1/quizzes/{quiz.quiz_id}")
    assert public_resp.status_code == 200
    public_data = public_resp.json()
    assert public_data["total_questions"] == 3
    for q in public_data["questions"]:
        assert len(q["options"]) == 4
        assert "correct_answer" not in q
        assert "explanation" not in q

    # Results endpoint blocks access before submission
    early_results = client.get(f"/api/v1/quizzes/{quiz.quiz_id}/results")
    assert early_results.status_code == 409

    q1, q2, _q3 = public_data["questions"]
    submit_resp = client.post(
        f"/api/v1/quizzes/{quiz.quiz_id}/submit",
        json={
            "answers": {
                q1["question_id"]: "Proton",
                q2["question_id"]: "Proton",  # Incorrect
                # q3 left unanswered
            }
        },
    )
    assert submit_resp.status_code == 200
    graded = submit_resp.json()
    assert graded["total_questions"] == 3
    assert graded["correct_answers"] == 1
    assert graded["incorrect_answers"] == 1
    assert graded["unanswered_questions"] == 1
    assert graded["score"] == 1
    assert graded["percentage"] == pytest.approx(33.33, abs=0.05)
    assert len(graded["results"]) == 3
    assert graded["results"][0]["is_correct"] is True
    assert graded["results"][0]["explanation"]

    cached_results = client.get(f"/api/v1/quizzes/{quiz.quiz_id}/results")
    assert cached_results.status_code == 200
    assert cached_results.json()["score"] == 1


def test_real_end_to_end_pdf_to_flan_t5_quiz_and_grading(isolated_app):
    """Full end-to-end integration test using actual local FLAN-T5-base weights on sample PDF."""
    _, client, _ = isolated_app

    pdf_bytes = (PROJECT_ROOT / "sample_lecture_notes.pdf").read_bytes()
    upload_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample_lecture_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    doc_id = upload_resp.json()["document_id"]

    gen_resp = client.post(
        "/api/v1/generate",
        json={
            "document_id": doc_id,
            "model_id": "flan-t5-base",
            "num_questions": 3,
            "difficulty": "Any",
        },
    )
    assert gen_resp.status_code == 200
    gen_data = gen_resp.json()
    assert gen_data["model_id"] == "flan-t5-base"
    assert gen_data["generated_count"] >= 1
    quiz_id = gen_data["quiz_id"]

    # Confirm FLAN-T5-base is now lazily loaded while others remain unloaded
    status_flan = client.get("/api/v1/models/flan-t5-base/status").json()
    status_bart = client.get("/api/v1/models/bart-base/status").json()
    assert status_flan["loaded"] is True
    assert status_bart["loaded"] is False

    quiz_resp = client.get(f"/api/v1/quizzes/{quiz_id}")
    assert quiz_resp.status_code == 200
    quiz = quiz_resp.json()
    assert quiz["total_questions"] == gen_data["generated_count"]

    answers = {}
    for q in quiz["questions"]:
        assert len(q["options"]) == 4
        assert len({opt.lower() for opt in q["options"]}) == 4
        assert "correct_answer" not in q
        answers[q["question_id"]] = q["options"][0]

    submit_resp = client.post(
        f"/api/v1/quizzes/{quiz_id}/submit",
        json={"answers": answers},
    )
    assert submit_resp.status_code == 200
    graded = submit_resp.json()
    assert graded["total_questions"] == quiz["total_questions"]
    assert graded["unanswered_questions"] == 0
    assert graded["correct_answers"] + graded["incorrect_answers"] == graded["total_questions"]
    for item in graded["results"]:
        assert item["correct_answer"] in item["options"]
        assert item["explanation"]
