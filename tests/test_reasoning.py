import json

import httpx
import numpy as np
from PIL import Image
import pytest

from realitydiff import reasoning, search


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.delenv("RD_VLM_SEND_IMAGES", raising=False)
    monkeypatch.delenv("RD_VLM_MODE", raising=False)
    return {
        "alignment": {"reliable": True},
        "changes": [
            {"id": "C01", "kind": "added", "label": "triangle", "relevance": "operational",
             "before_box": None, "after_box": [60, 40, 80, 60], "confidence": 0.88},
            {"id": "C02", "kind": "modified", "label": "circle", "relevance": "cosmetic",
             "before_box": [5, 6, 12, 24], "after_box": [5, 6, 12, 24], "confidence": 0.65},
        ],
    }


def test_cites_facts_and_keeps_uncertainty(comparison):
    text = reasoning.summarize(comparison)
    assert "added [C01]" in text and "potentially modified [C02]" in text
    result = reasoning.answer(comparison, "Where is the added triangle?")
    assert result["evidence_ids"] == ["C01"]
    assert "(60, 40, 80, 60)" in result["answer"]
    assert "65%" in reasoning.answer(comparison, "What is the confidence of C02?")["answer"]
    assert reasoning.answer(comparison, "Which changes are important?")["evidence_ids"] == ["C01"]
    assert reasoning.answer(comparison, "Which changes are cosmetic?")["evidence_ids"] == ["C02"]
    assert "2 matching findings" in reasoning.answer(comparison, "How many changes?")["answer"]


def test_abstains_for_wrong_alignment_unknown_queries_and_causes(comparison):
    assert reasoning.answer(comparison, "Was the forklift added?")["evidence_ids"] == []
    assert reasoning.answer(comparison, "Who removed the triangle?")["evidence_ids"] == []
    assert reasoning.answer(comparison, "What changed in C47?")["evidence_ids"] == []
    comparison["alignment"]["reliable"] = False
    assert reasoning.summarize(comparison) == reasoning.NO_ALIGNMENT
    assert reasoning.answer(comparison, "What changed?")["answer"] == reasoning.NO_ALIGNMENT


def test_empty_support(comparison):
    comparison["changes"].clear()
    assert reasoning.summarize(comparison) == reasoning.NO_CHANGES


def test_external_images_require_explicit_configuration(comparison, monkeypatch):
    monkeypatch.setenv("RD_VLM_BASE_URL", "https://vlm.example.invalid/v1")
    monkeypatch.setenv("RD_VLM_MODEL", "vision")
    def unexpected_request(*args):
        pytest.fail("contacted a provider without explicit image transmission")
    monkeypatch.setattr(reasoning, "_post_plan", unexpected_request)
    image = Image.new("RGB", (8, 8))
    assert reasoning.summarize_with_provenance(comparison, image, image)[1] == "template"


@pytest.mark.parametrize("invalid", [
    {"clauses": [{"id": "C02", "kind": "modified", "detail": "observation"}]},
    {"clauses": [{"id": "X99", "kind": "removed", "detail": "observation"}]},
    {"clauses": [{"id": "C01", "kind": "removed", "detail": "confidence"}]},
    {"clauses": [{"id": "C01", "kind": "added", "detail": "confidence", "explanation": "theft"}]},
    {"clauses": [{"id": "C01", "kind": "added", "detail": "by an employee"}]},
    {"clauses": [[]]},
])
def test_provider_output_requires_exact_evidence(invalid, comparison, monkeypatch):
    monkeypatch.setenv("RD_VLM_SEND_IMAGES", "1")
    monkeypatch.setenv("RD_VLM_BASE_URL", "https://vlm.example.invalid/v1")
    monkeypatch.setenv("RD_VLM_MODEL", "vision")
    monkeypatch.setattr(reasoning, "_post_plan", lambda *a: invalid)
    image = Image.new("RGB", (10, 10))
    text, mode = reasoning.summarize_with_provenance(comparison, image, image)
    assert mode == "template-fallback"
    assert text == reasoning.summarize(comparison)


def test_compatible_vlm_wire_format_and_grounded_generation(comparison, monkeypatch):
    def provider(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers.get("Authorization") == "Bearer secret"
        body = json.loads(request.content)
        assert body["model"] == "test-vision"
        content = body["messages"][1]["content"]
        images = [c for c in content if c["type"] == "image_url"]
        assert len(images) == 2 and all(c["image_url"]["url"].startswith("data:image/jpeg;base64,") for c in images)
        spec = json.loads(content[0]["text"])
        plan = [{"id": r["id"], "kind": r["kind"], "detail": spec["required_detail"] or "region"}
                for r in reversed(spec["evidence"])]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"clauses": plan})}}]})

    monkeypatch.setenv("RD_VLM_SEND_IMAGES", "1")
    monkeypatch.setenv("RD_VLM_BASE_URL", "https://vlm.example.invalid/v1")
    monkeypatch.setenv("RD_VLM_MODEL", "test-vision")
    monkeypatch.setenv("RD_VLM_API_KEY", "secret")
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(provider), **kwargs))
    image = Image.new("RGB", (17, 29))
    text, mode = reasoning.summarize_with_provenance(comparison, image, image)
    assert mode == "vision-language-plan"
    assert text.index("[C02]") < text.index("[C01]") and "(60, 40, 80, 60)" in text
    answer = reasoning.answer(comparison, "What is the confidence of the circle?", image, image)
    assert answer["evidence_ids"] == ["C02"] and "65%" in answer["answer"]


def test_hash_search_reproducible_and_synonym_sensitive(monkeypatch):
    monkeypatch.setenv("RD_SEARCH_MODE", "hash")
    moved = search.encode("moved circle")
    assert moved.dtype == np.float32 and moved.shape == (512,)
    np.testing.assert_array_equal(moved, search.encode("relocated circles"))
    assert np.dot(moved, search.encode("relocated circle")) > np.dot(moved, search.encode("removed triangle"))
    assert np.isclose(np.linalg.norm(search.encode(" ")), 1.)
    assert search.space_id() == search.HASH_SPACE


def test_missing_learned_search_artifact_is_an_error(monkeypatch, tmp_path):
    search._clip_config.cache_clear()
    monkeypatch.setenv("RD_SEARCH_MODE", "clip")
    monkeypatch.setenv("RD_CLIP_WEIGHTS", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="local"):
        search.encode("circle")


def test_unknown_space_is_an_error(monkeypatch):
    monkeypatch.setenv("RD_SEARCH_MODE", "wrong")
    with pytest.raises(ValueError, match="RD_SEARCH_MODE"):
        search.space_id()


def test_quality_abstention_preserves_uncertainty(comparison):
    comparison["analysis_status"] = "insufficient_quality"
    message, mode = reasoning.summarize_with_provenance(comparison)
    assert mode == "quality-abstention"
    assert reasoning.answer(comparison, "What changed?") == {"answer": message, "evidence_ids": []}
