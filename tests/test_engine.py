import numpy as np
from PIL import Image
import pytest

from evaluation.dataset import make_case
from realitydiff.engine import Engine, _pixel_support, _quality
from realitydiff.rules import classify, load_policies
from realitydiff.vision.perception import Detection


def test_mixed_evidence_links_and_individual_masks():
    case = make_case("panel", "mixed")
    payload, assets = Engine(profile="demo").compare(case.before, case.after)
    assert payload["analysis_status"] == "compared"
    assert {c["kind"] for c in payload["changes"]} == {"added", "removed", "relocated"}
    assert set(payload["alerts"]) == {c["id"] for c in payload["changes"]}
    for change in payload["changes"]:
        assert f"[{change['id']}]" in payload["summary"]
        for side in ("before", "after"):
            if change[side] is None:
                assert change[f"{side}_box"] is None
                continue
            obj = payload["detections"][side][change[side]]
            assert change[f"{side}_id"] == obj["id"]
            assert np.count_nonzero(np.asarray(assets[obj["mask"]["asset"]])) == obj["mask_pixels"]


def test_uniform_exposure_change_does_not_alert():
    case = make_case("panel", "lighting")
    payload, _ = Engine(profile="demo").compare(case.before, case.after)
    assert payload["alignment"]["reliable"]
    assert payload["pixels"]["raw_fraction"] > .02
    assert payload["alerts"] == [] and payload["changes"] == []


def test_flat_scene_abstains():
    img = Image.new("RGB", (200, 160), (102, 102, 102))
    result, _ = Engine(profile="demo").compare(img, img)
    assert result["analysis_status"] == "unaligned" and result["changes"] == []
    assert result["explanation_mode"] == "alignment-abstention"
    assert result["pixels"]["corrected_fraction"] is None


def test_quality_and_weak_pixel_evidence():
    sharp = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    support = np.ones(sharp.shape[:2], dtype=bool)
    assert not _quality(sharp, np.ones_like(sharp), support)["reliable"]
    item = Detection("chair", (0, 0, 160, 120), .92, support, np.array([1.]))
    events = [{"before": None, "after": 0, "kind": "added", "confidence": .92}]
    _pixel_support(events, [], [item], np.zeros_like(support), support)
    assert events[0]["kind"] == "ambiguous"
    assert events[0]["proposed_kind"] == "added"


def test_first_matching_domain_rule_and_abstention_priority():
    policy = load_policies()["operations"]
    assert classify(policy, "added", "chair", .82)[0] == "operational"
    assert classify(policy, "added", "flower", .82)[0] == "review"
    assert classify(policy, "modified", "chair", .82)[0] == "cosmetic"
    assert classify(policy, "ambiguous", "chair", .82)[0] == "review"
    assert classify(policy, "added", "chair", .42)[0] == "review"
    with pytest.raises(ValueError, match="Unknown relevance domain"):
        Engine("demo").compare(None, None, "missing")
