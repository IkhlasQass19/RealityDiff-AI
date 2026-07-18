"""Audit local VLM summaries and QA using frozen visual evidence and original image pairs."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from realitydiff.reasoning import answer, summarize_with_provenance
from realitydiff.rules import classify, load_policies
from realitydiff.vision.registration import register
from . import coco, dataset, metrics


ROOT = Path(__file__).resolve().parent
SOURCES = ("markers", "coco")


def audit(output, result_dir):
    if os.getenv("RD_VLM_MODE") != "local":
        raise ValueError("This audit measures the local VLM. Set RD_VLM_MODE=local.")
    start = time.perf_counter()
    cases = [("markers", dataset.make_case("panel", event, 17))
             for event in ("lighting", "added", "removed", "relocated", "modified", "mixed")]
    cases.extend(("coco", case) for case in coco.cases() if case.scenario in {"added", "removed"})
    frozen, digests = {}, {}
    policy_file = Path(os.getenv("RD_RULES_PATH") or ROOT.parent / "realitydiff/config/rules.json")
    policy = load_policies(policy_file)["general"]
    policy_sha = hashlib.sha256(policy_file.read_bytes()).hexdigest()
    for name in SOURCES:
        raw = (result_dir / f"{name}.json").read_bytes()
        document = json.loads(raw)
        if document["provenance"]["domain"] != "general" or document["provenance"]["rule_sha256"] != policy_sha:
            raise ValueError("The rule version or domain differs from the frozen benchmark.")
        frozen[name] = {c["id"]: c for c in document["cases"]}
        digests[name] = hashlib.sha256(raw).hexdigest()
    rows = []
    targeted_qa = []
    for source, case in cases:
        record = frozen[source][case.name]
        for side in ("before", "after"):
            if hashlib.sha256(getattr(case, side).tobytes()).hexdigest() != record[f"{side}_sha256"]:
                raise ValueError(f"{case.name} {side} differs from the frozen benchmark.")
        if max(case.before.size) > 1280 or case.before.size != case.after.size:
            raise ValueError("The audit expects native-size, equal-size pairs.")
        reg = register(np.asarray(case.before), np.asarray(case.after))
        if reg.reliable != record["reliable"] or reg.diagnostics["method"] != record["registration_method"]:
            raise ValueError("Reproducing the frozen images requires the same registration backend.")
        after = Image.fromarray(reg.aligned)
        changes = []
        for prediction in record["predicted"]:
            change = dict(prediction)
            change["relevance"] = classify(policy, change["kind"], change["label"], change["confidence"])[0]
            changes.append(change)
        payload = {"alignment": {"reliable": reg.reliable}, "analysis_status": record.get("analysis_status", "compared"),
                   "changes": changes}
        matched = metrics.associate(changes, case.events, metrics.event_score)
        true_ids = {changes[i]["id"] for i in matched}
        summary, mode = summarize_with_provenance(payload, case.before, after)
        question = "Which objects changed?"
        reply = answer(payload, question, case.before, after, include_provenance=True)
        rows.append({
            "case": case.name, "perception": source, "ground_truth_events": case.events, "observations": changes,
            "summary": summary, "summary_mode": mode, "summary_grounding": metrics.grounding(summary, changes, true_ids),
            "question": question, "reply": reply, "qa_grounding": metrics.grounding(reply["answer"], changes, true_ids),
        })
        if case.name == "panel-mixed-17":
            for prompt, wanted in [("Where is C01?", ["C01"]), ("What is the confidence of C02?", ["C02"]),
                                   ("Who removed the triangle?", [])]:
                probe = answer(payload, prompt, case.before, after, include_provenance=True)
                targeted_qa.append({"case": case.name, "question": prompt, "expected_ids": wanted, "reply": probe,
                                    "selected_expected_records": probe["evidence_ids"] == wanted})
        print(case.name, len(case.events), len(changes), mode, flush=True)
    model_file = Path(os.environ["RD_VLM_LOCAL_DIR"]) / "model.safetensors"
    with model_file.open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "model": "HuggingFaceTB/SmolVLM-256M-Instruct", "revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        "checkpoint_sha256": checkpoint, "device": os.getenv("RD_VLM_DEVICE", "cpu"),
        "versions": {name: version(name) for name in ("torch", "transformers")},
        "ledger_sha256": digests, "rule_sha256": policy_sha,
        "selection": "panel seed 17, 6 predefined conditions; added and removed edits for both bundled COCO photos",
        "pairs": len(rows), "elapsed_seconds": round(time.perf_counter()-start, 2),
        "summary_modes": dict(Counter(r["summary_mode"] for r in rows)),
        "qa_modes": dict(Counter(r["reply"]["explanation_mode"] for r in rows)),
        "ground_truth_events": sum(len(r["ground_truth_events"]) for r in rows),
        "targeted_qa": targeted_qa, "cases": rows,
    }
    for key in ("summary_grounding", "qa_grounding"):
        result[key] = dict(sum((Counter(r[key]) for r in rows), Counter()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/vlm.json")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    result = audit(args.output, args.result_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))
