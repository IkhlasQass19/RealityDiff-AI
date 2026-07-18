"""Produce measured end-to-end benchmark evidence using the actual application engine."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import time

from realitydiff.engine import Engine
from . import coco, dataset
from .metrics import aggregate, evaluate_case

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def metadata(engine,suite):
    packages = {}
    for name in ("numpy","pillow","scipy","opencv-python","opencv-python-headless","torch","ultralytics",
                 "open-clip-torch","segment-anything"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    weights = {}
    if engine.profile=="learned":
        for key in ("RD_YOLO_WEIGHTS","RD_SAM_WEIGHTS","RD_CLIP_WEIGHTS"):
            p = Path(os.environ[key])
            weights[key] = {"file":p.name, "sha256":sha(p)}
    source = [*sorted((ROOT/"realitydiff").rglob("*.py")),*sorted((ROOT/"evaluation").glob("*.py")),
              *sorted((ROOT/"realitydiff"/"config").glob("*.json"))]
    cfg = {key:os.environ.get(key,default) for key,default in (
        ("RD_DETECTION_THRESHOLD",".35"),("RD_MAX_DETECTIONS","64"),("RD_DEVICE","cpu"),
        ("RD_MAX_SIDE","1280"),("RD_CLIP_MODEL","ViT-B-32"),("RD_SAM_TYPE","vit_b"))}
    return {"suite":suite,"profile":engine.profile,"domain":"general","python":platform.python_version(),
            "platform":platform.platform(),"configuration":cfg,"packages":packages,"weights":weights,
            "rule_sha256":sha(os.environ.get("RD_RULES_PATH") or ROOT/"realitydiff/config/rules.json"),
            "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in source},
            "started_utc":datetime.now(timezone.utc).isoformat()}


def pct(v):
    return "n/a" if v is None else f"{100*v:.1f}%"


def markdown(report):
    total = report["metrics"]
    p = report["provenance"]
    lines = [f"# {p['suite'].upper()} benchmark results","",
             f"Measured using the **{p['profile']}** profile on {total['coverage']['scored']} labelled pairs. "
             f"{len(total['reviews'])} additional review challenges are reported separately.","",
             "| Measurement | Precision | Recall | F1 | TP / FP / FN |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for title,key in [("Object detections","detection"),("Typed, localized change events","events"),
                      ("Semantic change flag per pair","semantic_pair"),("Raw pixel flag per pair","pixel_pair")]:
        m = total[key]
        lines.append(f"| {title} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {m['tp']} / {m['fp']} / {m['fn']} |")
    s,m,g,n,c = (total[k] for k in ("segmentation","matching","grounding","nuisance","coverage"))
    lines += ["",f"- Mean instance segmentation IoU on {s['matched']} matched detections was {pct(s['matched_iou'])}. "
              f"Across all {s['truth']} labelled instances, counting missed detections as zero, mean IoU was {pct(s['end_to_end_iou'])}.",
              f"- {m['correct']} of {m['truth']} known surviving identities were correctly linked ({pct(m['accuracy'])}).",
              f"- {g['supported']} of {g['assertions']} object assertions cited a record with the matching label and change type "
              f"({pct(g['evidence_precision'])}). {g['visually_correct']} of {g['assertions']} also matched a labelled change "
              f"({pct(g['visual_precision'])}).",
              f"- {n['semantic_flags']} of {n['pairs']} non-change pairs received a semantic change flag. "
              f"{n['operational_alerts']} triggered an operational alert. The raw pixel baseline flagged {n['pixel_flags']}.",
              f"- {c['accepted']} of {c['scored']} scored pairs passed the registration and image-quality gates.",
              "", "## Results by scenario", "",
              "| Scenario | Pairs | Accepted | Semantic flags | Raw flags | Actual positive pairs | Event TP / FP / FN |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,metrics in report["scenarios"].items():
        sem,base,event = (metrics[k] for k in ("semantic_pair","pixel_pair","events"))
        cover = metrics["coverage"]
        lines.append(f"| {name} | {cover['scored']} | {cover['accepted']} | {sem['tp']+sem['fp']} | "
                     f"{base['tp']+base['fp']} | {sem['tp']+sem['fn']} | {event['tp']} / {event['fp']} / {event['fn']} |")
    if total["reviews"]:
        lines += ["", "## Review challenges", "", "| Case | Analysis accepted | Ambiguous evidence | Operational alert |",
                  "| --- | --- | --- | --- |"]
        for row in total["reviews"]:
            lines.append(f"| {row['id']} | {row['accepted']} | {row['ambiguity_seen']} | {row['operational_alert']} |")
    lines += ["", "## Interpretation", ""]
    if p["suite"]=="coco":
        lines += ["This is a small COCO sanity check using controlled edits, with repeated measurements of the same two scenes. "
                  "A pair-level true positive may have the wrong object class. The typed event and visual-grounding rows measure that distinction. "
                  "Erasing a polygon creates synthesis artifacts. Inverse edits reverse the direction of the same evidence."]
    else:
        lines += ["The marker profile recognizes isolated saturated geometric shapes. It was evaluated on a procedurally rendered board "
                  "and composites of two public photographs. The faint additions stress its color threshold. "
                  "The full-color natural-photo controls stress its tendency to interpret unrelated color regions as markers."]
    lines += ["", "The companion JSON records individual predictions, true events, citations, execution configuration and model hashes. "
              "The two suites exercise different profiles and cannot be averaged into a field accuracy estimate. "
              "See [the benchmark protocol](../README.md) for eligibility rules, definitions and limitations.", ""]
    return "\n".join(lines)


def execute(args):
    suite = args.suite
    profile = "learned" if suite=="coco" else "demo"
    engine = Engine(profile=profile)
    if engine.maximum < 640:
        raise ValueError("Use RD_MAX_SIDE>=640 to preserve the benchmark's labelled coordinate system")
    records = dataset.cases() if suite=="markers" else coco.cases(args.annotations,args.images,args.limit)
    result = {"provenance":metadata(engine,suite),"cases":[]}
    if args.annotations:
        result["provenance"]["annotations_sha256"] = sha(args.annotations)
    started = time.monotonic()
    for case in records:
        payload, assets = engine.compare(case.before,case.after,domain="general")
        row = evaluate_case(case,payload,assets)
        row["before_sha256"] = hashlib.sha256(case.before.tobytes()).hexdigest()
        row["after_sha256"] = hashlib.sha256(case.after.tobytes()).hexdigest()
        result["cases"].append(row)
        print(f"{row['id']}  {payload['analysis_status']}  {[(x['kind'],x['label']) for x in row['predicted']]}", flush=True)
    rows = result["cases"]
    result["metrics"] = aggregate(rows)
    for group in ("scenario","source"):
        result[group+"s"] = {k:aggregate([r for r in rows if r[group]==k and r["task"]=="scored"])
                             for k in sorted({r[group] for r in rows if r["task"]=="scored"})}
    result["provenance"]["inference_and_scoring_seconds"] = round(time.monotonic()-started,2)
    result["provenance"]["explanation_modes"] = dict(Counter(r["explanation_mode"] for r in rows))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/(suite+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.output/(suite+".md")).write_text(markdown(result))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["markers","coco"],default="markers")
    parser.add_argument("--output",type=Path,default=ROOT/"evaluation/results")
    parser.add_argument("--annotations",type=Path,help="Optional local COCO instances JSON")
    parser.add_argument("--images",type=Path,help="Directory containing local COCO photos")
    parser.add_argument("--limit",type=int,default=2,help="Maximum eligible COCO scenes")
    args=parser.parse_args()
    if args.limit<1:
        parser.error("--limit must be positive")
    execute(args)
