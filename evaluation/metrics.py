"""Benchmarks use half-open boxes, one-to-one assignment, independent truth and explicit denominators."""
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS = {"added", "removed", "relocated", "modified"}


def iou(a, b):
    if a is None or b is None:
        return float(a is None and b is None)
    area = lambda x: max(0,x[2]-x[0])*max(0,x[3]-x[1])
    both = area((max(a[0],b[0]), max(a[1],b[1]), min(a[2],b[2]), min(a[3],b[3])))
    return both / max(area(a)+area(b)-both,1e-9)


def associate(pred, truth, score):
    """Maximize count of assignments >= .50, breaking ties with overlap."""
    if not pred or not truth:
        return {}
    similarities = np.array([[score(p,t) for t in truth] for p in pred])
    eligible = similarities >= .5
    weights = np.where(eligible, min(len(pred),len(truth))+1+similarities, 0)
    pi, ti = linear_sum_assignment(weights, maximize=True)
    return {int(i):int(j) for i,j in zip(pi,ti) if eligible[i,j]}


def counts(pred, actual, matched):
    return {"tp":matched, "fp":pred-matched, "fn":actual-matched}


def prf(c):
    tp,fp,fn = (c[k] for k in ("tp","fp","fn"))
    return {**c, "precision":ratio(tp,tp+fp), "recall":ratio(tp,tp+fn),
            "f1":ratio(2*tp,2*tp+fp+fn)}


def ratio(n,d):
    return round(float(n)/d,6) if d else None


def event_score(p,t):
    if p["kind"]!=t["kind"] or p["label"]!=t["label"]:
        return 0.
    return min(iou(p[k],t[k]) for k in ("before_box","after_box"))


def grounding(summary, changes, true_ids):
    """Check cited assertions against records, then check the cited event against ground truth."""
    sources = {r["id"]:r for r in changes}
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+",summary.strip()) if s.strip()]
    supported = factual = total = 0
    seen = set()
    for sentence in sentences:
        ids = re.findall(r"\[([^\[\]]+)\]",sentence)
        # A report with zero evidence is graded separately as a pair-level status.
        if not ids and not changes:
            continue
        total += 1
        row = sources.get(ids[0]) if len(ids)==1 else None
        if row and row["id"] not in seen:
            seen.add(row["id"])
            phrase = sentence.replace("_"," ").lower()
            if re.search(r"\b"+re.escape(row["label"].replace("_"," ").lower())+r"\b",phrase) and re.search(
                    r"\b"+re.escape(row["kind"])+r"\b",phrase):
                supported += 1
                factual += row["id"] in true_ids
    return {"supported":supported, "visually_correct":factual, "assertions":total,
            "evidence_records":len(changes), "cited_records":len(seen)}


def evaluate_case(case,payload,assets):
    reliable = payload["analysis_status"]=="compared"
    predicted = [r for r in payload["changes"] if r["kind"] in KINDS]
    expected = case.events
    assignment = associate(predicted,expected,event_score)
    true_ids = {predicted[i]["id"] for i in assignment}
    loc = {}
    seg_sum, seg_matches, seg_truth = 0.,0,0
    found = {"tp":0,"fp":0,"fn":0}
    for side in ("before","after"):
        truth = getattr(case,side+"_objects")
        dets = payload["detections"][side]
        ids = associate(dets,truth,lambda d,t: iou(d["box"],case.reference_box(t,side)) if d["label"]==t.label else 0.)
        loc[side] = {i:truth[j].identity for i,j in ids.items()}
        for k,v in counts(len(dets),len(truth),len(ids)).items():
            found[k] += v
        seg_truth += len(truth)
        for i,j in ids.items():
            target = np.asarray(case.reference_mask(truth[j],side))>0
            seg_matches += 1
            region = np.zeros_like(target)
            link = dets[i]["mask"]
            if link:
                x,y = link["origin"]
                patch = np.asarray(assets[link["asset"]])>0
                h,w = patch.shape
                region[y:y+h,x:x+w] = patch
            seg_sum += float(np.count_nonzero(region & target)/max(1,np.count_nonzero(region | target)))
    common = {obj.identity for obj in case.before_objects} & {obj.identity for obj in case.after_objects}
    correct_links = set()
    proposed_links = 0
    for m in payload["matches"]:
        if m["before"] is None or m["after"] is None or m["kind"]=="ambiguous":
            continue
        proposed_links += 1
        left = loc["before"].get(m["before"])
        if left is not None and left==loc["after"].get(m["after"]):
            correct_links.add(left)
    raw = payload["pixels"]["raw_fraction"]
    return {"id":case.name,"source":case.source,"scenario":case.scenario,"task":case.task,
            "reliable":reliable,"registration_reason":payload["alignment"]["reason"],
            "registration_method":payload["alignment"].get("method"),"raw_fraction":raw,
            "binary_truth":bool(expected),"pixel_positive":raw>=.01,"semantic_positive":bool(predicted),
            "operational_alert":bool(payload["alerts"]),"ambiguity_seen":any(r["kind"]=="ambiguous" for r in payload["changes"]),
            "detection":found,"events":counts(len(predicted),len(expected),len(assignment)),
            "segmentation":{"iou_sum":seg_sum,"matched":seg_matches,"truth":seg_truth},
            "matching":{"correct":len(correct_links),"truth":len(common),"proposed":proposed_links},
            "grounding":grounding(payload["summary"],payload["changes"],true_ids),
            "truth":expected,"predicted":[{k:r[k] for k in ("id","kind","label","before_box","after_box","confidence")} for r in payload["changes"]],
            "explanation":payload["summary"],"explanation_mode":payload.get("explanation_mode","template" if not payload["changes"] else "unknown")}


def aggregate(rows):
    scored = [r for r in rows if r["task"]=="scored"]
    result = {}
    for typ in ("pixel","semantic"):
        predicted = sum(r[typ+"_positive"] for r in scored)
        truth = sum(r["binary_truth"] for r in scored)
        tp = sum(r["binary_truth"] and r[typ+"_positive"] for r in scored)
        result[typ+"_pair"] = prf(counts(predicted,truth,tp))
    for kind in ("detection","events"):
        result[kind] = prf({k:sum(r[kind][k] for r in scored) for k in ("tp","fp","fn")})
    fields = {
        "segmentation": ("iou_sum", "matched", "truth"),
        "matching": ("correct", "truth", "proposed"),
        "grounding": ("supported", "visually_correct", "assertions", "evidence_records", "cited_records"),
    }
    for kind, keys in fields.items():
        result[kind] = {key: sum(row[kind][key] for row in scored) for key in keys}
    s = result["segmentation"]
    s.update(matched_iou=ratio(s["iou_sum"],s["matched"]),end_to_end_iou=ratio(s["iou_sum"],s["truth"]))
    m = result["matching"]
    m.update(accuracy=ratio(m["correct"],m["truth"]), precision=ratio(m["correct"],m["proposed"]))
    g = result["grounding"]
    g.update(evidence_precision=ratio(g["supported"],g["assertions"]),
             visual_precision=ratio(g["visually_correct"],g["assertions"]),
             citation_coverage=ratio(g["cited_records"],g["evidence_records"]))
    negatives = [r for r in scored if not r["binary_truth"]]
    result["coverage"] = {"accepted":sum(r["reliable"] for r in scored),"scored":len(scored)}
    result["nuisance"] = {"pairs":len(negatives),"accepted":sum(r["reliable"] for r in negatives),
                          "semantic_flags":sum(r["semantic_positive"] for r in negatives),
                          "operational_alerts":sum(r["operational_alert"] for r in negatives),
                          "pixel_flags":sum(r["pixel_positive"] for r in negatives)}
    result["reviews"] = [{"id":r["id"],"task":r["task"],"accepted":r["reliable"],"ambiguity_seen":r["ambiguity_seen"],
                          "operational_alert":r["operational_alert"],"semantic_positive":r["semantic_positive"]}
                         for r in rows if r["task"]!="scored"]
    return result
