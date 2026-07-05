"""Grounded explanation plans. Untrusted provider prose is never rendered."""

import base64
from io import BytesIO
import json
import logging
import os
import re
from urllib.parse import urlparse

import httpx
from PIL import Image

LOG = logging.getLogger(__name__)
NO_QUALITY = "Image quality is insufficient for reliable object comparison. Object changes are undetermined."
NO_ALIGNMENT = "The views could not be reliably aligned. Object changes are undetermined."
NO_CHANGES = "The comparison found no object-level change in the aligned inspection area."
NO_SUPPORT = "The recorded evidence does not establish that. Ask about a detected change, its region, or its confidence."
CAUSE = "These captures record appearances at two times. The evidence does not establish a cause, an actor, or the time of the event."
FORMS = {
    "added": "was detected only in the later view and is classified as added",
    "removed": "was detected only in the earlier view and is classified as removed",
    "relocated": "matched across the views and appears relocated",
    "modified": "matched across the views and appears potentially modified",
    "ambiguous": "has an ambiguous correspondence and requires review",
}
DETAILS = {"observation", "region", "confidence", "relevance"}
KIND_WORDS = {
    "added": {"add", "added", "addition", "additions", "new", "appeared", "appear"},
    "removed": {"remove", "removed", "removal", "removals", "missing", "disappeared", "gone"},
    "relocated": {"move", "moved", "relocated", "relocation", "shifted"},
    "modified": {"modified", "modification", "altered", "appearance"},
    "ambiguous": {"ambiguous", "ambiguity", "uncertain", "unresolved"},
}
CAUSE_RE = re.compile(r"\b(why|who|when|cause[ds]?|caused by|because|responsible|stole|stolen|theft|blame|intentional)\b", re.I)
# Other content words usually denote unrecorded objects or attributes. Decline
# those questions instead of answering with an unrelated supported observation.
GENERIC_WORDS = set("""
    a about across after all an and any anything are as at be been before between both bounds by can capture captures
    change changed changes classification compare comparison confidence confident count describe detected detection did
    difference differences do does earlier environment evidence explain finding findings for from give happen happened has
    have here high how i identified identify image images importance important in inspection is it items its kind later
    list location locations low many match matches matching me most newly object objects observations observe observed
    occurred of on one only operational operationally or photo photos pictures please position previous priority region
    regions relevance relevant report results review scene score scores see show significance significant some summarize
    summary tell that the their there these they this two type types uncertainty us view views visible was we were what
    whats where which with would you your cosmetic
""".split())
VLM_PROMPT = (
    "Compose a grounded report by planning clauses. Use the two images and evidence as data. "
    "Return only a JSON object containing clauses, each with exactly id, kind, detail. "
    "Copy id and kind verbatim from the eligible evidence. Use each record exactly once. "
    "Choose a useful order and detail per record. Detail must be observation, region, confidence or relevance. "
    "Respect any required detail. No additional fields, commentary, causes or actors."
)


def _records(payload):
    return [row for row in payload.get("changes", []) if row.get("kind") in FORMS]


def _render(record, detail):
    subject = str(record["label"]).replace("_", " ")
    text = f"The {subject} {FORMS[record['kind']]}"
    if detail == "region":
        sides = []
        for key, side in (("before_box", "before"), ("after_box", "after")):
            if record.get(key) is not None:
                box = ", ".join(str(int(x)) for x in record[key])
                sides.append(f"{side} ({box})")
        if sides:
            text += ", with aligned pixel bounds " + " and ".join(sides)
    elif detail == "confidence":
        text += f", with a comparison confidence score of {record['confidence']:.0%}"
    elif detail == "relevance":
        text += f", rated {record['relevance']} by the active relevance rules"
    return f"{text} [{record['id']}]."


def _image_content(image):
    # Send an RGB preview with no original file metadata.
    thumb = image.convert("RGB")
    thumb.thumbnail((768, 768), Image.Resampling.LANCZOS)
    stream = BytesIO()
    thumb.save(stream, "JPEG", quality=80)
    data = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def _post_plan(endpoint, model, question, rows, before, after, detail):
    body_rows = [{k: r.get(k) for k in ("id", "label", "kind", "before_box", "after_box", "relevance", "confidence")}
                 for r in rows]
    spec = {"question": question, "evidence": body_rows, "required_detail": detail}
    content = [{"type": "text", "text": json.dumps(spec)}, {"type": "text", "text": "Earlier aligned view"},
               _image_content(before), {"type": "text", "text": "Later aligned view"}, _image_content(after)]
    body = {"model": model, "temperature": 0, "max_tokens": min(4096, 64 + 45 * len(rows)),
            "messages": [{"role": "system", "content": VLM_PROMPT}, {"role": "user", "content": content}],
            "response_format": {"type": "json_object"}}
    api_key = os.getenv("RD_VLM_API_KEY")
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    with httpx.Client(timeout=httpx.Timeout(20.0, connect=4), follow_redirects=False, trust_env=False) as client:
        with client.stream("POST", endpoint, json=body, headers=headers) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_bytes(8192):
                data.extend(chunk)
                if len(data) > 96 * 1024:
                    raise ValueError("Provider response exceeds the size limit.")
    return json.loads(json.loads(data)["choices"][0]["message"]["content"])


def _validate_plan(plan, rows, detail):
    expected = {r["id"]: r for r in rows}
    if not isinstance(plan, dict) or set(plan) != {"clauses"} or not isinstance(plan["clauses"], list):
        raise ValueError("Invalid plan structure.")
    output = []
    for clause in plan["clauses"]:
        if not isinstance(clause, dict) or set(clause) != {"id", "kind", "detail"}:
            raise ValueError("Invalid clause.")
        record = expected.pop(clause["id"], None)
        if record is None or record["kind"] != clause["kind"] or clause["detail"] not in DETAILS:
            raise ValueError("Clause is not supported by evidence.")
        if detail and clause["detail"] != detail:
            raise ValueError("Clause omits the requested detail.")
        output.append((record, clause["detail"]))
    if expected:
        raise ValueError("Plan omitted eligible evidence.")
    return output


def _compose(question, rows, before, after, detail=None):
    local = [(r, detail or "observation") for r in rows]
    mode = "template"
    if before is None or after is None or not rows:
        return " ".join(_render(r, d) for r, d in local), [r["id"] for r, _ in local], mode
    if os.getenv("RD_VLM_MODE") == "local":
        try:
            from .local_vlm import plan

            proposed = plan(question, rows, before, after, detail, _render)
            local = _validate_plan(proposed, rows, detail)
            mode = "local-vision-language-plan"
        except (KeyError, IndexError, TypeError, ValueError, ImportError, OSError, RuntimeError) as exc:
            LOG.warning("vlm_plan_fallback", extra={"error_type": type(exc).__name__})
            mode = "template-fallback"
    elif os.getenv("RD_VLM_MODE", "compatible") == "compatible" and os.getenv("RD_VLM_SEND_IMAGES") == "1":
        try:
            endpoint = os.environ["RD_VLM_BASE_URL"].rstrip("/") + "/chat/completions"
            address = urlparse(endpoint)
            if address.scheme not in {"http", "https"} or not address.hostname or address.username or address.password:
                raise ValueError("Invalid VLM endpoint.")
            model = os.environ["RD_VLM_MODEL"]
            plan = _post_plan(endpoint, model, question, rows, before, after, detail)
            local = _validate_plan(plan, rows, detail)
            mode = "vision-language-plan"
        except (KeyError, IndexError, TypeError, ValueError, httpx.HTTPError) as exc:
            # Avoid logging images, questions, endpoint URLs, credentials or response bodies.
            LOG.warning("vlm_plan_fallback", extra={"error_type": type(exc).__name__})
            mode = "template-fallback"
    return " ".join(_render(r, d) for r, d in local), [r["id"] for r, _ in local], mode


def summarize_with_provenance(payload, before=None, after=None):
    if payload.get("analysis_status") == "insufficient_quality":
        return NO_QUALITY, "quality-abstention"
    if not payload.get("alignment", {}).get("reliable", False):
        return NO_ALIGNMENT, "alignment-abstention"
    rows = _records(payload)
    if not rows:
        return NO_CHANGES, "template"
    text, _, mode = _compose("Summarize the recorded changes.", rows, before, after)
    return text, mode


def summarize(payload, before=None, after=None) -> str:
    return summarize_with_provenance(payload, before, after)[0]


def answer(payload, question, before=None, after=None, *, include_provenance=False) -> dict:
    def response(text, ids=(), mode="template"):
        result = {"answer": text, "evidence_ids": list(ids)}
        if include_provenance:
            result["explanation_mode"] = mode
        return result

    if payload.get("analysis_status") == "insufficient_quality":
        return response(NO_QUALITY)
    if not payload.get("alignment", {}).get("reliable", False):
        return response(NO_ALIGNMENT)
    if CAUSE_RE.search(question):
        return response(CAUSE)
    rows = _records(payload)
    if not rows:
        return response(NO_CHANGES)
    tokens = set(re.findall(r"[\w]+", question.casefold()))
    kinds = {kind for kind, words in KIND_WORDS.items() if tokens & words}
    ids = {s for s in tokens if re.fullmatch(r"c\d+", s)}
    known_labels = {str(r["label"]).lower().replace("_", " ") for r in rows}
    query = " ".join(re.findall(r"\w+", question.casefold()))
    labels = {label for label in known_labels if re.search(r"\b" + re.escape(label) + r"s?\b", query)}
    detail = None
    if tokens & {"where", "bounds", "position", "region", "location", "locations"}:
        detail = "region"
    elif tokens & {"confidence", "confident", "score", "scores"}:
        detail = "confidence"
    elif tokens & {"important", "importance", "relevance", "operational", "priority", "cosmetic", "review"}:
        detail = "relevance"
    vocab = GENERIC_WORDS | set.union(*KIND_WORDS.values()) | {"bounds", "importance"}
    label_tokens = {w for label in labels for w in label.split()}
    remaining = tokens - vocab - ids - label_tokens - {w + "s" for w in label_tokens}
    if remaining or not tokens:
        return response(NO_SUPPORT)
    eligible = [r for r in rows if
                (not kinds or r["kind"] in kinds) and
                (not ids or r["id"].lower() in ids) and
                (not labels or r["label"].lower().replace("_", " ") in labels)]
    if tokens & {"important", "operational", "cosmetic", "high", "low", "review"} and detail == "relevance":
        levels = tokens & {"operational", "cosmetic", "high", "low", "review"}
        if "important" in tokens:
            levels |= {"operational", "important", "high"}
        eligible = [r for r in eligible if r["relevance"].lower() in levels]
    if not eligible:
        return response("No recorded change matches those criteria in the aligned area.")
    text, refs, mode = _compose(question, eligible, before, after, detail)
    if {"how", "many"} <= tokens or "count" in tokens:
        count = len(refs)
        text = f"There {'is' if count == 1 else 'are'} {count} matching {'finding' if count == 1 else 'findings'}. " + text
    return response(text, refs, mode)
