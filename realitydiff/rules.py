"""Ordered, declarative relevance policies selected by the operator."""
import json
from pathlib import Path

KINDS = {"added", "removed", "relocated", "modified"}
LEVELS = {"operational", "cosmetic", "review"}


def load_policies(path=None):
    with Path(path or Path(__file__).parent / "config" / "rules.json").open() as source:
        policies = json.load(source)
    if not isinstance(policies, dict) or not policies:
        raise ValueError("A relevance policy file must contain named domains.")
    for name, policy in policies.items():
        if (not isinstance(policy, dict) or policy.get("default") not in LEVELS
                or not isinstance(policy.get("rules"), list)
                or not 0 <= policy.get("minimum_confidence", -1) <= 1):
            raise ValueError(f"Invalid relevance policy for {name}.")
        for rule in policy["rules"]:
            if (not isinstance(rule, dict) or rule.get("relevance") not in LEVELS
                    or not isinstance(rule.get("kinds"), list) or not rule["kinds"]
                    or not set(rule["kinds"]) <= KINDS
                    or not isinstance(rule.get("labels"), list) or not rule["labels"]
                    or not all(isinstance(label, str) for label in rule["labels"])
                    or not isinstance(rule.get("description"), str)):
                raise ValueError(f"Invalid rule in {name}.")
    return policies


def classify(policy, kind, label, confidence):
    if kind == "ambiguous":
        return "review", "Identity or segmentation evidence is ambiguous."
    if confidence < policy["minimum_confidence"]:
        return "review", "Evidence score falls below the domain threshold."
    for rule in policy["rules"]:
        if kind in rule["kinds"] and ("*" in rule["labels"] or label in rule["labels"]):
            return rule["relevance"], rule["description"]
    return policy["default"], "Domain default for this object and change type."
