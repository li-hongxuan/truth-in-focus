"""Node descriptions and the four supervision weights."""

from __future__ import annotations

WEIGHT_FACTUAL_ONLY = 2.0
WEIGHT_SHARED = 1.0
WEIGHT_COUNTERFACTUAL_ONLY = -2.0
WEIGHT_NEITHER = -1.0


def node_text(node: dict) -> str:
    if node.get("text"):
        return str(node["text"])
    name = str(node.get("name", node["id"]))
    attributes = [str(value) for value in node.get("attributes", []) if str(value).strip()]
    if not attributes:
        return name
    if len(attributes) == 1:
        return f"{name} that is {attributes[0]}"
    if len(attributes) == 2:
        return f"{name} that is {attributes[0]} and {attributes[1]}"
    return f"{name} that is {', '.join(attributes[:-1])} and {attributes[-1]}"


def edge_text(edge: dict) -> str:
    if edge.get("text"):
        return str(edge["text"])
    return str(edge.get("relation", edge.get("predicate", "")))


def supervision_weight(node_id: str, factual: set[str], counterfactual: set[str]) -> float:
    in_factual = node_id in factual
    in_counterfactual = node_id in counterfactual
    if in_factual and not in_counterfactual:
        return WEIGHT_FACTUAL_ONLY
    if in_factual and in_counterfactual:
        return WEIGHT_SHARED
    if in_counterfactual:
        return WEIGHT_COUNTERFACTUAL_ONLY
    return WEIGHT_NEITHER
