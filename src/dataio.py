"""JSONL records used by extraction, training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from utils.graph import edge_text, node_text, supervision_weight


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
    if not records:
        raise ValueError(f"{path} has no records")
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_record(raw: dict) -> dict:
    required = ("id", "split", "question", "nodes", "edges", "factual_nodes", "counterfactual_nodes")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"record {raw.get('id', '?')} is missing {', '.join(missing)}")
    if raw["split"] not in ("train", "test"):
        raise ValueError(f"record {raw['id']} has split {raw['split']!r}; expected train or test")

    nodes = []
    seen = []
    for node in raw["nodes"]:
        node_id = str(node["id"])
        if node_id in seen:
            raise ValueError(f"record {raw['id']} repeats node {node_id}")
        seen.append(node_id)
        nodes.append({"id": node_id, "text": node_text(node)})
    known = set(seen)

    edges = []
    for edge in raw["edges"]:
        src, dst = str(edge["src"]), str(edge["dst"])
        if src not in known or dst not in known:
            raise ValueError(f"record {raw['id']} has an edge endpoint outside the node list")
        edges.append({"src": src, "dst": dst, "text": edge_text(edge)})

    factual = [str(node_id) for node_id in raw["factual_nodes"]]
    counterfactual = [str(node_id) for node_id in raw["counterfactual_nodes"]]
    unknown = [node_id for node_id in factual + counterfactual if node_id not in known]
    if unknown:
        raise ValueError(f"record {raw['id']} refers to unknown nodes {unknown}")
    if not factual:
        raise ValueError(f"record {raw['id']} has an empty factual node set")

    factual_set, counter_set = set(factual), set(counterfactual)
    sample = {
        "id": str(raw["id"]),
        "split": raw["split"],
        "question": str(raw["question"]),
        "nodes": nodes,
        "edges": edges,
        "factual_nodes": factual,
        "counterfactual_nodes": counterfactual,
        "weights": {node_id: supervision_weight(node_id, factual_set, counter_set) for node_id in seen},
    }
    if "answer" in raw:
        sample["answer"] = raw["answer"]
    return sample
