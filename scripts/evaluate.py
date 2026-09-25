"""Select subgraphs on the test split and score evidence coverage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataio import read_jsonl, write_jsonl  # noqa: E402
from models.selector import SubgraphSelector, select_nodes  # noqa: E402


def load_model(path: Path) -> tuple[SubgraphSelector, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SubgraphSelector(int(checkpoint["dim"]), int(checkpoint["reference_samples"]), float(checkpoint["delete_prob"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, int(checkpoint.get("steps", 3))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the scene-graph selector.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "selector.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "predictions.jsonl")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()

    records = [record for record in read_jsonl(args.data) if record["split"] == "test"]
    if not records:
        raise SystemExit(f"no test split in {args.data}")
    model, trained_steps = load_model(args.checkpoint)
    steps = args.steps if args.steps is not None else trained_steps
    predictions = []
    recall_sum = precision_sum = 0.0
    for record in records:
        selected = select_nodes(model, record, steps)
        chosen, evidence = set(selected), set(record["factual_nodes"])
        hit = len(chosen & evidence)
        recall = hit / len(evidence) if evidence else 0.0
        precision = hit / len(chosen) if chosen else 0.0
        recall_sum += recall
        precision_sum += precision
        predictions.append({
            "id": record["id"],
            "question": record["question"],
            "selected_nodes": selected,
            "factual_nodes": record["factual_nodes"],
            "recall": round(recall, 4),
            "precision": round(precision, 4),
        })
    write_jsonl(args.output, predictions)
    count = len(predictions)
    print(f"evaluated {count} samples  K={steps}")
    print(f"evidence recall={recall_sum / count:.4f}  evidence precision={precision_sum / count:.4f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
