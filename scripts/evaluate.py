"""Select subgraphs on the test split and score evidence coverage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataio import read_jsonl, write_jsonl  # noqa: E402
from models.selector import SubgraphSelector, resolve_device, select_nodes  # noqa: E402


def load_model(path: Path, device: torch.device) -> tuple[SubgraphSelector, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SubgraphSelector(
        dim=int(checkpoint["dim"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 512)),
        gnn_layers=int(checkpoint.get("gnn_layers", 3)),
        reference_samples=int(checkpoint["reference_samples"]),
        delete_prob=float(checkpoint["delete_prob"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, int(checkpoint.get("steps", 3))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the scene-graph selector.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "selector.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "predictions.jsonl")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    records = [record for record in read_jsonl(args.data) if record["split"] == "test"]
    if not records:
        raise SystemExit(f"no test split in {args.data}")
    device = resolve_device(args.device)
    model, trained_steps = load_model(args.checkpoint, device)
    steps = args.steps if args.steps is not None else trained_steps
    predictions = []
    complete_sum = precision_sum = recall_sum = f1_sum = 0.0
    for record in records:
        selected = select_nodes(model, record, steps, device=device)
        chosen, evidence = set(selected), set(record["factual_nodes"])
        hit = len(chosen & evidence)
        complete = 1.0 if evidence and evidence.issubset(chosen) else 0.0
        precision = hit / len(chosen) if chosen else 0.0
        recall = hit / len(evidence) if evidence else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        complete_sum += complete
        precision_sum += precision
        recall_sum += recall
        f1_sum += f1
        predictions.append({
            "id": record["id"],
            "question": record["question"],
            "selected_nodes": selected,
            "factual_nodes": record["factual_nodes"],
            "complete": complete,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    write_jsonl(args.output, predictions)
    count = len(predictions)
    print(f"evaluated {count} samples  K={steps}  device={device}")
    print(
        f"complete={complete_sum / count:.4f}  precision={precision_sum / count:.4f}  "
        f"recall={recall_sum / count:.4f}  f1={f1_sum / count:.4f}"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
