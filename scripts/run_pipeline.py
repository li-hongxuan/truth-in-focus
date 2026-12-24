"""Extract samples, train, and evaluate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from models.selector import self_check  # noqa: E402
from extract_samples import extract  # noqa: E402
from train import main as train_main  # noqa: E402
from evaluate import main as evaluate_main  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extraction, training, and evaluation.")
    parser.add_argument("--example", type=Path, default=ROOT / "data" / "example.jsonl")
    parser.add_argument("--samples", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "selector.pt")
    parser.add_argument("--predictions", type=Path, default=ROOT / "runs" / "predictions.jsonl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    self_check()
    print("formula checks passed")
    extract(args.example, args.samples)
    sys.argv = [
        "train.py",
        "--data", str(args.samples),
        "--save", str(args.checkpoint),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--steps", str(args.steps),
        "--hidden-dim", str(args.hidden_dim),
        "--gnn-layers", str(args.gnn_layers),
        "--device", str(args.device),
    ]
    train_main()
    sys.argv = [
        "evaluate.py",
        "--data", str(args.samples),
        "--checkpoint", str(args.checkpoint),
        "--output", str(args.predictions),
        "--steps", str(args.steps),
        "--device", str(args.device),
    ]
    evaluate_main()


if __name__ == "__main__":
    main()
