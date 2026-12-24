"""Train the selector and save a checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataio import read_jsonl  # noqa: E402
from models.selector import resolve_device, train_selector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the scene-graph selector.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--save", type=Path, default=ROOT / "runs" / "selector.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    records = [record for record in read_jsonl(args.data) if record["split"] == "train"]
    if not records:
        raise SystemExit(f"no train split in {args.data}")
    device = resolve_device(args.device)
    print(
        f"training on {len(records)} samples  K={args.steps}  epochs={args.epochs}  "
        f"batch={args.batch_size}  device={device}"
    )
    model = train_selector(
        records,
        epochs=args.epochs,
        batch_size=args.batch_size,
        steps=args.steps,
        tau=args.tau,
        hidden_dim=args.hidden_dim,
        gnn_layers=args.gnn_layers,
        seed=args.seed,
        device=device,
    )
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "dim": model.dim,
            "hidden_dim": model.hidden_dim,
            "gnn_layers": model.gnn_layers,
            "reference_samples": model.reference_samples,
            "delete_prob": model.delete_prob,
            "steps": args.steps,
        },
        args.save,
    )
    print(f"saved {args.save}")


if __name__ == "__main__":
    main()
