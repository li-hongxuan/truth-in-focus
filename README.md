# Truth in Focus: Scene Graph Grounding for Faithful Visual Question Answering

Official implementation of **Truth in Focus: Scene Graph Grounding for Faithful Visual Question Answering** (*ICLR 2027*).

**Authors:** Hongxuan Li, Wencheng Zhu*, Liping Yi, Ruigang Fu, Qinghua Hu, Pengfei Zhu  
(*Corresponding author)

## Overview

Large vision-language models (VLMs) can produce plausible answers that are insufficiently grounded in visual content. While scene graphs organize objects and their relations explicitly, a full scene graph often contains extraneous context that distracts the answering model. This framework shifts from global scene modeling to question-conditioned local grounding:

- **Iterative FiLM Modulation**: conditions node representations on the question and previously selected evidence subgraph via a two-layer MLP (hidden dimension 512).
- **Relational GAT Backbone**: updates modulated node representations with a 3-layer relational Graph Attention Network (`RelAttnGNN`).
- **Dual-Differential Causal Attention (DDCA)**: scores node-node dependencies ($f_\theta$) and query-node associations ($g_\theta$) with two-layer 512-dim MLPs, subtracting randomized reference baselines to mitigate structural and linguistic biases.
- **Counterfactual Contrastive Supervision**: assigns tiered node weights ($+2, +1, -2, -1$) from paired factual ($\mathcal{S}^+$) and counterfactual ($\mathcal{S}^-$) evidence subgraphs.

## Repository Layout

- `src/models/selector.py`: `RelAttnGNN`, `SubgraphSelector` (FiLM + GAT + DDCA), iterative Gumbel-Softmax selection, and training loss.
- `src/utils/embeddings.py`: frozen Sentence-BERT text encoder (`sentence-transformers/all-mpnet-base-v2`).
- `src/utils/graph.py`: node/edge text serialization and counterfactual supervision weights.
- `src/dataio.py`: JSONL data loading, validation, and sample extraction.
- `scripts/extract_samples.py`: build selector-ready samples from raw JSONL.
- `scripts/train.py`: train the selector and save a checkpoint.
- `scripts/evaluate.py`: select subgraphs on the test split and report Complete, Precision, Recall, and F1.
- `scripts/run_pipeline.py`: run formula self-checks, extraction, training, and evaluation end-to-end.

## Data Format

Input is JSONL. Each line contains one question, its scene graph, and the factual/counterfactual evidence node sets:

```json
{"id": "example-000", "split": "train", "question": "what animal is to the right of the dog?", "answer": "cat", "nodes": [{"id": "n0", "name": "dog", "attributes": ["brown", "on the left"]}], "edges": [{"src": "n0", "dst": "n1", "relation": "left of"}], "factual_nodes": ["n1", "n0"], "counterfactual_nodes": ["n2", "n0"]}
```

- `split` must be `"train"` or `"test"`.
- A node may provide `text` directly instead of `name` and `attributes`.
- An edge may provide `text` directly instead of `relation`.
- `data/example.jsonl` includes sample `train` and `test` records for quick verification.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/extract_samples.py --input data/example.jsonl --output data/samples.jsonl
python scripts/train.py --data data/samples.jsonl --save runs/selector.pt --device auto
python scripts/evaluate.py --data data/samples.jsonl --checkpoint runs/selector.pt --output runs/predictions.jsonl --device auto
```

Or run the full pipeline (including formula self-checks) with a single command:

```bash
python scripts/run_pipeline.py --device auto
```

Common options for `train.py` and `run_pipeline.py`:
- `--epochs` (default `10`), `--batch-size` (default `200`), `--steps` (node budget $K$, default `3`)
- `--hidden-dim` (MLP hidden size, default `512`), `--gnn-layers` (GAT layers, default `3`)
- `--device` (`auto`, `cpu`, `cuda`, default `auto`)

Set `SG_EMB_LOCAL_ONLY=1` if `sentence-transformers/all-mpnet-base-v2` is already cached locally and you want to run offline.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2027truth,
  title     = {Truth in Focus: Scene Graph Grounding for Faithful Visual Question Answering},
  author    = {Li, Hongxuan and Zhu, Wencheng and Yi, Liping and Fu, Ruigang and Hu, Qinghua and Zhu, Pengfei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

This code is released under the MIT License. See [LICENSE](LICENSE).
