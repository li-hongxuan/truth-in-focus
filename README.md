# Truth in Focus: Scene Graph Grounding for Faithful Visual Question Answering

Large vision-language models can produce plausible answers that are insufficiently grounded in the image. A scene graph records objects and their relations, but a complete graph usually contains more than a question needs and can draw the model away from the relevant evidence. This work extracts a compact, question-conditioned subgraph. A dual-differential causal attention module scores node-node dependencies together with node-query associations, and the selector is trained on a factual-counterfactual dataset.

## Layout

- `src/models/selector.py`: selector, iterative selection, and training loss.
- `src/utils/embeddings.py`: text encoder.
- `src/utils/graph.py`: node text and node weights.
- `scripts/extract_samples.py`: build the sample file.
- `scripts/train.py`: train and save a checkpoint.
- `scripts/evaluate.py`: select nodes on the test split.

## Data

Input is JSONL. Each line is one question, its scene graph, and the evidence node sets.

```json
{"id": "example-000", "split": "train", "question": "what animal is to the right of the dog?", "answer": "cat", "nodes": [{"id": "n0", "name": "dog", "attributes": ["brown", "on the left"]}], "edges": [{"src": "n0", "dst": "n1", "relation": "left of"}], "factual_nodes": ["n1", "n0"], "counterfactual_nodes": ["n2"]}
```

`split` is `train` or `test`. A node may give `text` instead of `name` and `attributes`. An edge may give `text` instead of `relation`. `data/example.jsonl` is one record in this format.

## Run

```bash
pip install -r requirements.txt
python scripts/extract_samples.py --input data/example.jsonl --output data/samples.jsonl
python scripts/train.py --data data/samples.jsonl --save runs/selector.pt
python scripts/evaluate.py --data data/samples.jsonl --checkpoint runs/selector.pt --output runs/predictions.jsonl
```

`python scripts/run_pipeline.py` runs the same three stages.

## License

This code is released under the MIT License. See `LICENSE`.
