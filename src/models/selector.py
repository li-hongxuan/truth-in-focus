"""Dual-differential causal attention for scene-graph grounding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from utils.embeddings import encode_texts
from utils.graph import WEIGHT_COUNTERFACTUAL_ONLY, WEIGHT_FACTUAL_ONLY, WEIGHT_NEITHER, WEIGHT_SHARED


def node_weights(n: int, factual: list[int], counterfactual: list[int]) -> torch.Tensor:
    factual_set, counter_set = set(factual), set(counterfactual)
    weights = torch.empty(n, dtype=torch.float32)
    for index in range(n):
        in_factual = index in factual_set
        in_counterfactual = index in counter_set
        if in_factual and not in_counterfactual:
            weights[index] = WEIGHT_FACTUAL_ONLY
        elif in_factual and in_counterfactual:
            weights[index] = WEIGHT_SHARED
        elif in_counterfactual:
            weights[index] = WEIGHT_COUNTERFACTUAL_ONLY
        else:
            weights[index] = WEIGHT_NEITHER
    return weights


def association_differential(edge_scores: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """c_ij = f(v_i, v_j, e_ij) - mean of f over edges into v_j.

    The reference set of v_j is every node v_k for which e_kj exists, including
    v_i. The mean runs over that full set. Pairs without an edge stay at 0.
    """
    scores = edge_scores.new_zeros((n, n))
    if src.numel() == 0:
        return scores
    total = edge_scores.new_zeros(n).index_add(0, dst, edge_scores)
    count = edge_scores.new_zeros(n).index_add(0, dst, torch.ones_like(edge_scores))
    present = count[dst] > 0
    baseline = total[dst] / count[dst].clamp_min(1.0)
    differential = torch.zeros_like(edge_scores)
    differential[present] = edge_scores[present] - baseline[present]
    return scores.index_put((src, dst), differential)


class SubgraphSelector(nn.Module):
    """Iterative scene-graph selector. It scores nodes from the question and the textual scene graph. The frozen VLM answers from the image together with the selected subgraph."""

    def __init__(self, dim: int, reference_samples: int = 4, delete_prob: float = 0.5) -> None:
        super().__init__()
        self.dim = dim
        self.reference_samples = reference_samples
        self.delete_prob = delete_prob
        self.psi = nn.Linear(dim * 2, dim * 2)
        self.f_theta = nn.Linear(dim * 3, 1)
        self.g_theta = nn.Linear(dim * 3, 1)
        self.lambda1 = nn.Parameter(torch.tensor(1.0))
        self.lambda2 = nn.Parameter(torch.tensor(1.0))

    def modulate(self, node_emb: torch.Tensor, question: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        if int(selected.sum().item()) == 0:
            history = node_emb.new_zeros(self.dim)
        else:
            history = node_emb[selected].mean(dim=0)
        gamma, beta = self.psi(torch.cat([question, history], dim=0)).chunk(2, dim=0)
        return node_emb * gamma.unsqueeze(0) + beta.unsqueeze(0)

    def _edge_scores(self, nodes: torch.Tensor, edge_emb: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        if src.numel() == 0:
            return nodes.new_zeros((0,))
        return self.f_theta(torch.cat([nodes[src], nodes[dst], edge_emb], dim=-1)).squeeze(-1)

    def _alignment(self, nodes: torch.Tensor, question: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        scene = nodes[keep].mean(dim=0)
        packed = torch.cat(
            [
                nodes,
                scene.unsqueeze(0).expand(nodes.shape[0], -1),
                question.unsqueeze(0).expand(nodes.shape[0], -1),
            ],
            dim=-1,
        )
        return self.g_theta(packed).squeeze(-1)

    def _reference_keep(self, n: int, target: int, generator: torch.Generator | None) -> torch.Tensor:
        """One draw from p_ref(· | Q, G, v_target): delete other nodes, always keep v_target."""
        keep = torch.ones(n, dtype=torch.bool)
        if n == 1:
            return keep
        keep = torch.rand(n, generator=generator) >= self.delete_prob
        keep[target] = True
        if int(keep.sum().item()) == n:
            others = [index for index in range(n) if index != target]
            drop = others[int(torch.randint(len(others), (1,), generator=generator).item())]
            keep[drop] = False
        return keep

    def query_differential(self, nodes: torch.Tensor, question: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """r_qi = g(Q, G, v_i) - mean_b g(Q, G̃_i^{(b)}, v_i).

        The reference distribution is conditioned on the target: each v_i keeps
        itself and has its own reference graphs.
        """
        n = nodes.shape[0]
        factual = self._alignment(nodes, question, torch.ones(n, dtype=torch.bool))
        if n == 1 or self.reference_samples < 1:
            return torch.zeros_like(factual)
        total = torch.zeros_like(factual)
        for _ in range(self.reference_samples):
            sample = torch.zeros_like(factual)
            for target in range(n):
                keep = self._reference_keep(n, target, generator)
                sample[target] = self._alignment(nodes, question, keep)[target]
            total = total + sample
        return factual - total / float(self.reference_samples)

    def selection_logits(
        self,
        node_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_index: torch.Tensor,
        question: torch.Tensor,
        selected: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n = node_emb.shape[0]
        nodes = self.modulate(node_emb, question, selected)
        src, dst = edge_index[0], edge_index[1]
        causal = association_differential(self._edge_scores(nodes, edge_emb, src, dst), src, dst, n)
        relevance = self.query_differential(nodes, question, generator)
        similarity = torch.nan_to_num(F.cosine_similarity(nodes.unsqueeze(1), nodes.unsqueeze(0), dim=-1), nan=0.0)
        # u_ij uses r_qj; the selection logit below uses r_qi.
        attention_scores = similarity + self.lambda1 * causal + self.lambda2 * relevance.unsqueeze(0)
        if n > 1:
            attention_scores = attention_scores.masked_fill(torch.eye(n, dtype=torch.bool, device=nodes.device), float("-inf"))
            attention = F.softmax(attention_scores, dim=1)
        else:
            attention = torch.zeros((n, n), device=nodes.device, dtype=nodes.dtype)
        mixed = self.lambda1 * causal + self.lambda2 * relevance.unsqueeze(1)
        logits = (attention * mixed).sum(dim=1)
        if selected.any():
            logits = logits.masked_fill(selected, float("-inf"))
        return logits, {"causal": causal, "relevance": relevance, "similarity": similarity, "attention": attention}


@dataclass
class SampleTensors:
    node_emb: torch.Tensor
    edge_emb: torch.Tensor
    edge_index: torch.Tensor
    question: torch.Tensor
    weights: torch.Tensor
    node_ids: list[str]


def prepare_sample(record: dict) -> SampleTensors:
    node_ids = [node["id"] for node in record["nodes"]]
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    node_emb = encode_texts([node["text"] for node in record["nodes"]])
    question = encode_texts([record["question"]])[0]
    src, dst, edge_rows = [], [], []
    for edge in record["edges"]:
        if edge["src"] not in index or edge["dst"] not in index:
            continue
        src.append(index[edge["src"]])
        dst.append(index[edge["dst"]])
        edge_rows.append(edge["text"])
    edge_emb = encode_texts(edge_rows)
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    factual_ids = record.get("factual_nodes", [])
    counter_ids = record.get("counterfactual_nodes", [])
    return SampleTensors(
        node_emb=node_emb,
        edge_emb=edge_emb,
        edge_index=edge_index,
        question=question,
        weights=node_weights(
            len(node_ids),
            [index[node_id] for node_id in factual_ids if node_id in index],
            [index[node_id] for node_id in counter_ids if node_id in index],
        ),
        node_ids=node_ids,
    )


def iterative_select(model: SubgraphSelector, sample: SampleTensors, steps: int, tau: float, train: bool, generator: torch.Generator | None = None) -> tuple[torch.Tensor, list[int]]:
    n = sample.node_emb.shape[0]
    selected = torch.zeros(n, dtype=torch.bool)
    aggregated = torch.zeros(n, dtype=torch.float32)
    chosen: list[int] = []
    for _ in range(min(steps, n)):
        logits, _ = model.selection_logits(sample.node_emb, sample.edge_emb, sample.edge_index, sample.question, selected, generator)
        probabilities = F.gumbel_softmax(logits, tau=tau, hard=False, dim=0) if train else F.softmax(logits, dim=0)
        probabilities = torch.nan_to_num(probabilities, nan=0.0)
        choice = int(torch.argmax(probabilities).item())
        aggregated = aggregated + probabilities * (1.0 - aggregated)
        selected = selected.clone()
        selected[choice] = True
        chosen.append(choice)
    return aggregated, chosen


def grounding_loss(aggregated: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return -(weights * aggregated).sum()


def learning_rate(step: int, total_steps: int, warmup_steps: int, base_lr: float = 1e-4, floor_lr: float = 1e-5) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        progress = float(step + 1) / float(warmup_steps)
        return floor_lr + (base_lr - floor_lr) * progress
    remain = max(1, total_steps - warmup_steps)
    return max(floor_lr, base_lr * float(total_steps - step) / float(remain))


def train_selector(records: list[dict], *, epochs: int = 10, batch_size: int = 200, steps: int = 3, tau: float = 1.0, base_lr: float = 1e-4, floor_lr: float = 1e-5, warmup_epochs: int = 1, reference_samples: int = 4, seed: int = 0) -> SubgraphSelector:
    samples = [prepare_sample(record) for record in records]
    model = SubgraphSelector(samples[0].node_emb.shape[-1], reference_samples=reference_samples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    steps_per_epoch = max(1, math.ceil(len(samples) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(warmup_epochs * steps_per_epoch, total_steps)
    generator = torch.Generator().manual_seed(seed)
    step_id = 0
    model.train()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(samples), generator=generator).tolist()
        epoch_loss, epoch_batches, lr = 0.0, 0, base_lr
        for start in range(0, len(samples), batch_size):
            batch = [samples[index] for index in order[start:start + batch_size]]
            lr = learning_rate(step_id, total_steps, warmup_steps, base_lr, floor_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad()
            losses = []
            for sample in batch:
                aggregated, _ = iterative_select(model, sample, steps, tau, True, generator)
                losses.append(grounding_loss(aggregated, sample.weights))
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            epoch_batches += 1
            step_id += 1
        print(f"epoch {epoch}/{epochs}  loss={epoch_loss / max(1, epoch_batches):.4f}  lr={lr:.6g}")
    return model


@torch.no_grad()
def select_nodes(model: SubgraphSelector, record: dict, steps: int = 3) -> list[str]:
    model.eval()
    sample = prepare_sample(record)
    _, chosen = iterative_select(model, sample, steps, 1.0, False)
    return [sample.node_ids[index] for index in chosen]


def _assert_close(name: str, left: torch.Tensor, right: torch.Tensor) -> None:
    if not torch.allclose(left, right, atol=1e-5):
        raise AssertionError(f"{name} does not match the paper formula")


def self_check() -> None:
    src = torch.tensor([0, 1])
    dst = torch.tensor([2, 2])
    causal = association_differential(torch.tensor([2.0, 4.0]), src, dst, 3)
    expected = torch.zeros(3, 3)
    expected[0, 2] = -1.0
    expected[1, 2] = 1.0
    _assert_close("node-node differential", causal, expected)
    weights = node_weights(4, [0, 1], [1, 2])
    _assert_close("node weights", weights, torch.tensor([2.0, 1.0, -2.0, -1.0]))

    torch.manual_seed(0)
    model = SubgraphSelector(8, reference_samples=2)
    node_emb = F.normalize(torch.randn(4, 8), dim=-1)
    question = F.normalize(torch.randn(8), dim=0)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edge_emb = F.normalize(torch.randn(3, 8), dim=-1)
    logits, aux = model.selection_logits(node_emb, edge_emb, edge_index, question, torch.zeros(4, dtype=torch.bool), torch.Generator().manual_seed(1))
    mixed = model.lambda1 * aux["causal"] + model.lambda2 * aux["relevance"].unsqueeze(1)
    _assert_close("selection logit", logits, (aux["attention"] * mixed).sum(dim=1))
    if float(aux["causal"][0, 3].detach()) != 0.0:
        raise AssertionError("c_ij must be 0 when the edge is absent")
    loss = grounding_loss(torch.tensor([0.4, 0.1, 0.0, 0.2]), weights)
    _assert_close("loss", loss, -(weights * torch.tensor([0.4, 0.1, 0.0, 0.2])).sum())
    if not math.isclose(learning_rate(0, 100, 10), 1e-5 + (1e-4 - 1e-5) / 10, rel_tol=1e-6):
        raise AssertionError("warmup learning rate does not match the stated schedule")
