"""Dual-differential causal attention for scene-graph grounding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from utils.embeddings import encode_texts
from utils.graph import WEIGHT_COUNTERFACTUAL_ONLY, WEIGHT_FACTUAL_ONLY, WEIGHT_NEITHER, WEIGHT_SHARED


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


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


class RelAttnGNN(nn.Module):
    """Relational Graph Attention Network (GAT) backbone for updating node representations."""

    def __init__(self, dim: int, num_layers: int = 3) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.lin_node = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.lin_edge = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.att_vec = nn.ModuleList([nn.Linear(dim * 3, 1) for _ in range(num_layers)])
        self.lin_msg_src = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.lin_msg_e = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.lin_upd = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

    def forward(self, node_feats: torch.Tensor, edge_index: torch.Tensor, edge_feats: torch.Tensor) -> torch.Tensor:
        n = node_feats.shape[0]
        if n == 0 or edge_index.numel() == 0 or edge_feats.shape[0] != edge_index.shape[1]:
            return node_feats
        src, dst = edge_index[0], edge_index[1]

        x = node_feats
        for layer in range(self.num_layers):
            h = self.lin_node[layer](x)
            e = self.lin_edge[layer](edge_feats)
            h_src = h[src]
            h_dst = h[dst]
            att_in = torch.cat([h_src, e, h_dst], dim=-1)
            att_logits = F.leaky_relu(self.att_vec[layer](att_in).squeeze(-1), negative_slope=0.2)

            max_per_dst = torch.full((n,), float("-inf"), device=x.device, dtype=att_logits.dtype)
            max_per_dst = max_per_dst.scatter_reduce(0, dst, att_logits, reduce="amax", include_self=True)
            exp_att = torch.exp(att_logits - max_per_dst[dst])
            sum_per_dst = torch.zeros((n,), device=x.device, dtype=exp_att.dtype)
            sum_per_dst = sum_per_dst.scatter_add(0, dst, exp_att)
            att = exp_att / (sum_per_dst[dst] + 1e-9)

            msg = (self.lin_msg_src[layer](h_src) + self.lin_msg_e[layer](e)) * att.unsqueeze(-1)
            agg = torch.zeros_like(x).index_add(0, dst, msg)
            upd = F.relu(self.lin_upd[layer](agg))
            x = self.ln[layer](x + upd)
        return x


class SubgraphSelector(nn.Module):
    """Iterative scene-graph selector with GAT backbone and Dual-Differential Causal Attention (DDCA).

    It scores nodes from the question and the textual scene graph. The frozen
    VLM answers from the image together with the selected subgraph.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 512,
        gnn_layers: int = 3,
        reference_samples: int = 4,
        delete_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.gnn_layers = gnn_layers
        self.reference_samples = reference_samples
        self.delete_prob = delete_prob

        self.gnn = RelAttnGNN(dim, num_layers=gnn_layers)
        self.psi = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim * 2),
        )
        self.f_theta = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.g_theta = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.lambda1 = nn.Parameter(torch.tensor(1.0))
        self.lambda2 = nn.Parameter(torch.tensor(1.0))

    def modulate(self, node_emb: torch.Tensor, question: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        if int(selected.sum().item()) == 0:
            history = node_emb.new_zeros(self.dim)
        else:
            history = node_emb[selected].mean(dim=0)
        gamma, beta = self.psi(torch.cat([question, history], dim=0)).chunk(2, dim=0)
        return node_emb * gamma.unsqueeze(0) + beta.unsqueeze(0)

    def encode_graph(self, nodes: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0 or edge_emb.shape[0] != edge_index.shape[1]:
            return nodes
        return self.gnn(nodes, edge_index, edge_emb)

    def _edge_scores(self, h: torch.Tensor, edge_emb: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        if src.numel() == 0:
            return h.new_zeros((0,))
        return self.f_theta(torch.cat([h[src], h[dst], edge_emb], dim=-1)).squeeze(-1)

    def _alignment(self, h: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        scene = h.mean(dim=0)
        packed = torch.cat(
            [
                h,
                scene.unsqueeze(0).expand(h.shape[0], -1),
                question.unsqueeze(0).expand(h.shape[0], -1),
            ],
            dim=-1,
        )
        return self.g_theta(packed).squeeze(-1)

    def _reference_keep(
        self,
        n: int,
        target: int,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """One draw from p_ref(· | Q, G, v_target): delete other nodes, always keep v_target."""
        if n == 1:
            return torch.ones(n, dtype=torch.bool, device=device)
        keep_cpu = torch.rand(n, generator=generator) >= self.delete_prob
        keep_cpu[target] = True
        if int(keep_cpu.sum().item()) == n:
            others = [index for index in range(n) if index != target]
            drop = others[int(torch.randint(len(others), (1,), generator=generator).item())]
            keep_cpu[drop] = False
        return keep_cpu.to(device)

    def _encode_subgraph(
        self,
        modulated_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
        keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = modulated_nodes.shape[0]
        kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
        sub_nodes = modulated_nodes[kept_idx]
        if edge_index.numel() == 0 or edge_emb.shape[0] != edge_index.shape[1]:
            return sub_nodes, kept_idx

        src, dst = edge_index[0], edge_index[1]
        edge_mask = keep[src] & keep[dst]
        if not bool(edge_mask.any().item()):
            return sub_nodes, kept_idx

        remap = torch.full((n,), -1, dtype=torch.long, device=modulated_nodes.device)
        remap[kept_idx] = torch.arange(kept_idx.numel(), dtype=torch.long, device=modulated_nodes.device)
        sub_edge_index = torch.stack([remap[src[edge_mask]], remap[dst[edge_mask]]], dim=0)
        sub_edge_emb = edge_emb[edge_mask]
        return self.encode_graph(sub_nodes, sub_edge_index, sub_edge_emb), kept_idx

    def query_differential(
        self,
        modulated_nodes: torch.Tensor,
        h_full: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
        question: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """r_qi = g(Q, G, v_i) - mean_b g(Q, G̃_i^{(b)}, v_i).

        Each reference graph deletes a random subset of nodes other than v_i
        and recomputes graph-conditioned representations via the shared GAT.
        """
        n = modulated_nodes.shape[0]
        factual = self._alignment(h_full, question)
        if n == 1 or self.reference_samples < 1:
            return torch.zeros_like(factual)
        total = torch.zeros_like(factual)
        for _ in range(self.reference_samples):
            sample = torch.zeros_like(factual)
            for target in range(n):
                keep = self._reference_keep(n, target, modulated_nodes.device, generator)
                sub_h, kept_idx = self._encode_subgraph(modulated_nodes, edge_index, edge_emb, keep)
                local_target = int(torch.nonzero(kept_idx == target, as_tuple=False).item())
                sample[target] = self._alignment(sub_h, question)[local_target]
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
        modulated = self.modulate(node_emb, question, selected)
        h = self.encode_graph(modulated, edge_index, edge_emb)
        src, dst = edge_index[0], edge_index[1]
        causal = association_differential(self._edge_scores(h, edge_emb, src, dst), src, dst, n)
        relevance = self.query_differential(modulated, h, edge_index, edge_emb, question, generator)
        similarity = torch.nan_to_num(F.cosine_similarity(h.unsqueeze(1), h.unsqueeze(0), dim=-1), nan=0.0)
        # u_ij uses r_qj; the selection logit below uses r_qi.
        attention_scores = similarity + self.lambda1 * causal + self.lambda2 * relevance.unsqueeze(0)
        if n > 1:
            attention_scores = attention_scores.masked_fill(
                torch.eye(n, dtype=torch.bool, device=h.device), float("-inf")
            )
            attention = F.softmax(attention_scores, dim=1)
        else:
            attention = torch.zeros((n, n), device=h.device, dtype=h.dtype)
        mixed = self.lambda1 * causal + self.lambda2 * relevance.unsqueeze(1)
        logits = (attention * mixed).sum(dim=1)
        if selected.any():
            logits = logits.masked_fill(selected, float("-inf"))
        return logits, {
            "h": h,
            "causal": causal,
            "relevance": relevance,
            "similarity": similarity,
            "attention": attention,
        }


@dataclass
class SampleTensors:
    node_emb: torch.Tensor
    edge_emb: torch.Tensor
    edge_index: torch.Tensor
    question: torch.Tensor
    weights: torch.Tensor
    node_ids: list[str]

    def to(self, device: torch.device) -> SampleTensors:
        return SampleTensors(
            node_emb=self.node_emb.to(device),
            edge_emb=self.edge_emb.to(device),
            edge_index=self.edge_index.to(device),
            question=self.question.to(device),
            weights=self.weights.to(device),
            node_ids=self.node_ids,
        )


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


def iterative_select(
    model: SubgraphSelector,
    sample: SampleTensors,
    steps: int,
    tau: float,
    train: bool,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[int]]:
    n = sample.node_emb.shape[0]
    device = sample.node_emb.device
    selected = torch.zeros(n, dtype=torch.bool, device=device)
    aggregated = torch.zeros(n, dtype=sample.node_emb.dtype, device=device)
    chosen: list[int] = []
    for _ in range(min(steps, n)):
        logits, _ = model.selection_logits(
            sample.node_emb, sample.edge_emb, sample.edge_index, sample.question, selected, generator
        )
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


def train_selector(
    records: list[dict],
    *,
    epochs: int = 10,
    batch_size: int = 200,
    steps: int = 3,
    tau: float = 1.0,
    base_lr: float = 1e-4,
    floor_lr: float = 1e-5,
    warmup_epochs: int = 1,
    hidden_dim: int = 512,
    gnn_layers: int = 3,
    reference_samples: int = 4,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> SubgraphSelector:
    target_device = resolve_device(device)
    torch.manual_seed(seed)
    samples = [prepare_sample(record).to(target_device) for record in records]
    model = SubgraphSelector(
        dim=samples[0].node_emb.shape[-1],
        hidden_dim=hidden_dim,
        gnn_layers=gnn_layers,
        reference_samples=reference_samples,
    ).to(target_device)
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
            batch = [samples[index] for index in order[start : start + batch_size]]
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
def select_nodes(
    model: SubgraphSelector,
    record: dict,
    steps: int = 3,
    device: str | torch.device | None = None,
) -> list[str]:
    model.eval()
    target_device = resolve_device(device) if device is not None else next(model.parameters()).device
    sample = prepare_sample(record).to(target_device)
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
    model = SubgraphSelector(8, hidden_dim=16, gnn_layers=3, reference_samples=2)
    node_emb = F.normalize(torch.randn(4, 8), dim=-1)
    question = F.normalize(torch.randn(8), dim=0)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edge_emb = F.normalize(torch.randn(3, 8), dim=-1)
    logits, aux = model.selection_logits(
        node_emb,
        edge_emb,
        edge_index,
        question,
        torch.zeros(4, dtype=torch.bool),
        torch.Generator().manual_seed(1),
    )
    mixed = model.lambda1 * aux["causal"] + model.lambda2 * aux["relevance"].unsqueeze(1)
    _assert_close("selection logit", logits, (aux["attention"] * mixed).sum(dim=1))
    if float(aux["causal"][0, 3].detach()) != 0.0:
        raise AssertionError("c_ij must be 0 when the edge is absent")
    loss = grounding_loss(torch.tensor([0.4, 0.1, 0.0, 0.2]), weights)
    _assert_close("loss", loss, -(weights * torch.tensor([0.4, 0.1, 0.0, 0.2])).sum())
    if not math.isclose(learning_rate(0, 100, 10), 1e-5 + (1e-4 - 1e-5) / 10, rel_tol=1e-6):
        raise AssertionError("warmup learning rate does not match the stated schedule")
