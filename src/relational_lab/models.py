"""Typed message passing implemented in PyTorch, without compiled graph extensions."""
from dataclasses import dataclass
import torch
from torch import nn
from .temporal import TYPES, RELATIONS, Snapshot


def relation_key(r):
    return f"{r[0]}__{r[1]}"


@dataclass(frozen=True)
class GraphBatch:
    x: dict
    edges: dict
    roots: torch.Tensor
    y: torch.Tensor

    @classmethod
    def from_snapshot(cls, s: Snapshot, device="cpu"):
        return cls({k: torch.as_tensor(v, device=device) for k, v in s.x.items()},
                   {k: torch.as_tensor(v, device=device) for k, v in s.edges.items()},
                   torch.as_tensor(s.query_index, device=device), torch.as_tensor(s.labels, device=device))


def segment_mean(messages: torch.Tensor, dst: torch.Tensor, n: int):
    out = messages.new_zeros((n, messages.shape[1]))
    out.index_add_(0, dst, messages)
    count = messages.new_zeros(n).index_add_(0, dst, messages.new_ones(len(dst)))
    return out / count.clamp_min(1).unsqueeze(-1)


def segment_softmax(scores: torch.Tensor, dst: torch.Tensor, n: int):
    """Stable destination-wise softmax, including empty destination segments."""
    mx = scores.new_full((n,), -torch.inf)
    mx.scatter_reduce_(0, dst, scores.detach(), reduce="amax", include_self=True)
    exp = (scores - mx[dst]).exp()
    den = scores.new_zeros(n).index_add_(0, dst, exp)
    return exp / den[dst].clamp_min(1e-12)


class RelationLayer(nn.Module):
    def __init__(self, hidden: int, relations: tuple, attention: bool = False):
        super().__init__()
        self.relations = relations
        self.attention = attention
        self.self_proj = nn.ModuleDict({k: nn.Linear(hidden, hidden) for k in TYPES})
        self.rel_proj = nn.ModuleDict({relation_key(r): nn.Linear(hidden, hidden, bias=False) for r in relations})
        self.norm = nn.ModuleDict({k: nn.LayerNorm(hidden) for k in TYPES})
        if attention:
            self.query = nn.ModuleDict({relation_key(r): nn.Linear(hidden, hidden, bias=False) for r in relations})

    def forward(self, h, edges):
        out = {k: self.self_proj[k](v) for k, v in h.items()}
        for r in self.relations:
            src_type, dst_type = r
            src, dst = edges[r]
            if src.numel() == 0:
                continue
            key = relation_key(r)
            m = self.rel_proj[key](h[src_type][src])
            n = h[dst_type].shape[0]
            if self.attention:
                q = self.query[key](h[dst_type][dst])
                score = (q*m).sum(-1) / m.shape[-1]**.5
                weight = segment_softmax(score, dst, n)
                aggregate = m.new_zeros((n, m.shape[1])).index_add_(0, dst, weight[:, None]*m)
            else:
                aggregate = segment_mean(m, dst, n)
            out[dst_type] = out[dst_type] + aggregate
        return {k: self.norm[k](out[k]).relu() for k in TYPES}


class RelationalNet(nn.Module):
    """GraphSAGE-style means or learned destination attention per edge type.

    These are small full-snapshot networks, not exact PyG reference models.
    No identifier embeddings: IDs only index graph nodes.
    """
    def __init__(self, hidden=32, layers=2, attention=False, exclude: str | None = None):
        super().__init__()
        if exclude not in (None, "item", "context"):
            raise ValueError("Only item or context relations may be excluded")
        relations = tuple(r for r in RELATIONS if exclude not in r)
        self.embed = nn.ModuleDict({k: nn.Linear(4 if k == "event" else 5, hidden) for k in TYPES})
        self.layers = nn.ModuleList([RelationLayer(hidden, relations, attention) for _ in range(layers)])
        self.classifier = nn.Linear(hidden, 1)
        self.reconstruct = nn.Linear(hidden, 1)

    def encode(self, x, edges):
        h = {k: self.embed[k](x[k]).relu() for k in TYPES}
        for layer in self.layers:
            h = layer(h, edges)
        return h

    def forward(self, batch: GraphBatch):
        h = self.encode(batch.x, batch.edges)
        return self.classifier(h["actor"][batch.roots]).squeeze(-1)

    def masked_signal_loss(self, batch: GraphBatch, mask: torch.Tensor):
        """Recover masked historical numeric attributes, never current labels.

        Zero entity summaries to prevent recovering masked values by subtracting
        from their precomputed aggregates. Drop all entity attributes in this
        auxiliary objective; historical event outcomes remain legitimate inputs.
        """
        x = {k: torch.zeros_like(v) for k, v in batch.x.items() if k != "event"}
        x["event"] = batch.x["event"].clone()
        target = x["event"][mask, 1].clone()
        x["event"][mask, 1] = 0
        x["event"][mask, 3] = 1
        h = self.encode(x, batch.edges)
        return nn.functional.mse_loss(self.reconstruct(h["event"][mask]).squeeze(-1), target)


class TabularMLP(nn.Module):
    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
