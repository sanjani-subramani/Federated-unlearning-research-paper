"""Mimir personalization: shared prompt generator + base prompt, private per-client descriptor.

Interpretation (the paper's matrix sizes are loosely typed): each of the l feature dimensions is
one scalar "token". The descriptor supplies the queries, the base prompt supplies keys and values,
so the attention map is l x l and the output is one value per feature dimension.

DEVIATION: that attention is nearly uniform for any descriptor, so on its own the descriptor had no effect on
the prompt. The descriptor is therefore also added to the prompt as a private per-client offset:
    P_i = P_base + attention_output(d_i, P_base) + d_i
"""
import math
import torch
import torch.nn as nn


class PromptGenerator(nn.Module):
    """Holds the shared pieces: P_base and the cross-attention weights."""

    def __init__(self, feat_dim: int, l_k: int = 16, l_v: int = 16):
        super().__init__()
        self.feat_dim, self.l_k = feat_dim, l_k
        self.p_base = nn.Parameter(torch.ones(feat_dim) + 0.01 * torch.randn(feat_dim))
        self.w_q = nn.Parameter(torch.randn(1, l_k) / math.sqrt(l_k))
        self.w_k = nn.Parameter(torch.randn(1, l_k) / math.sqrt(l_k))
        self.w_v = nn.Parameter(torch.randn(1, l_v) / math.sqrt(l_v))
        self.w_proj = nn.Parameter(torch.randn(l_v, 1) / math.sqrt(l_v))

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        descriptor = descriptor.to(self.p_base.device)
        q = descriptor.unsqueeze(1) @ self.w_q          # (l, l_k)
        k = self.p_base.unsqueeze(1) @ self.w_k         # (l, l_k)
        v = self.p_base.unsqueeze(1) @ self.w_v         # (l, l_v)
        attn = torch.softmax(q @ k.t() / math.sqrt(self.l_k), dim=-1)   # (l, l)
        delta = (attn @ v @ self.w_proj).squeeze(1)     # (l,)
        return self.p_base + delta + descriptor


def new_descriptor(feat_dim: int, seed: int) -> torch.Tensor:
    """Zero start: no random per-client signal; a descriptor holds only what the client's training adds.
    (`seed` is kept for the callers; nothing random is drawn.)"""
    return torch.zeros(feat_dim)


def refine_features(f: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
    """Hadamard product with the prompt, rescaled to keep each sample's feature norm."""
    g = f * prompt
    return g * (f.norm(dim=1, keepdim=True) / (g.norm(dim=1, keepdim=True) + 1e-8))


class PromptedModel(nn.Module):
    """Backbone (theta, phi) + shared prompt generator. The descriptor is passed in at call time."""

    def __init__(self, backbone: nn.Module, l_k: int = 16, l_v: int = 16):
        super().__init__()
        self.backbone = backbone
        self.prompt_gen = PromptGenerator(backbone.feat_dim, l_k, l_v).to(next(backbone.parameters()).device)

    def features(self, x, descriptor, return_acts: bool = False):
        out = self.backbone.features(x, return_acts=return_acts)
        f, acts = out if return_acts else (out, None)
        fp = refine_features(f, self.prompt_gen(descriptor))
        return (fp, acts) if return_acts else fp

    def forward(self, x, descriptor, return_acts: bool = False):
        out = self.features(x, descriptor, return_acts)
        if return_acts:
            fp, acts = out
            return self.backbone.head(fp), fp, acts
        return self.backbone.head(out)
