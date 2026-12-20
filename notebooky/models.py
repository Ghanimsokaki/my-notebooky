"""Sequence models for Remaining-Useful-Life (RUL) regression.

Everything is size-parameterised so the same notebook can run a 60k-parameter
model on 2 CPU cores, or a ~300M-parameter model on an A100.

===========================  ==========  =============
``size``                     ~params     fits on
===========================  ==========  =============
``tiny``                     0.06 M      any CPU
``base``                     0.5 M       8 vCPU / T4
``large``                    4.5 M       T4 16 GB
``xl``                       25 M        T4 16 GB / A10
``xxl``                      300 M       A100 80 GB
===========================  ==========  =============

Reality check: C-MAPSS FD001 has ~19k training windows of 15 features. A
300M-parameter transformer does **not** get better than a well-regularised 0.5M
one on that — it just overfits faster. The big presets exist because they were
asked for, and because the *surrogate* in :mod:`notebooky.design` does scale
with data. See README "Honest expectations".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # torch is optional at import time (numpy-only parts of the package work)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    nn = object  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


# --------------------------------------------------------------------------- #
# size table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelDims:
    d_model: int
    nhead: int
    layers: int
    ff: int
    dropout: float
    stem: bool = True


SIZES: dict[str, ModelDims] = {
    "tiny": ModelDims(64, 4, 2, 128, 0.10),
    "base": ModelDims(128, 8, 4, 256, 0.15),
    "large": ModelDims(384, 8, 8, 768, 0.10),
    "xl": ModelDims(768, 12, 12, 1536, 0.10),
    "xxl": ModelDims(1024, 16, 24, 4096, 0.05),
}


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for the neural models — `pip install torch`.")


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
if _HAS_TORCH:

    class SinusoidalPositions(nn.Module):
        """Fixed sinusoidal position embeddings, added to the token stream."""

        def __init__(self, d_model: int, max_len: int = 1024):
            super().__init__()
            pos = torch.arange(max_len).float().unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
            self.register_buffer("pe", pe, persistent=False)

        def forward(self, x):  # (B, T, D)
            return x + self.pe[: x.size(1)].unsqueeze(0)

    class AttentionPool(nn.Module):
        """Learned-query attention pooling over time."""

        def __init__(self, d_model: int):
            super().__init__()
            self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.key = nn.Linear(d_model, d_model)
            self.value = nn.Linear(d_model, d_model)

        def forward(self, x):
            q = self.query.expand(x.size(0), -1, -1)
            att = (q @ self.key(x).transpose(1, 2)) / np.sqrt(x.size(-1))
            w = torch.softmax(att, dim=-1)
            return self.value(x).mul(w.transpose(1, 2)).sum(1)

    class RULTransformer(nn.Module):
        """Encoder-only transformer with conv stem and attention pooling.

        Input  : ``(B, T, n_features)``
        Output : ``(B, 1)`` RUL in cycles (scaled by ``rul_max``)
        """

        def __init__(
            self,
            n_features: int,
            dims: ModelDims = SIZES["base"],
            rul_max: float = 125.0,
            max_len: int = 1024,
        ):
            super().__init__()
            self.rul_max = float(rul_max)
            d = dims.d_model
            self.inp = nn.Sequential(nn.Linear(n_features, d), nn.GELU())
            self.stem = (
                nn.Sequential(
                    nn.Conv1d(d, d, kernel_size=3, padding=1, groups=1),
                    nn.GELU(),
                    nn.Conv1d(d, d, kernel_size=3, padding=1),
                    nn.GELU(),
                )
                if dims.stem
                else nn.Identity()
            )
            self.pos = SinusoidalPositions(d, max_len=max_len)
            self.blocks = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=dims.nhead,
                    dim_feedforward=dims.ff,
                    dropout=dims.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=dims.layers,
                enable_nested_tensor=False,
            )
            self.norm = nn.LayerNorm(d)
            self.pool = AttentionPool(d)
            self.head = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Dropout(dims.dropout),
                nn.Linear(d, 1),
            )

        def forward(self, x):
            h = self.inp(x)
            h = self.stem(h.transpose(1, 2)).transpose(1, 2)
            h = self.pos(h)
            h = self.norm(self.blocks(h))
            pooled = torch.cat([self.pool(h), h[:, -1]], dim=-1)
            return torch.sigmoid(self.head(pooled).squeeze(-1)) * self.rul_max

    class GRURUL(nn.Module):
        """Small recurrent baseline — cheap and surprisingly strong on C-MAPSS."""

        def __init__(self, n_features: int, hidden: int = 64, layers: int = 1,
                     rul_max: float = 125.0, bidirectional: bool = True):
            super().__init__()
            self.rul_max = float(rul_max)
            self.gru = nn.GRU(
                n_features, hidden, num_layers=layers, batch_first=True,
                bidirectional=bidirectional,
            )
            mult = 2 if bidirectional else 1
            self.head = nn.Sequential(
                nn.LayerNorm(hidden * mult), nn.Linear(hidden * mult, 1)
            )

        def forward(self, x):
            out, _ = self.gru(x)
            return torch.sigmoid(self.head(out[:, -1]).squeeze(-1)) * self.rul_max

    class RocketIntentNet(nn.Module):
        """The chat intent classifier from v15, but size-parameterised.

        Kept as a torch model so the notebook has one training stack.
        """

        def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, ...] = (768, 384, 192),
                     dropout: float = 0.2):
            super().__init__()
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.LeakyReLU(0.01), nn.Dropout(dropout)]
                prev = h
            layers += [nn.Linear(prev, n_classes)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)


# --------------------------------------------------------------------------- #
# public builders
# --------------------------------------------------------------------------- #
def build_rul_model(
    n_features: int,
    size: str = "base",
    rul_max: float = 125.0,
    arch: str = "transformer",
    **kwargs,
):
    """Return ``(model, info)`` with a parameter count and the dims used."""
    _require_torch()
    if arch == "gru":
        model = GRURUL(n_features, hidden=kwargs.pop("hidden", 64), rul_max=rul_max)
        dims = {"arch": "gru", "hidden": kwargs.pop("hidden", 64)}
    else:
        dims = SIZES[size]
        model = RULTransformer(n_features, dims=dims, rul_max=rul_max, **kwargs)
        dims = {"arch": "transformer", **dims.__dict__}
    n = n_params(model)
    info = {"size": size, "params": n, "dims": dims, "n_features": n_features}
    return model, info


def n_params(model) -> int:
    """Trainable parameter count."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_intent_net(in_dim: int, n_classes: int, size: str = "base"):
    """Intent classifier sized for the hardware preset."""
    _require_torch()
    hidden = {
        "tiny": (192, 96),
        "base": (384, 192, 96),
        "large": (768, 384, 192),
        "xl": (1024, 512, 256, 128),
        "xxl": (2048, 1024, 512, 256),
    }[size]
    model = RocketIntentNet(in_dim, n_classes, hidden=hidden)
    return model, {"size": size, "params": n_params(model), "hidden": hidden}


def parameter_budget_table(n_features: int = 15) -> list[dict]:
    """Exact parameter counts for every size preset.

    Models are instantiated on the ``meta`` device, so counting the 313 M-param
    preset costs no RAM at all — you can read this table on a 2 GB laptop.
    """
    _require_torch()
    rows = []
    for name in SIZES:
        with torch.device("meta"):
            model = RULTransformer(n_features, dims=SIZES[name])
        rows.append({
            "size": name, "params": n_params(model),
            "d_model": SIZES[name].d_model, "layers": SIZES[name].layers,
            "params_human": f"{n_params(model)/1e6:.2f} M",
        })
    return rows
