"""Hardware presets.

The point of this module is that the *same* notebook runs on:

* a Tesla T4 (16 GB, free Colab/Kaggle tier)          -> ``t4``
* ModelScope notebook with 8 vCPU and 32 GB RAM       -> ``modelscope-cpu-8x32``
* ModelScope GPU box (A10 / A100 / V100 24-80 GB)     -> ``modelscope-gpu-*``
* anything tiny, just to prove the pipeline runs      -> ``cpu-tiny``

Usage
-----
>>> from notebooky import presets
>>> presets.describe()                     # what am I actually on?
>>> cfg = presets.pick()                   # auto-select
>>> cfg = presets.pick(override="t4")      # force
>>> presets.configure_torch(cfg)           # threads / TF32 / cudnn
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any


# --------------------------------------------------------------------------- #
# preset definition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Preset:
    """Everything that changes when the hardware changes."""

    name: str
    device: str               # "cuda" | "cpu"
    batch_size: int
    grad_accum: int
    window: int               # sequence length fed to the RUL model
    model_size: str           # tiny | base | large | xl | xxl
    amp: bool                 # mixed precision (CUDA only)
    num_workers: int
    lr: float
    epochs: int
    patience: int = 6
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:  # pragma: no cover
        kv = ", ".join(f"{k}={v}" for k, v in self.to_dict().items())
        return f"Preset({kv})"


PRESETS: dict[str, Preset] = {
    # ---- free-tier / Colab Tesla T4 -------------------------------------
    "t4": Preset(
        name="t4",
        device="cuda",
        batch_size=96,
        grad_accum=1,
        window=40,
        model_size="large",
        amp=True,
        num_workers=2,
        lr=3e-4,
        epochs=30,
        notes="Tesla T4 16 GB: fp16 AMP, ~20M-param transformer fits easily.",
    ),
    # ---- ModelScope: 8 vCPU / 32 GB RAM, no GPU -------------------------
    "modelscope-cpu-8x32": Preset(
        name="modelscope-cpu-8x32",
        device="cpu",
        batch_size=64,
        grad_accum=2,
        window=40,
        model_size="base",
        amp=False,
        num_workers=4,
        lr=5e-4,
        epochs=12,
        notes="8 cores / 32 GB: fp32, grad-accum to keep an effective batch of 128.",
    ),
    # ---- ModelScope GPU boxes -------------------------------------------
    "modelscope-gpu-24g": Preset(
        name="modelscope-gpu-24g",
        device="cuda",
        batch_size=192,
        grad_accum=1,
        window=50,
        model_size="xl",
        amp=True,
        num_workers=4,
        lr=4e-4,
        epochs=40,
        notes="A10 / 3090 / 4090 class: ~90M-param model + longer window.",
    ),
    "modelscope-gpu-80g": Preset(
        name="modelscope-gpu-80g",
        device="cuda",
        batch_size=512,
        grad_accum=1,
        window=60,
        model_size="xxl",
        amp=True,
        num_workers=8,
        lr=3e-4,
        epochs=60,
        notes="A100/H100 80 GB: ~300M-param model. Overkill for C-MAPSS, see README.",
    ),
    # ---- fallback -------------------------------------------------------
    "cpu-tiny": Preset(
        name="cpu-tiny",
        device="cpu",
        batch_size=32,
        grad_accum=1,
        window=30,
        model_size="tiny",
        amp=False,
        num_workers=0,
        lr=1e-3,
        epochs=4,
        notes="Smoke-test preset: proves the whole pipeline runs in seconds.",
    ),
}


# --------------------------------------------------------------------------- #
# hardware detection
# --------------------------------------------------------------------------- #
def _ram_gb() -> float:
    """Total system RAM in GB (Linux/macOS, no third-party deps)."""
    try:  # linux
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    try:  # macOS / generic
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024**3
    except (ValueError, OSError, AttributeError):
        return 0.0


def describe(verbose: bool = True) -> dict[str, Any]:
    """Report the machine we are running on."""
    import platform

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": round(_ram_gb(), 1),
        "torch": None,
        "device": "cpu",
        "gpu_name": None,
        "vram_gb": None,
        "modelscope_env": bool(
            os.environ.get("MODELSCOPE_ENVIRONMENT") or os.environ.get("MODELSCOPE_SDK_PATH")
        ),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device"] = "cuda"
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / 1024**3, 1)
    except Exception:
        pass
    if verbose:
        print("hardware ────────────────────────────────────────────")
        for k, v in info.items():
            print(f"  {k:<14} {v}")
        print("─────────────────────────────────────────────────────")
    return info


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def pick(
    override: str | None = None,
    hardware: dict[str, Any] | None = None,
    quick: bool = False,
) -> Preset:
    """Choose a preset for this machine.

    Parameters
    ----------
    override : name from :data:`PRESETS`, or ``None`` to auto-detect.
    quick    : force ``cpu-tiny`` (used by the smoke-test notebooks).
    """
    if quick:
        return PRESETS["cpu-tiny"]
    if override:
        if override not in PRESETS:
            raise KeyError(f"unknown preset {override!r}; choose from {sorted(PRESETS)}")
        return PRESETS[override]

    hw = hardware or describe(verbose=False)
    if hw["device"] == "cuda":
        vram = hw.get("vram_gb") or 0
        if vram >= 60:
            return PRESETS["modelscope-gpu-80g"]
        if vram >= 20:
            return PRESETS["modelscope-gpu-24g"]
        return PRESETS["t4"]  # 12-16 GB tier
    # CPU only
    if hw["cpu_count"] >= 8 and hw["ram_gb"] >= 28:
        return PRESETS["modelscope-cpu-8x32"]
    return PRESETS["cpu-tiny"]


def configure_torch(preset: Preset, verbose: bool = True) -> None:
    """Set thread counts and fast-but-safe CUDA flags."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    if preset.device == "cpu":
        n = min(8, os.cpu_count() or 1)
        torch.set_num_threads(n)
        if verbose:
            print(f"torch threads = {n}")
    else:
        torch.backends.cudnn.benchmark = True
        try:  # Ampere+ TF32 matmuls: ~1.3x free speedup
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass


def with_overrides(preset: Preset, **kwargs: Any) -> Preset:
    """``presets.with_overrides(cfg, epochs=1)`` -> new frozen Preset."""
    return replace(preset, **kwargs)


def summary() -> str:
    """Render all presets as a table (handy inside a notebook cell)."""
    from .utils import table

    rows = [p.to_dict() for p in PRESETS.values()]
    cols = [
        "name",
        "device",
        "model_size",
        "batch_size",
        "grad_accum",
        "window",
        "amp",
        "epochs",
        "lr",
    ]
    return table([{c: r[c] for c in cols} for r in rows], cols)
