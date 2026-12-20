"""Hardware presets.

The point of this module is that the *same* notebook runs on:

* a Tesla T4 (16 GB, free Colab/Kaggle tier)          -> ``t4``
* an 8 GB card (RTX 3060 laptop, M1 Pro, Arc)         -> ``gpu-8g``
* ModelScope GPU box (A10 / 3090 / 4090, 24 GB)       -> ``modelscope-gpu-24g``
* a 48 GB card (A6000 / L40S / MI210 32-48 GB)        -> ``gpu-48g``
* an 80 GB card (A100 / H100 / MI250-300)             -> ``modelscope-gpu-80g``
* Apple Silicon                                        -> ``apple-mps``
* Intel Arc / Data Center GPU Max                     -> ``intel-xpu``
* ModelScope notebook with 8 vCPU and 32 GB RAM       -> ``modelscope-cpu-8x32``
* anything tiny, just to prove the pipeline runs      -> ``cpu-tiny``

Every preset is a *tier*, not a vendor: an H100 and an MI300 both land on
``modelscope-gpu-80g``, and the backend-specific bits (AMP dtype, TF32, scaler,
cache clearing) come from :mod:`notebooky.devices`.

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

from . import devices


# --------------------------------------------------------------------------- #
# preset definition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Preset:
    """Everything that changes when the hardware changes."""

    name: str
    device: str               # "cuda" (NVIDIA *or* AMD ROCm) | "mps" | "xpu" | "cpu"
    batch_size: int           # per device
    grad_accum: int
    window: int               # sequence length fed to the RUL model
    model_size: str           # tiny | base | large | xl | xxl
    amp: bool                 # mixed precision where the backend supports it
    num_workers: int
    lr: float
    epochs: int
    patience: int = 6
    notes: str = ""
    n_gpu: int = 1            # accelerators to use (DataParallel when > 1)
    amp_dtype: str = "float16"  # float16 | bfloat16 | float32
    backend: str = "cuda"      # cuda | rocm | mps | xpu | cpu (informational)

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
        backend="cpu",
        amp_dtype="float32",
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
    # ---- vendor-agnostic tiers ------------------------------------------
    "gpu-8g": Preset(
        name="gpu-8g",
        device="cuda",
        batch_size=64,
        grad_accum=2,
        window=40,
        model_size="base",
        amp=True,
        num_workers=2,
        lr=5e-4,
        epochs=20,
        notes="8 GB tier (RTX 3060/3070, laptop 4060, small Arc): base model, "
              "grad-accum 2 to keep an effective batch of 128.",
    ),
    "gpu-48g": Preset(
        name="gpu-48g",
        device="cuda",
        batch_size=256,
        grad_accum=1,
        window=56,
        model_size="xxl",
        amp=True,
        num_workers=6,
        lr=3e-4,
        epochs=50,
        notes="40-48 GB tier (A6000, L40S, MI210): the 313 M-param model at half the "
              "80 GB batch.",
    ),
    "apple-mps": Preset(
        name="apple-mps",
        device="mps",
        batch_size=64,
        grad_accum=2,
        window=40,
        model_size="base",
        amp=False,
        num_workers=0,
        lr=5e-4,
        epochs=20,
        notes="Apple Silicon: unified memory, fp32 (MPS autocast is version-dependent), "
              "num_workers=0 (forks are hostile to MPS).",
        amp_dtype="float32",
        backend="mps",
    ),
    "intel-xpu": Preset(
        name="intel-xpu",
        device="xpu",
        batch_size=96,
        grad_accum=1,
        window=40,
        model_size="large",
        amp=True,
        num_workers=2,
        lr=4e-4,
        epochs=25,
        notes="Intel Arc / Max: bfloat16 autocast (no scaler needed).",
        backend="xpu",
        amp_dtype="bfloat16",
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
        backend="cpu",
        amp_dtype="float32",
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
    """Report the machine we are running on (any backend)."""
    import platform

    dev = devices.detect()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": round(_ram_gb(), 1),
        "torch": dev.torch,
        "device": dev.device_type,      # cuda | mps | xpu | cpu
        "backend": dev.backend,         # cuda | rocm | mps | xpu | cpu
        "vendor": dev.vendor,
        "gpu_name": None if not dev.is_accelerator else dev.name,
        "vram_gb": None if not dev.is_accelerator else dev.total_memory_gb,
        "gpu_count": dev.count,
        "amp_dtype": dev.amp_dtype,
        "modelscope_env": bool(
            os.environ.get("MODELSCOPE_ENVIRONMENT") or os.environ.get("MODELSCOPE_SDK_PATH")
        ),
    }
    if verbose:
        print("hardware ────────────────────────────────────────────")
        for k, v in info.items():
            print(f"  {k:<14} {v}")
        if dev.per_device_gb:
            print(f"  {'per_device_gb':<14} {dev.per_device_gb}")
        print("─────────────────────────────────────────────────────")
    return info


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def _retarget(preset: Preset, dev: devices.DeviceInfo) -> Preset:
    """Point an existing preset at the device that actually exists.

    A user who forces ``override="t4"`` on an AMD box wants the *16 GB tier*, not a
    crash: the tier (batch, model size, epochs) is kept and the device string, AMP
    dtype and backend are rewritten for the real hardware.
    """
    amp = preset.amp and dev.can_amp
    return replace(
        preset,
        device=dev.device_type,
        backend=dev.backend,
        amp=amp,
        amp_dtype=dev.amp_dtype if amp else "float32",
        n_gpu=max(1, dev.count),
    )


def pick(
    override: str | None = None,
    hardware: dict[str, Any] | None = None,
    quick: bool = False,
    prefer: str | None = None,
) -> Preset:
    """Choose a preset for this machine, whatever GPU it has.

    Parameters
    ----------
    override : name from :data:`PRESETS`, or ``None`` to auto-detect. A forced
               preset is *retargeted* to the real backend (tier kept, device fixed).
    quick    : tiny model, few epochs — but still on the accelerator when there is
               one, so QUICK never hides a broken CUDA/ROCm/MPS/XPU install.
    prefer   : force a backend (``"cuda"``, ``"rocm"``, ``"mps"``, ``"xpu"``,
               ``"cpu"``) — useful to test the CPU path on a GPU box.
    """
    dev = devices.detect(prefer_override=prefer)

    if quick:
        tiny = PRESETS["cpu-tiny"]
        if not dev.is_accelerator:
            return tiny
        return replace(tiny, name=f"tiny-{dev.backend}", device=dev.device_type,
                       backend=dev.backend, amp=False, amp_dtype="float32",
                       n_gpu=max(1, dev.count), num_workers=2)

    if override:
        if override not in PRESETS:
            raise KeyError(f"unknown preset {override!r}; choose from {sorted(PRESETS)}")
        return _retarget(PRESETS[override], dev)

    if dev.backend in ("cuda", "rocm"):
        vram = dev.total_memory_gb or 0.0
        if vram >= 60:
            tier = "modelscope-gpu-80g"
        elif vram >= 40:
            tier = "gpu-48g"
        elif vram >= 20:
            tier = "modelscope-gpu-24g"
        elif vram >= 13:
            tier = "t4"
        else:
            tier = "gpu-8g"
        return _retarget(PRESETS[tier], dev)
    if dev.backend == "mps":
        return _retarget(PRESETS["apple-mps"], dev)
    if dev.backend == "xpu":
        return _retarget(PRESETS["intel-xpu"], dev)

    hw = hardware or describe(verbose=False)
    if (hw.get("cpu_count") or 1) >= 8 and (hw.get("ram_gb") or 0) >= 28:
        return PRESETS["modelscope-cpu-8x32"]
    return PRESETS["cpu-tiny"]


def configure_torch(preset: Preset, verbose: bool = True) -> None:
    """Backend-aware knobs: threads, TF32 (NVIDIA only), cudnn, MPS/XPU guards."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return

    dev = devices.detect(prefer_override=preset.backend if preset.backend != "cuda" else None)
    backend = preset.backend

    if preset.device == "cpu":
        n = min(8, os.cpu_count() or 1)
        torch.set_num_threads(n)
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        if verbose:
            print(f"torch threads = {n}")
        return

    if backend in ("cuda", "rocm"):
        torch.backends.cudnn.benchmark = True
        if backend == "cuda":                      # TF32 is an NVIDIA feature
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
        else:
            # ROCm: let hipBLAS pick its own workspace; TF32 flags do not exist.
            try:
                os.environ.setdefault("HIPBLAS_WORKSPACE_CONFIG", ":4096:8")
            except Exception:
                pass
        if verbose:
            print(f"backend {backend}: cudnn.benchmark=True"
                  + (", TF32 enabled" if backend == "cuda" else ", hipBLAS workspace set"))
        return

    if backend == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        if verbose:
            print("backend mps: fp32, PYTORCH_ENABLE_MPS_FALLBACK=1, no pin_memory")
        return

    if backend == "xpu":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        if verbose:
            print("backend xpu: bfloat16 autocast, TF32 n/a")
        return

    if verbose:  # pragma: no cover - defensive
        print(f"backend {backend}: default settings ({dev.label})")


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
