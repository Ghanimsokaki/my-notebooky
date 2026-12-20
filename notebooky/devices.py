"""One device layer for every accelerator a notebook might land on.

Torch exposes five *different* stories behind ``torch.device``:

===========  =========================  ====================  ====================
backend      how it appears             ``device_type``       practical AMP dtype
===========  =========================  ====================  ====================
NVIDIA CUDA  ``torch.cuda`` + no HIP    ``"cuda"``            float16 (+ TF32)
AMD ROCm     ``torch.cuda`` + HIP set   ``"cuda"``            float16 (no TF32)
Apple MPS    ``torch.backends.mps``     ``"mps"``             fp32 mostly (fp16 OK)
Intel XPU    ``torch.xpu``              ``"xpu"``             bfloat16
CPU          always                     ``"cpu"``             bfloat16 (fast-ish)
===========  =========================  ====================  ====================

Two traps this module exists to avoid:

* ROCm looks exactly like CUDA from Python (``torch.cuda.is_available()`` is True and
  the device string is ``"cuda"``) — so "is this an NVIDIA card?" must be answered by
  ``torch.version.hip``, not by ``is_available()``.
* MPS and XPU are *not* ``"cuda"``, so any ``if device == "cuda"`` in training code
  silently turns mixed precision off (and, worse, ``GradScaler("cuda")`` would raise or
  no-op). Everything downstream goes through :func:`amp_config` instead.

``torch`` is imported lazily: the notebook the user opens may not have it installed
yet, and detection still has to answer "cpu".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# --------------------------------------------------------------------------- #
# what we found
# --------------------------------------------------------------------------- #
@dataclass
class DeviceInfo:
    backend: str = "cpu"          # cuda | rocm | mps | xpu | cpu
    device_type: str = "cpu"      # what torch.device() wants
    name: str = "cpu"
    vendor: str = "generic"       # nvidia | amd | apple | intel | generic
    total_memory_gb: float = 0.0
    count: int = 0                # number of accelerators
    per_device_gb: list[float] = field(default_factory=list)
    amp_dtype: str = "float32"    # float16 | bfloat16 | float32
    torch: str | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)

    # -- derived ----------------------------------------------------------
    @property
    def is_accelerator(self) -> bool:
        return self.backend != "cpu"

    @property
    def is_nvidia(self) -> bool:
        return self.backend == "cuda"

    @property
    def is_amd(self) -> bool:
        return self.backend == "rocm"

    @property
    def can_amp(self) -> bool:
        return self.amp_dtype != "float32"

    @property
    def label(self) -> str:
        if not self.is_accelerator:
            return "CPU"
        n = f" x{self.count}" if self.count > 1 else ""
        return f"{self.name} ({self.backend}, {self.total_memory_gb:.1f} GB{n})"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label"] = self.label
        return d


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def _cuda_like() -> dict[str, Any] | None:
    """NVIDIA CUDA *or* AMD ROCm — torch presents both through ``torch.cuda``."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch is a hard dep in practice
        return None
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:  # pragma: no cover
        return None

    hip = getattr(torch.version, "hip", None)
    backend = "rocm" if hip else "cuda"
    count = torch.cuda.device_count()
    names, sizes = [], []
    for i in range(count):
        try:
            p = torch.cuda.get_device_properties(i)
            names.append(p.name)
            sizes.append(round(p.total_memory / 1024 ** 3, 1))
        except Exception:  # pragma: no cover
            names.append("unknown")
            sizes.append(0.0)

    first = names[0] if names else "unknown"
    lower = first.lower()
    if backend == "rocm":
        vendor = "amd"
        dtype = "float16"
    else:
        vendor = "nvidia"
        # fp16 needs a scaler; bf16 (Ampere+) does not and is more forgiving, but
        # fp16 is still the faster choice on T4/V100/consumer cards, so: fp16 with
        # a scaler, unless the card is Ampere+ *and* the user asks for bf16.
        dtype = "float16"

    caps: dict[str, Any] = {"hip": hip}
    try:
        p0 = torch.cuda.get_device_properties(0)
        caps.update({"cc": f"{p0.major}.{p0.minor}", "sm": f"sm_{p0.major}{p0.minor}",
                     "multi_processor_count": getattr(p0, "multi_processor_count", None)})
    except Exception:  # pragma: no cover
        pass
    return {
        "backend": backend,
        "device_type": "cuda",
        "name": first,
        "vendor": vendor,
        "count": count,
        "per_device_gb": sizes,
        "total_memory_gb": round(sum(sizes), 1),
        "amp_dtype": dtype,
        "capabilities": caps,
        "gpu_name_hint": lower,
    }


def _mps() -> dict[str, Any] | None:
    try:
        import torch

        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return None
        name = "Apple Silicon GPU"
        try:
            import platform

            if platform.processor():
                name = f"Apple MPS ({platform.machine()})"
        except Exception:  # pragma: no cover
            pass
        return {
            "backend": "mps", "device_type": "mps", "name": name, "vendor": "apple",
            "count": 1, "per_device_gb": [0.0], "total_memory_gb": 0.0,
            # unified memory, no reliable VRAM query; fp16 autocast on MPS is
            # supported but numerically uneven across torch versions -> stay fp32.
            "amp_dtype": "float32", "capabilities": {},
        }
    except Exception:  # pragma: no cover
        return None


def _xpu() -> dict[str, Any] | None:
    try:
        import torch

        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return None
        count = torch.xpu.device_count()
        sizes = []
        for i in range(count):
            try:
                sizes.append(round(torch.xpu.get_device_properties(i).total_memory / 1024 ** 3, 1))
            except Exception:  # pragma: no cover
                sizes.append(0.0)
        return {
            "backend": "xpu", "device_type": "xpu", "name": "Intel XPU", "vendor": "intel",
            "count": count, "per_device_gb": sizes, "total_memory_gb": round(sum(sizes), 1),
            "amp_dtype": "bfloat16", "capabilities": {},
        }
    except Exception:  # pragma: no cover
        return None


def detect(prefer_override: str | None = None) -> DeviceInfo:
    """Best available accelerator, or CPU.

    ``prefer_override`` may be ``"cuda"``, ``"rocm"``, ``"mps"``, ``"xpu"`` or
    ``"cpu"`` to force a backend (useful for testing the CPU path on a GPU box).
    """
    try:
        import torch

        torch_str = torch.__version__
    except Exception:  # pragma: no cover
        torch_str = None

    found: dict[str, Any] | None = None
    if prefer_override in (None, "cuda", "rocm"):
        cand = _cuda_like()
        if cand is not None and (prefer_override in (None, cand["backend"])):
            found = cand
    if found is None and prefer_override in (None, "mps"):
        found = _mps()
    if found is None and prefer_override in (None, "xpu"):
        found = _xpu()

    if found is None:
        info = DeviceInfo(torch=torch_str)
    else:
        hint = found.pop("gpu_name_hint", "")
        info = DeviceInfo(torch=torch_str, **found)
        if hint and "t4" in hint:
            info.capabilities["tier"] = "t4"
    return info


# --------------------------------------------------------------------------- #
# what to do with it
# --------------------------------------------------------------------------- #
def amp_config(dev: DeviceInfo, requested: bool = True) -> tuple[bool, str | None]:
    """Return ``(enabled, dtype_name)`` for autocast on this backend.

    ``bfloat16`` never needs a gradient scaler, ``float16`` does, and CPU/MPS prefer
    no mixed precision at all — which is exactly what the preset's ``amp`` flag plus
    this function decide.
    """
    if not requested or dev.amp_dtype == "float32":
        return False, None
    return True, dev.amp_dtype


def needs_scaler(dtype_name: str | None, backend: str) -> bool:
    """fp16 on CUDA/ROCm needs loss scaling; bf16 and non-CUDA backends do not."""
    return dtype_name == "float16" and backend in ("cuda", "rocm")


def empty_cache(dev: DeviceInfo) -> None:
    try:
        import torch

        if dev.backend in ("cuda", "rocm"):
            torch.cuda.empty_cache()
        elif dev.backend == "xpu":
            torch.xpu.empty_cache()
        elif dev.backend == "mps":
            torch.mps.empty_cache()
    except Exception:  # pragma: no cover - best effort
        pass


def seed_all(seed: int) -> None:
    """Seed every backend we know about (no-ops that don't exist are skipped)."""
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass


def describe(dev: DeviceInfo | None = None, verbose: bool = True) -> dict[str, Any]:
    dev = dev or detect()
    info = dev.to_dict()
    if verbose:
        print("device ──────────────────────────────────────────────")
        for k, v in info.items():
            if k in ("capabilities", "per_device_gb"):
                continue
            print(f"  {k:<16} {v}")
        if dev.per_device_gb:
            print(f"  {'per_device_gb':<16} {dev.per_device_gb}")
        if dev.capabilities:
            print(f"  {'capabilities':<16} {dev.capabilities}")
        print("─────────────────────────────────────────────────────")
    return info
