"""Small shared helpers: seeding, formatting, timing, artifact paths."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NOTEBOOKY_DATA", REPO_ROOT / "data" / "CMAPSSData"))
ARTIFACT_DIR = Path(os.environ.get("NOTEBOOKY_ARTIFACTS", REPO_ROOT / "artifacts"))


def ensure_dir(path: str | os.PathLike) -> Path:
    """mkdir -p and return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def artifact(*parts: str) -> Path:
    """Path inside the artifacts directory (created on demand)."""
    p = ensure_dir(ARTIFACT_DIR).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# seeding / determinism
# --------------------------------------------------------------------------- #
def seed_everything(seed: int = 1337, deterministic: bool = False) -> int:
    """Seed python, numpy and torch (if installed). Returns the seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover - numpy is a hard dep in practice
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    return seed


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def human_int(n: float) -> str:
    """1234567 -> '1.23M'."""
    n = float(n)
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return f"{n:.0f}"


def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def banner(title: str, char: str = "─") -> str:
    line = char * max(8, min(78, len(title) + 8))
    text = f"{line}\n  {title}\n{line}"
    print(text)
    return text


def table(rows: list[dict], columns: list[str] | None = None) -> str:
    """Tiny dependency-free ASCII table."""
    if not rows:
        return "(empty)"
    columns = columns or list(rows[0].keys())
    widths = {
        c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in columns
    }
    head = "  ".join(str(c).ljust(widths[c]) for c in columns)
    sep = "  ".join("-" * widths[c] for c in columns)
    body = [
        "  ".join(str(r.get(c, "")).ljust(widths[c]) for c in columns) for r in rows
    ]
    out = "\n".join([head, sep, *body])
    print(out)
    return out


def save_json(path: str | os.PathLike, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, default=str))
    return p


def load_json(path: str | os.PathLike) -> dict:
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
@dataclass
class Timer:
    label: str = ""

    def __post_init__(self) -> None:
        self.t0 = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.label:
            print(f"[{self.label}] {self.elapsed:.2f}s")

    def __repr__(self) -> str:  # pragma: no cover
        return f"Timer({self.label!r}, {self.elapsed:.2f}s)"


# --------------------------------------------------------------------------- #
# optional dependency helper
# --------------------------------------------------------------------------- #
def require(module: str, hint: str = "") -> object:
    """Import a module or raise a friendly error."""
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover
        msg = f"`{module}` is required for this step."
        if hint:
            msg += f" {hint}"
        raise ImportError(msg) from exc


def has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None
