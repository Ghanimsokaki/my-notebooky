"""NASA C-MAPSS turbofan degradation data.

C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) ships four
sub-datasets of run-to-failure trajectories:

======  ======  ======================  ===========================
subset  units   operating conditions    fault modes
======  ======  ======================  ===========================
FD001   100     1                       1 (HPC degradation)
FD002   260     6                       1
FD003   100     1                       2 (HPC + fan)
FD004   249     6                       2
======  ======  ======================  ===========================

Each row is ``unit, cycle, op1..op3, s1..s21``. The task is Remaining Useful
Life (RUL) regression: how many cycles until failure.

Getting the data
----------------
The official copy lives on the NASA PCoE data set repository (a ``.zip`` behind
a redirect that changes from time to time), so this module tries, in order:

1. ``$NOTEBOOKY_DATA`` / ``data/CMAPSSData/`` — a local copy you already have.
2. a public GitHub mirror (verified to exist; see ``MIRRORS``).
3. ``modelscope`` dataset snapshot, if the ``modelscope`` package is installed.
4. **a synthetic C-MAPSS-shaped generator** so the notebook always runs.

The source actually used is always reported, and synthetic data is labelled
``SYNTHETIC`` everywhere so you can never mistake a demo for a result.
"""
from __future__ import annotations

import time

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .utils import DATA_DIR, ensure_dir

# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op1", "op2", "op3"]

#: sensors that are (near-)constant in FD001/FD003 and add nothing but noise
DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
USED_SENSORS = [s for s in SENSOR_COLS if s not in DROPPED_SENSORS]

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MULTI_CONDITION = {"FD002", "FD004"}

#: the standard RUL clipping cap from the literature (piecewise-linear target)
RUL_CAP = 125.0

# --------------------------------------------------------------------------- #
# mirrors (paths verified through the GitHub API)
# --------------------------------------------------------------------------- #
#: ``{file}`` is e.g. ``train_FD001.txt``
MIRRORS: list[str] = [
    "https://raw.githubusercontent.com/jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction/master/CMAPSSData/{file}",
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/{file}",
]
#: ModelScope dataset id that carries the same files (optional, best effort)
MODELSCOPE_DATASET = "AI-ModelScope/CMAPSS"


@dataclass
class CMAPSSData:
    """Everything a model needs for one subset."""

    subset: str
    source: str
    x_train: np.ndarray          # (n, window, features)
    y_train: np.ndarray          # (n,)
    x_test: np.ndarray           # (n_units, window, features)
    y_test: np.ndarray           # (n_units,)  ground-truth RUL
    test_units: np.ndarray       # (n_units,)  unit ids
    feature_names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return int(self.x_train.shape[-1])

    @property
    def window(self) -> int:
        return int(self.x_train.shape[1])

    def describe(self) -> str:
        txt = (
            f"{self.subset} [{self.source}]: train {self.x_train.shape}  "
            f"test {self.x_test.shape}  features {self.n_features}  "
            f"window {self.window}"
        )
        print(txt)
        return txt


# --------------------------------------------------------------------------- #
# raw parsing
# --------------------------------------------------------------------------- #
def read_txt(path: str | os.PathLike) -> np.ndarray:
    """Read one ``train_FDxxx.txt`` / ``test_FDxxx.txt`` into a float array."""
    rows = []
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 26:  # ignore trailing blank lines / junk
                rows.append([float(p) for p in parts])
    return np.asarray(rows, dtype=np.float64)


def read_rul(path: str | os.PathLike) -> np.ndarray:
    vals = [float(line.split()[0]) for line in open(path) if line.strip()]
    return np.asarray(vals, dtype=np.float64)


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #
# A machine with no route to GitHub should fall back to synthetic data in seconds,
# not minutes: every mirror attempt shares one wall-clock budget, and once a
# connection looks dead we stop trying for the rest of the session.
DOWNLOAD_BUDGET_S = 20.0
_SESSION = {"network_dead": False, "seconds_spent": 0.0}


def network_available() -> bool:
    return not _SESSION["network_dead"]


def _try_download(subset: str, dest: Path, verbose: bool = True) -> bool:
    files = [f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt"]
    if all((dest / f).exists() and (dest / f).stat().st_size > 1000 for f in files):
        return True  # already there

    if _SESSION["network_dead"]:
        return False
    t_start = time.monotonic()
    for template in MIRRORS:
        if _SESSION["seconds_spent"] > DOWNLOAD_BUDGET_S:
            _SESSION["network_dead"] = True
            if verbose:
                print(f"  download budget ({DOWNLOAD_BUDGET_S:.0f}s) exhausted — "
                      "using the synthetic fallback")
            return False
        ok = True
        for f in files:
            url = template.format(file=f)
            target = dest / f
            try:
                if verbose:
                    print(f"  ↓ {url}")
                with urllib.request.urlopen(url, timeout=8) as resp:
                    blob = resp.read()
                if len(blob) < 1000:
                    raise OSError("suspiciously small file")
                target.write_bytes(blob)
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                if verbose:
                    print(f"    failed: {type(exc).__name__}: {exc}")
                ok = False
                break
        _SESSION["seconds_spent"] += time.monotonic() - t_start
        if ok:
            return True
    if _SESSION["seconds_spent"] > DOWNLOAD_BUDGET_S:
        _SESSION["network_dead"] = True
    return False


def _try_modelscope(dest: Path, verbose: bool = True) -> bool:
    """Optional: pull the dataset from the ModelScope hub."""
    if _SESSION["network_dead"]:
        return False
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except Exception:
        return False
    try:
        if verbose:
            print(f"  trying modelscope dataset {MODELSCOPE_DATASET} …")
        local = snapshot_download(MODELSCOPE_DATASET, cache_dir=str(dest.parent))
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"    modelscope unavailable: {type(exc).__name__}: {exc}")
        return False
    for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        hits = list(Path(local).rglob(name))
        if hits:
            ensure_dir(dest)
            for f in hits[0].parent.glob("*.txt"):
                (dest / f.name).write_bytes(f.read_bytes())
            return True
    return False


def ensure_files(subset: str = "FD001", data_dir: str | os.PathLike | None = None,
                 verbose: bool = True) -> tuple[str, Path]:
    """Make ``train/test/RUL`` files available locally.

    Returns ``(source_label, directory)``. Raises nothing: the caller decides
    whether to fall back to synthetic data.
    """
    dest = ensure_dir(Path(data_dir) if data_dir else DATA_DIR)
    have = all((dest / f).exists() for f in
               (f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt"))
    if have:
        return "local", dest
    if verbose:
        print(f"[cmapss] no local {subset} files in {dest}, trying mirrors …")
    if _try_download(subset, dest, verbose=verbose):
        return "github-mirror", dest
    if _try_modelscope(dest, verbose=verbose):
        return "modelscope", dest
    return "missing", dest


# --------------------------------------------------------------------------- #
# synthetic fallback
# --------------------------------------------------------------------------- #
def synthetic_subset(subset: str = "FD001", seed: int = 7) -> dict[str, np.ndarray]:
    """Generate C-MAPSS-shaped run-to-failure data with plausible degradation.

    This exists so the notebook is runnable offline and so you can unit-test the
    pipeline. It is *not* a substitute for the real data — the numbers are made
    up from a hand-tuned wear model, not from a turbofan simulation.
    """
    rng = np.random.default_rng(seed)
    n_units = {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}[subset]
    n_cond = 6 if subset in MULTI_CONDITION else 1
    two_modes = subset in {"FD003", "FD004"}

    def unit_trajectory(n_cycles: int, life: int, cond: int, mode: int) -> np.ndarray:
        """Sensors as a function of *remaining life*, like the real C-MAPSS model.

        Degradation advances at a rate set by cycles-to-failure, not by the
        fraction of life consumed: that is why RUL is recoverable from a window
        (and why the literature hits RMSE ~12), and why a long-lived unit looks
        healthy for longer rather than "equally worn".
        """
        rul = np.arange(life, life - n_cycles, -1, dtype=np.float64)   # remaining life
        severity = np.clip(1.0 - rul / RUL_CAP, 0.0, 1.0)               # 0 healthy -> 1 dying
        base = np.zeros((n_cycles, 21))
        offsets = rng.normal(0, 1.0, 21)        # per-unit sensor bias
        drifts = rng.normal(0, 0.25, 21)        # small per-unit trend variation
        for j in range(21):
            sign = 1.0 if (j + mode) % 3 else -1.0
            slope = sign * (0.75 + abs(drifts[j])) * (1.0 + 0.25 * (mode == 1 and j % 2))
            base[:, j] = 642.0 + 40 * offsets[j] + slope * 18.0 * severity ** 1.3
        noise = rng.normal(0, 0.6, (n_cycles, 21))
        base += noise * (1.5 + 5.0 * severity)[:, None]
        if n_cond > 1:
            base *= 0.85 + 0.3 * (cond / (n_cond - 1))
        return base

    def op_settings(n: int, cond: int) -> np.ndarray:
        if n_cond == 1:
            return np.tile(np.array([-0.0007, 0.0004, 100.0]), (n, 1))
        centres = np.array([
            [0.0, 0.0, 100.0], [10.0, 0.25, 100.0], [20.0, 0.7, 100.0],
            [25.0, 0.62, 60.0], [35.0, 0.84, 100.0], [42.0, 0.84, 100.0],
        ])
        c = centres[cond % len(centres)]
        return np.tile(c, (n, 1)) + rng.normal(0, 0.02, (n, 3))

    train_rows, test_rows, rul_rows, units = [], [], [], []
    for u in range(1, n_units + 1):
        life = int(rng.integers(128, 362))
        cond = int(rng.integers(0, n_cond))
        mode = int(rng.integers(0, 2)) if two_modes else 0
        traj = unit_trajectory(life, life, cond, mode)
        ops = op_settings(life, cond)
        rows = np.column_stack([np.full(life, u), np.arange(1, life + 1), ops, traj])
        train_rows.append(rows)

        # test trajectory is truncated somewhere in the second half of life
        cut = int(rng.integers(int(0.55 * life), life))
        traj_t = unit_trajectory(cut, life, cond, mode)
        ops_t = op_settings(cut, cond)
        test_rows.append(
            np.column_stack([np.full(cut, u), np.arange(1, cut + 1), ops_t, traj_t])
        )
        rul_rows.append(life - cut)
        units.append(u)

    return {
        "train": np.vstack(train_rows),
        "test": np.vstack(test_rows),
        "rul": np.asarray(rul_rows, dtype=np.float64),
    }


# --------------------------------------------------------------------------- #
# feature engineering
# --------------------------------------------------------------------------- #
def _kmeans_small(x: np.ndarray, k: int, iters: int = 30, seed: int = 0) -> np.ndarray:
    """Dependency-free k-means, used to recover the 6 operating conditions."""
    rng = np.random.default_rng(seed)
    centres = x[rng.choice(len(x), size=k, replace=False)]
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        d = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            if np.any(labels == c):
                centres[c] = x[labels == c].mean(0)
    return labels


def add_rul(raw: np.ndarray, cap: float = RUL_CAP) -> np.ndarray:
    """Piecewise-linear RUL target: ``min(max_cycle - cycle, cap)``."""
    out = np.zeros(len(raw))
    for unit in np.unique(raw[:, 0]):
        m = raw[:, 0] == unit
        cycles = raw[m, 1]
        out[m] = np.minimum(cycles.max() - cycles, cap)
    return out


def _standardise(
    train_x: np.ndarray,
    others: list[np.ndarray],
    train_labels: np.ndarray | None = None,
    other_labels: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], dict]:
    """z-score using train statistics only (optionally per operating condition)."""
    stats: dict = {}
    if train_labels is None:
        mu, sd = train_x.mean(0), train_x.std(0) + 1e-8
        stats["global"] = (mu.tolist(), sd.tolist())
        return [((train_x - mu) / sd).astype(np.float32)] + [
            ((x - mu) / sd).astype(np.float32) for x in others
        ], {"global": True}

    outs_train = np.zeros_like(train_x, dtype=np.float32)
    outs_other = [np.zeros_like(x, dtype=np.float32) for x in others]
    for c in np.unique(train_labels):
        m = train_labels == c
        if not m.any():
            continue
        mu, sd = train_x[m].mean(0), train_x[m].std(0) + 1e-8
        stats[f"cond{int(c)}"] = (mu.tolist(), sd.tolist())
        outs_train[m] = (train_x[m] - mu) / sd
        for i, x in enumerate(others):
            labels = other_labels[i] if other_labels else None
            mo = m[: len(x)] if labels is None else labels == c
            if mo.any():
                outs_other[i][mo] = (x[mo] - mu) / sd
    return [outs_train] + outs_other, {"per_condition": True, **stats}


def windowize(
    x: np.ndarray, y: np.ndarray, window: int, stride: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows over each unit: ``(n, window, features)``."""
    xs, ys = [], []
    for unit in np.unique(x[:, 0]):
        m = np.where(x[:, 0] == unit)[0]
        feats = x[m, 4:]
        targ = y[m]
        for i in range(0, len(m) - window + 1, stride):
            xs.append(feats[i : i + window])
            ys.append(targ[i + window - 1])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def last_window(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """One window per unit (the tail), for test-set scoring."""
    xs, units = [], []
    for unit in np.unique(x[:, 0]):
        m = np.where(x[:, 0] == unit)[0]
        feats = x[m, 4:]
        if len(feats) < window:  # left-pad short test trajectories
            pad = np.repeat(feats[:1], window - len(feats), axis=0)
            feats = np.vstack([pad, feats])
        xs.append(feats[-window:])
        units.append(unit)
    return np.asarray(xs, dtype=np.float32), np.asarray(units)


# --------------------------------------------------------------------------- #
# public loader
# --------------------------------------------------------------------------- #
def load_subset(
    subset: str = "FD001",
    window: int = 40,
    data_dir: str | os.PathLike | None = None,
    allow_synthetic: bool = True,
    per_condition: bool | None = None,
    verbose: bool = True,
    seed: int = 7,
    val_split: float = 0.15,
) -> CMAPSSData:
    """Load, clean, normalise and window one C-MAPSS subset."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}")

    source, dest = ensure_files(subset, data_dir, verbose=verbose)
    if source == "missing":
        if not allow_synthetic:
            raise FileNotFoundError(
                f"No C-MAPSS files for {subset} and synthetic fallback is disabled."
            )
        if verbose:
            print("[cmapss] WARNING: using SYNTHETIC data — results are not C-MAPSS.")
        blob = synthetic_subset(subset, seed=seed)
        source = "SYNTHETIC"
    else:
        blob = {
            "train": read_txt(dest / f"train_{subset}.txt"),
            "test": read_txt(dest / f"test_{subset}.txt"),
            "rul": read_rul(dest / f"RUL_{subset}.txt"),
        }

    train_raw = blob["train"]
    test_raw = blob["test"]
    gt_rul = blob["rul"]

    y_train_all = add_rul(train_raw)

    # keep the informative sensors + operating settings
    keep = ["unit", "cycle"] + OP_COLS + USED_SENSORS
    idx = [COLUMNS.index(c) for c in keep]
    train = train_raw[:, idx]
    test = test_raw[:, idx]

    # optional per-condition normalisation (FD002/FD004 have 6 conditions)
    if per_condition is None:
        per_condition = subset in MULTI_CONDITION
    train_labels = test_labels = None
    if per_condition:
        ops = np.vstack([train[:, 2:5], test[:, 2:5]]).astype(np.float64)
        labels = _kmeans_small(ops, k=6, seed=seed)
        train_labels, test_labels = labels[: len(train)], labels[len(train):]

    # features (skip unit/cycle/op) — normalise using train statistics only
    scaled, stats = _standardise(
        train[:, 5:].astype(np.float64),
        [test[:, 5:].astype(np.float64)],
        train_labels,
        [test_labels],
    )
    train = train.astype(np.float32)
    test = test.astype(np.float32)
    train[:, 5:] = scaled[0]
    test[:, 5:] = scaled[1]

    x_train, y_train = windowize(train, y_train_all, window, stride=1)
    x_test, test_units = last_window(test, window)

    # shuffle training windows (they come ordered by unit/cycle)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_train))
    x_train, y_train = x_train[perm], y_train[perm]

    n_val = int(len(x_train) * val_split)
    return CMAPSSData(
        subset=subset,
        source=source,
        x_train=x_train[n_val:],
        y_train=y_train[n_val:],
        x_test=x_test,
        y_test=gt_rul.astype(np.float32),
        test_units=test_units,
        feature_names=USED_SENSORS,
        meta={
            "source": source,
            "window": window,
            "norm_stats": stats,
            "per_condition": bool(per_condition),
            "rul_cap": RUL_CAP,
            "val_arrays": {"x": x_train[:n_val], "y": y_train[:n_val]},
            "n_units_train": int(np.unique(train_raw[:, 0]).size),
            "synthetic": source == "SYNTHETIC",
        },
    )


def load_all(
    window: int = 40, data_dir: str | os.PathLike | None = None, verbose: bool = False
) -> dict[str, CMAPSSData]:
    """Load FD001..FD004 (used for the cross-domain transfer experiment)."""
    return {
        s: load_subset(s, window=window, data_dir=data_dir, verbose=verbose)
        for s in SUBSETS
    }
