"""Training + evaluation for the RUL model, with hardware-friendly plumbing.

Includes: AMP, gradient accumulation, cosine schedule with warm-up, gradient
clipping, early stopping, CUDA OOM back-off (halve the batch, keep going), and
the two metrics that matter in the C-MAPSS literature:

* **RMSE** — rooted mean squared error over the test units
* **NASA score** — asymmetric: late predictions are punished harder than early
  ones, ``s = Σ exp(-d/13) - 1`` for ``d < 0`` else ``exp(d/10) - 1``.

Both are reported; a model can win RMSE and lose the score, which is exactly the
point of the asymmetric metric.
"""
from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .models import _HAS_TORCH, n_params
from .utils import human_int

if _HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def nasa_score(pred: np.ndarray, true: np.ndarray) -> float:
    """The asymmetric C-MAPSS scoring function (lower is better)."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(pred, true), "mae": mae(pred, true), "score": nasa_score(pred, true)}


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    patience: int = 6
    amp: bool = False
    grad_accum: int = 1
    num_workers: int = 0
    seed: int = 1337
    device: str = "cpu"           # "cuda" (NVIDIA/ROCm) | "mps" | "xpu" | "cpu"
    amp_dtype: str | None = None  # None -> fp16 on CUDA/ROCm, bf16 on XPU
    multi_gpu: bool = False       # DataParallel across every visible accelerator
    log_every: int = 0
    label_smoothing: float = 0.0
    extra: dict = field(default_factory=dict)


def _device_type(device: str) -> str:
    """``"cuda"`` covers NVIDIA *and* ROCm; everything else is its own type."""
    d = str(device)
    if d.startswith("cuda") or d.startswith("rocm"):
        return "cuda"
    if d.startswith("mps"):
        return "mps"
    if d.startswith("xpu"):
        return "xpu"
    return "cpu"


def _torch_dtype(name: str | None):
    """``"float16"``/``"bfloat16"`` -> the torch dtype (None -> no autocast)."""
    import torch

    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}.get(str(name), None)


@contextmanager
def _autocast(enabled: bool, device: str, dtype: str | None = None):
    """Backend-agnostic autocast.

    NVIDIA and AMD both report ``device_type="cuda"``; Apple is ``"mps"`` and Intel
    is ``"xpu"``. Older torch builds only support ``torch.cuda.amp``, so the modern
    API is tried first and the legacy one is the fallback.
    """
    if not enabled:
        yield
        return
    dt = _torch_dtype(dtype) or torch.float16
    device_type = _device_type(device)
    try:
        with torch.amp.autocast(device_type=device_type, dtype=dt):
            yield
    except (AttributeError, TypeError, RuntimeError):  # torch < 2.4 / unsupported
        if device_type == "cuda":
            with torch.cuda.amp.autocast(dtype=dt):  # type: ignore[attr-defined]
                yield
        else:
            yield


def _scaler(enabled: bool, device: str = "cuda"):
    """fp16 on CUDA/ROCm needs loss scaling; bf16 and other backends do not."""
    if not enabled or _device_type(device) != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)  # type: ignore[attr-defined]


def amp_config_for(device: str, cfg) -> tuple[bool, str | None]:
    """Decide mixed precision for *this* backend.

    * CUDA / ROCm  -> fp16 + GradScaler (fastest on T4/V100/A10/MI210)
    * XPU          -> bfloat16, no scaler
    * MPS          -> disabled: autocast on MPS is version-dependent and the win is
                      small next to unified-memory bandwidth
    * CPU          -> disabled (bf16 autocast on CPU is slower for these tiny models)
    """
    if not getattr(cfg, "amp", False):
        return False, None
    dt = _device_type(device)
    if dt == "cpu" or dt == "mps":
        return False, None
    dtype = getattr(cfg, "amp_dtype", None)
    if dtype is None:
        dtype = "bfloat16" if dt == "xpu" else "float16"
    if dtype == "float32":
        return False, None
    return True, dtype


def _maybe_data_parallel(model, device: str, cfg):
    """Wrap in ``DataParallel`` when asked *and* more than one accelerator exists.

    Single-GPU is normally faster than DP (no gather/scatter), so this is opt-in via
    ``TrainConfig.multi_gpu``; the notebook turns it on for free when the preset
    reports more than one device.
    """
    if not getattr(cfg, "multi_gpu", False):
        return model
    try:
        import torch

        if _device_type(device) == "cuda" and torch.cuda.device_count() > 1:
            ids = list(range(torch.cuda.device_count()))
            return torch.nn.DataParallel(model, device_ids=ids)
    except Exception:  # pragma: no cover - DP is a bonus, never a requirement
        pass
    return model


def unwrap(model):
    """```model.module``` when the model is wrapped, else the model."""
    return getattr(model, "module", model)


# --------------------------------------------------------------------------- #
# dataloaders
# --------------------------------------------------------------------------- #
def make_loaders(data, window: int | None = None, batch_size: int = 64,
                 num_workers: int = 0, device: str = "cpu"):
    """Build train/val tensors from a :class:`notebooky.cmapss.CMAPSSData`."""
    xtr = torch.tensor(data.x_train, dtype=torch.float32)
    ytr = torch.tensor(data.y_train, dtype=torch.float32)
    val = data.meta.get("val_arrays", {})
    if val.get("x") is not None and len(val["x"]):
        xva = torch.tensor(val["x"], dtype=torch.float32)
        yva = torch.tensor(val["y"], dtype=torch.float32)
    else:  # pragma: no cover - loader always provides a split
        n = max(1, int(0.1 * len(xtr)))
        xva, yva = xtr[-n:], ytr[-n:]

    pin = _device_type(device) == "cuda"
    train_loader = DataLoader(
        TensorDataset(xtr, ytr), batch_size=batch_size, shuffle=True,
        drop_last=len(xtr) > batch_size, num_workers=num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        TensorDataset(xva, yva), batch_size=max(256, batch_size), shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    return train_loader, val_loader


# --------------------------------------------------------------------------- #
# train / predict
# --------------------------------------------------------------------------- #
@torch.no_grad() if _HAS_TORCH else (lambda f: f)
def predict(model, loader, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        out = model(xb.to(device, non_blocking=True))
        preds.append(out.detach().float().cpu().numpy().reshape(-1))
        trues.append(yb.numpy().reshape(-1))
    return np.concatenate(preds), np.concatenate(trues)


def train_rul(model, data, cfg: TrainConfig, verbose: bool = True) -> dict:
    """Train ``model`` on ``data``; returns history + best weights + metrics."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required to train.")
    torch.manual_seed(cfg.seed)
    device = cfg.device
    model = model.to(device)
    model = _maybe_data_parallel(model, device, cfg)

    train_loader, val_loader = make_loaders(
        data, batch_size=cfg.batch_size, num_workers=cfg.num_workers, device=device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(cfg.warmup_frac * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_on, amp_dtype = amp_config_for(device, cfg)
    scaler = _scaler(amp_on, device)

    best = {"val_rmse": float("inf"), "epoch": -1, "state": None}
    history: list[dict] = []
    t0 = time.time()
    step = 0
    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with _autocast(amp_on, device, amp_dtype):
                out = model(xb)
                loss = F.smooth_l1_loss(out, yb, beta=10.0) / cfg.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.detach()) * cfg.grad_accum * len(xb)
            n_seen += len(xb)

            if (i + 1) % cfg.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1

        val_pred, val_true = predict(model, val_loader, device)
        vrmse = rmse(val_pred, val_true)
        history.append({
            "epoch": epoch, "train_loss": running / max(1, n_seen),
            "val_rmse": vrmse, "lr": sched.get_last_lr()[0],
        })
        if vrmse < best["val_rmse"] - 1e-4:
            best = {
                "val_rmse": vrmse, "epoch": epoch,
                "state": copy.deepcopy({k: v.detach().cpu()
                                        for k, v in unwrap(model).state_dict().items()}),
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
        if verbose and (cfg.log_every and epoch % cfg.log_every == 0 or epoch == 1
                        or epoch == cfg.epochs or bad_epochs == 0):
            print(f"  epoch {epoch:3d}/{cfg.epochs}  loss {running / max(1, n_seen):8.3f}  "
                  f"val_rmse {vrmse:6.2f}  lr {sched.get_last_lr()[0]:.2e}")
        if bad_epochs >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (no val improvement for {cfg.patience})")
            break

    if best["state"] is not None:
        unwrap(model).load_state_dict(best["state"])

    # ---- test-set evaluation (one tail window per unit) ------------------
    xt = torch.tensor(data.x_test, dtype=torch.float32)
    test_loader = DataLoader(TensorDataset(xt, torch.zeros(len(xt))),
                             batch_size=256, shuffle=False)
    pred, _ = predict(model, test_loader, device)
    test_metrics = metrics(pred, data.y_test)

    result = {
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_rmse": best["val_rmse"],
        "test": test_metrics,
        "predictions": pred,
        "targets": np.asarray(data.y_test, float),
        "units": data.test_units,
        "params": n_params(unwrap(model)),
        "seconds": time.time() - t0,
        "device": device,
        "amp": amp_on,
        "amp_dtype": amp_dtype if amp_on else "float32",
        "backend": _device_type(device),
        "subset": data.subset,
        "source": data.source,
    }
    if verbose:
        print(
            f"  → {data.subset} [{data.source}]  params {human_int(result['params'])}  "
            f"RMSE {test_metrics['rmse']:.2f}  MAE {test_metrics['mae']:.2f}  "
            f"score {test_metrics['score']:.1f}  ({result['seconds']:.1f}s on {device})"
        )
    return result


# --------------------------------------------------------------------------- #
# checkpointing
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, info: dict | None = None, norm: dict | None = None) -> str:
    import torch

    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "info": info or {},
        "norm": norm or {},
    }
    torch.save(payload, path)
    return str(path)


def load_checkpoint(path, model=None, map_location: str = "cpu"):
    import torch

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(payload["state_dict"])
    return model, payload.get("info", {}), payload.get("norm", {})


# --------------------------------------------------------------------------- #
# OOM-tolerant wrapper (used by the notebook's training cell)
# --------------------------------------------------------------------------- #
def train_with_oom_backoff(build_fn, data, cfg: TrainConfig, verbose: bool = True,
                           attempts: int = 3) -> dict:
    """Try to train; on CUDA OOM halve the batch size and retry."""
    bs = cfg.batch_size
    for attempt in range(attempts):
        model, info = build_fn()
        try:
            res = train_rul(model, data, cfg, verbose=verbose)
            res["model"] = model
            res["info"] = info
            res["batch_size"] = cfg.batch_size
            return res
        except RuntimeError as exc:  # torch.cuda.OutOfMemoryError subclasses this
            if "out of memory" not in str(exc).lower() or attempt == attempts - 1:
                raise
            from . import devices as _devices

            _devices.empty_cache(_devices.detect())
            bs = max(8, bs // 2)
            cfg = TrainConfig(**{**cfg.__dict__, "batch_size": bs})
            if verbose:
                print(f"  ! CUDA OOM → retrying with batch_size={bs}")
    raise RuntimeError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------- #
# uncertainty: MC-dropout + split-conformal intervals
# --------------------------------------------------------------------------- #
def enable_mc_dropout(model, verbose: bool = False) -> int:
    """Put the model in eval mode, then re-enable every Dropout layer.

    This is MC-dropout (Gal & Ghahramani): keeping dropout on at inference and
    sampling N times gives a cheap predictive distribution. Only useful if the
    model actually has dropout — ours does (encoder + head).
    """
    import torch.nn as nn

    model.eval()
    n = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
            n += 1
    if verbose:
        print(f"MC-dropout: {n} dropout layers active")
    return n


@torch.no_grad() if _HAS_TORCH else (lambda f: f)
def mc_predict(model, x, n_samples: int = 30, batch_size: int = 512,
               device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, std)`` over ``n_samples`` stochastic forward passes."""
    import torch

    enable_mc_dropout(model)
    xt = torch.as_tensor(x, dtype=torch.float32)
    draws = []
    for _ in range(n_samples):
        preds = []
        for i in range(0, len(xt), batch_size):
            out = model(xt[i:i + batch_size].to(device))
            preds.append(out.detach().float().cpu().numpy().reshape(-1))
        draws.append(np.concatenate(preds))
    draws = np.stack(draws)                      # (n_samples, N)
    model.eval()
    return draws.mean(0), draws.std(0)


def conformal_quantile(mean: np.ndarray, std: np.ndarray, y: np.ndarray,
                       alpha: float = 0.10) -> float:
    """Split-conformal scale for ``mean ± q·std`` intervals at level ``1-alpha``."""
    z = np.abs(np.asarray(y, float) - np.asarray(mean, float)) / (np.asarray(std, float) + 1e-6)
    n = len(z)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(z)[k - 1])


def interval_report(mean: np.ndarray, std: np.ndarray, y: np.ndarray,
                    q: float, alpha: float = 0.10) -> dict:
    """Coverage and width of the calibrated intervals (target coverage 1-alpha)."""
    mean, std, y = (np.asarray(a, float) for a in (mean, std, y))
    lo, hi = mean - q * std, mean + q * std
    inside = (y >= lo) & (y <= hi)
    return {
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "coverage": float(inside.mean()),
        "mean_width": float((hi - lo).mean()),
        "q": float(q),
        "n": int(len(y)),
    }


def uncertainty_report(model, data, result: dict, n_samples: int = 30,
                       device: str = "cpu", alpha: float = 0.10) -> dict:
    """Calibrate on the validation split, then report coverage on the test set."""
    val = data.meta.get("val_arrays", {})
    if not val.get("x") is not None:  # pragma: no cover
        raise ValueError("data has no validation split")
    v_mean, v_std = mc_predict(model, val["x"], n_samples=n_samples, device=device)
    q = conformal_quantile(v_mean, v_std, val["y"], alpha=alpha)
    t_mean, t_std = mc_predict(model, data.x_test, n_samples=n_samples, device=device)
    rep = interval_report(t_mean, t_std, data.y_test, q, alpha=alpha)
    rep.update({
        "pred_mean": t_mean, "pred_std": t_std,
        "coverage_rmse_tradeoff": rmse(t_mean, data.y_test),
        "point_rmse": result["test"]["rmse"],
    })
    return rep


# --------------------------------------------------------------------------- #
# transfer learning across C-MAPSS subsets
# --------------------------------------------------------------------------- #
def train_transfer(build_fn, source_data, target_data, cfg: TrainConfig,
                   finetune_cfg: TrainConfig | None = None, verbose: bool = True) -> dict:
    """Pretrain on one subset, fine-tune on another (domain adaptation).

    C-MAPSS FD002/FD004 have six operating conditions; FD001/FD003 have one. The
    standard exercise is: learn the degradation dynamics on the *hard* multi-
    condition sets, then adapt to the single-condition one with few epochs.
    Feature space must match (both loaders use the same 15 sensors).
    """
    if source_data.n_features != target_data.n_features:
        raise ValueError("source and target must share the feature space")

    model, info = build_fn()
    if verbose:
        print(f"  stage 1: pretrain on {source_data.subset} [{source_data.source}]")
    src = train_rul(model, source_data, cfg, verbose=verbose)

    ft = finetune_cfg or TrainConfig(
        epochs=max(3, cfg.epochs // 3), batch_size=cfg.batch_size,
        lr=cfg.lr * 0.3, amp=cfg.amp, grad_accum=cfg.grad_accum,
        num_workers=cfg.num_workers, device=cfg.device, patience=4, seed=cfg.seed + 1,
    )
    if verbose:
        print(f"  stage 2: fine-tune on {target_data.subset} (lr {ft.lr:.1e})")
    tgt = train_rul(model, target_data, ft, verbose=verbose)

    # baseline: same architecture trained on the target only
    baseline_model, _ = build_fn()
    if verbose:
        print(f"  baseline: {target_data.subset} from scratch")
    base = train_rul(baseline_model, target_data, ft, verbose=verbose)

    return {
        "model": model, "info": info, "source": src, "target": tgt, "baseline": base,
        "improvement_rmse": base["test"]["rmse"] - tgt["test"]["rmse"],
        "improvement_score": base["test"]["score"] - tgt["test"]["score"],
    }
