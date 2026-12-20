#!/usr/bin/env python
"""Train the RUL model on NASA C-MAPSS from the command line.

Examples
--------
    python scripts/train_cmapss.py --quick
    python scripts/train_cmapss.py --preset modelscope-cpu-8x32 --subset FD001 --epochs 20
    python scripts/train_cmapss.py --preset t4 --size large --subset FD004

It prints the metrics that matter (RMSE, MAE, NASA score), the data source that was
actually used, and writes a checkpoint under `artifacts/`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notebooky import cmapss, models, presets, train  # noqa: E402
from notebooky.utils import save_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="FD001", choices=list(cmapss.SUBSETS))
    ap.add_argument("--preset", default=None,
                    help="t4 | modelscope-cpu-8x32 | modelscope-gpu-24g | "
                         "modelscope-gpu-80g | cpu-tiny")
    ap.add_argument("--size", default=None, help="tiny | base | large | xl | xxl")
    ap.add_argument("--arch", default="transformer", choices=["transformer", "gru"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny model, 2 epochs")
    ap.add_argument("--out", default="artifacts/cmapss")
    args = ap.parse_args()

    cfg = presets.pick(override=args.preset, quick=args.quick)
    presets.configure_torch(cfg)
    print(f"preset: {cfg.name}  device={cfg.device}  size={cfg.model_size}")

    data = cmapss.load_subset(
        args.subset,
        window=args.window or cfg.window,
        verbose=True,
    )
    data.describe()

    size = args.size or cfg.model_size
    model, info = models.build_rul_model(
        data.n_features, size=size, arch=args.arch, rul_max=cmapss.RUL_CAP
    )
    print(f"model: {args.arch}/{size} — {info['params']:,} parameters")

    tcfg = train.TrainConfig(
        epochs=args.epochs or (2 if args.quick else cfg.epochs),
        batch_size=args.batch_size or cfg.batch_size,
        lr=args.lr or cfg.lr,
        amp=cfg.amp,
        grad_accum=cfg.grad_accum,
        num_workers=cfg.num_workers,
        patience=max(3, cfg.patience),
        device=cfg.device,
    )
    result = train.train_rul(model, data, tcfg, verbose=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = train.save_checkpoint(
        out / f"rul_{args.subset}_{size}.pt", model,
        {"subset": args.subset, "size": size, "arch": args.arch,
         "params": info["params"], "source": data.source},
        data.meta["norm_stats"],
    )
    report = {k: v for k, v in result.items()
              if k not in ("predictions", "targets", "units", "history")}
    save_json(out / f"report_{args.subset}_{size}.json",
              {**report, "checkpoint": ckpt, "preset": cfg.name})
    print(f"\ncheckpoint: {ckpt}")
    print(f"report:     {out / f'report_{args.subset}_{size}.json'}")

    if data.source == "SYNTHETIC":
        print("\n!! SYNTHETIC DATA — these metrics are not comparable to the "
              "C-MAPSS literature. Download the real files (see README).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
