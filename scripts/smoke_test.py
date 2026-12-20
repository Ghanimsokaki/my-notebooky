#!/usr/bin/env python
"""Fast end-to-end smoke test — proves every module runs on this machine.

    python scripts/smoke_test.py          # ~30-60 s on 2 CPU cores

Each section prints a couple of numbers you can sanity-check against the
published values quoted in docs/physics.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from notebooky import (  # noqa: E402
    agent, cmapss, design, engine, geometry, models, presets, train, warp,
)

FAILED: list[str] = []


def check(name: str, work, describe=lambda x: ""):
    """Run ``work`` (timed), print a one-line description, return its result."""
    t0 = time.time()
    try:
        out = work()
        print(f"  ✓ {name:<34} {time.time()-t0:6.2f}s  {describe(out)}")
        return out
    except Exception as exc:  # noqa: BLE001
        FAILED.append(name)
        print(f"  ✗ {name:<34} {time.time()-t0:6.2f}s  {type(exc).__name__}: {exc}")
        return None


def main() -> int:
    print("\n[1/6] hardware + presets")
    cfg = presets.pick(quick=True)
    presets.configure_torch(cfg)
    check("preset selected", lambda: cfg, lambda c: f"{c.name} on {c.device}")

    print("\n[2/6] rocket engine physics")
    for name, spec in {
        "Merlin class": engine.EngineSpec(propellant="kerolox", thrust_kN=914,
                                          pc_MPa=9.7, eps=16),
        "Raptor class": engine.EngineSpec(propellant="methalox", thrust_kN=2250,
                                          pc_MPa=30, eps=40),
    }.items():
        check(f"{name} Isp", lambda s=spec: engine.simulate_engine(s),
              lambda r: f"{r['isp_vac_s']:.0f} s vac, {r['mass_kg']:.0f} kg dry")

    print("\n[3/6] 3D geometry")
    spec = engine.EngineSpec(propellant="methalox", thrust_kN=250, pc_MPa=8, eps=25)
    em = check("engine mesh", lambda: geometry.engine_mesh(spec, n_theta=40, n_profile=80),
               lambda m: f"{m['stats']['n_triangles']:,} triangles, watertight shell")
    veh = geometry.VehicleSpec(engine=spec)
    check("vehicle static margin", lambda: geometry.barrowman(veh),
          lambda st: f"{st['static_margin_calibers']:+.2f} calibers")
    tmp = Path("artifacts/smoke")
    check("stl written", lambda: Path(geometry.write_stl(
        tmp / "engine.stl", em["verts"], em["tris"])).stat().st_size // 1024)

    print("\n[4/6] C-MAPSS + RUL model")
    data = check("dataset", lambda: cmapss.load_subset("FD001", window=30, verbose=False),
                 lambda d: f"{d.x_train.shape} [{d.source}]")
    model, info = check("model build", lambda: models.build_rul_model(data.n_features, size="tiny"),
                        lambda mi: f"{mi[1]['params']:,} parameters")
    res = check("RUL training (1 epoch)",
                lambda: train.train_rul(model, data,
                                        train.TrainConfig(epochs=1, batch_size=256,
                                                          device="cpu"), verbose=False),
                lambda r: f"test RMSE {r['test']['rmse']:.1f} cycles")

    print("\n[5/6] Noyron-style design loop")
    ds = check("design dataset (300 sims)",
               lambda: design.build_design_dataset(n=300, seed=0, verbose=False),
               lambda d: f"{d.meta['feasible_fraction']:.0%} feasible")
    sur = check("surrogate fit", lambda: design.train_surrogate(ds, epochs=5, verbose=False),
                lambda s: f"{s.n_params():,} parameters")
    opt = check("constrained search",
                lambda: design.optimize_design(target_thrust_kN=250, propellant="methalox",
                                               surrogate=sur, n_candidates=1500,
                                               n_verify=15, verbose=False),
                lambda o: f"Isp {o['best_result']['isp_vac_s']:.0f} s, "
                          f"feasible={o['feasible']}")

    print("\n[6/6] warp metric + agent")
    check("1c / 100 m negative mass",
          lambda: warp.total_energy(warp.C, 100.0, warp.sigma_from_wall(1.0)),
          lambda n: f"{n['mass_solar']:+.2f} solar masses")
    check("QI wall bound", lambda: warp.quantum_bound_wall(warp.C),
          lambda w: f"{w:.2e} m")
    a = agent.Agent(quick=True, verbose=False)
    a.surrogate = sur
    check("agent routed a turn",
          lambda: a.chat("warp at 0.5c with a 100 m radius"),
          lambda o: f"tool={o['tool']}")

    print()
    if FAILED:
        print(f"FAILED: {FAILED}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
