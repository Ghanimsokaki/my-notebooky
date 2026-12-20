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
    agent, cmapss, design, devices, engine, geometry, models, presets, train, warp,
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
    print("\n[1/10] hardware + presets")
    cfg = presets.pick(quick=True)
    presets.configure_torch(cfg)
    check("preset selected", lambda: cfg, lambda c: f"{c.name} on {c.device}")

    print("\n[2/10] device layer (any backend)")
    dev = check("device detect", lambda: devices.detect(),
                lambda d: f"{d.label}, amp={d.amp_dtype}")
    from dataclasses import replace as _replace

    for backend, dtype in (("cuda", "float16"), ("rocm", "float16"),
                           ("mps", "float32"), ("xpu", "bfloat16"), ("cpu", "float32")):
        probe = _replace(dev, backend=backend, device_type=backend, amp_dtype=dtype)
        check(f"  precision policy: {backend}",
              lambda p=probe: train.amp_config_for(
                  p.device_type, train.TrainConfig(amp=True, amp_dtype=p.amp_dtype)),
              lambda od, b=backend: f"autocast={od[0]} dtype={od[1]} "
                                    f"scaler={devices.needs_scaler(od[1], b)}")
    check("preset for this box", lambda: presets.pick(), lambda p: f"{p.name} on {p.device}")
    check("forced preset retargets", lambda: presets.pick(override="modelscope-gpu-80g", quick=True),
          lambda p: f"{p.name} -> {p.device}/{p.backend}, amp={p.amp}")

    print("\n[3/10] rocket engine physics")
    for name, spec in {
        "Merlin class": engine.EngineSpec(propellant="kerolox", thrust_kN=914,
                                          pc_MPa=9.7, eps=16),
        "Raptor class": engine.EngineSpec(propellant="methalox", thrust_kN=2250,
                                          pc_MPa=30, eps=40),
    }.items():
        check(f"{name} Isp", lambda s=spec: engine.simulate_engine(s),
              lambda r: f"{r['isp_vac_s']:.0f} s vac, {r['mass_kg']:.0f} kg dry")

    print("\n[4/10] 3D geometry")
    spec = engine.EngineSpec(propellant="methalox", thrust_kN=250, pc_MPa=8, eps=25)
    em = check("engine mesh", lambda: geometry.engine_mesh(spec, n_theta=40, n_profile=80),
               lambda m: f"{m['stats']['n_triangles']:,} triangles, watertight shell")
    veh = geometry.VehicleSpec(engine=spec)
    check("vehicle static margin", lambda: geometry.barrowman(veh),
          lambda st: f"{st['static_margin_calibers']:+.2f} calibers")
    tmp = Path("artifacts/smoke")
    check("stl written", lambda: Path(geometry.write_stl(
        tmp / "engine.stl", em["verts"], em["tris"])).stat().st_size // 1024)

    print("\n[5/10] C-MAPSS + RUL model")
    data = check("dataset", lambda: cmapss.load_subset("FD001", window=30, verbose=False),
                 lambda d: f"{d.x_train.shape} [{d.source}]")
    model, info = check("model build", lambda: models.build_rul_model(data.n_features, size="tiny"),
                        lambda mi: f"{mi[1]['params']:,} parameters")
    res = check("RUL training (1 epoch)",
                lambda: train.train_rul(model, data,
                                        train.TrainConfig(epochs=1, batch_size=256,
                                                          device="cpu"), verbose=False),
                lambda r: f"test RMSE {r['test']['rmse']:.1f} cycles")

    print("\n[6/10] Noyron-style design loop")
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

    print("\n[7/10] uncertainty + transfer learning")
    u = check("conformal interval report",
              lambda: train.uncertainty_report(model, data, res, n_samples=4,
                                               device="cpu", alpha=0.10),
              lambda r: f"coverage {r['coverage']:.0%} vs {r['target_coverage']:.0%} target, "
                        f"width {r['mean_width']:.0f} cycles")
    model.eval()                               # leave MC-dropout mode behind

    def _transfer():
        src = cmapss.load_subset("FD002", window=20, verbose=False)
        tgt = cmapss.load_subset("FD001", window=20, verbose=False)
        cfg1 = train.TrainConfig(epochs=1, batch_size=256, lr=2e-3, device="cpu", patience=1)
        return src, tgt, train.train_transfer(
            lambda: models.build_rul_model(tgt.n_features, size="tiny"), src, tgt, cfg1,
            verbose=False)

    tr = check("FD002 -> FD001 transfer", _transfer,
               lambda o: f"RMSE {o[2]['target']['test']['rmse']:.1f} vs "
                         f"{o[2]['baseline']['test']['rmse']:.1f} from scratch")

    print("\n[8/10] ensemble + generative design")
    tds = check("dataset for the ensemble",
                lambda: design.build_design_dataset(n=300, seed=2, verbose=False),
                lambda d: f"{d.meta['feasible_fraction']:.0%} feasible")
    ens = check("deep ensemble (2 members)",
                lambda: design.EnsembleSurrogate(
                    [design.train_surrogate(tds, epochs=3, verbose=False) for _ in range(2)]),
                lambda e: f"{e.n_params():,} parameters")
    seeds = [sp for sp, rs in zip(tds.specs, tds.results) if rs["feasible"]][:8]
    gen = check("generative design (gradient ascent)",
                lambda: design.generative_design(target_thrust_kN=250, propellant="methalox",
                                                 model=ens, steps=40, n_restarts=1, batch=32,
                                                 seeds=seeds, verbose=False),
                lambda g: f"{g['n_feasible']}/{g['n_generated']} feasible, "
                          f"best Isp {g['best_result']['isp_vac_s']:.0f} s")
    check("feasibility classifier",
          lambda: design.train_feasibility_classifier(tds.x,
                                                      design.feasibility_labels(tds.results),
                                                      epochs=60),
          lambda c: f"acc {c['train_accuracy']:.0%} at {c['base_rate']:.1%} base rate")

    print("\n[9/10] aerospike + warp budget")
    asp = check("aerospike contour",
                lambda: geometry.aerospike_contour(
                    engine.EngineSpec(propellant="methalox", thrust_kN=250, pc_MPa=8, eps=25)),
                lambda a: f"plug {a['length']:.2f} m = "
                          f"{100*a['length']/a['sim']['l_nozzle_m']:.0f}% of the bell, "
                          f"cut at eps {a['eps_at_truncation']:.0f}")
    check("aerospike mesh export",
          lambda: geometry.export_aerospike(
              engine.EngineSpec(propellant="methalox", thrust_kN=250, pc_MPa=8, eps=25),
              Path("artifacts/smoke")),
          lambda e: f"{e['stats']['n_triangles']:,} triangles")
    check("warp shape study",
          lambda: warp.shape_comparison(warp.C, 100.0, 1.0),
          lambda rows: f"{rows[0]['solar_masses']:+.2f} vs {rows[1]['solar_masses']:+.2f} "
                       f"Msun for the same bubble")
    check("warp mass budget",
          lambda: warp.budget_analysis(1.898e27, R=100.0),
          lambda b: f"a Jupiter buys {b['v_max_over_c']:.3f} c")

    check("1c / 100 m negative mass",
          lambda: warp.total_energy(warp.C, 100.0, warp.sigma_from_wall(1.0)),
          lambda n: f"{n['mass_solar']:+.2f} solar masses")
    check("QI wall bound", lambda: warp.quantum_bound_wall(warp.C),
          lambda w: f"{w:.2e} m")

    print("\n[10/10] agent tools")
    a = agent.Agent(quick=True, verbose=False)
    a.surrogate = sur
    if u is not None:
        a.attach_uncertainty(u)
    check("agent routed a turn",
          lambda: a.chat("warp at 0.5c with a 100 m radius"),
          lambda o: f"tool={o['tool']}")
    check("agent routed an audit",
          lambda: a.chat("audit my 400 kN methalox engine at 20 MPa"),
          lambda o: f"tool={o['tool']}, "
                    f"{'repairs proposed' if 'Repairs applied' in o['reply'] else 'no repair'}")
    check("agent explains its uncertainty",
          lambda: a.chat("how sure are you about the RUL prediction?"),
          lambda o: f"tool={o['tool']}")
    check("agent plans + carries state",
          lambda: a.chat("design a 90 kN methalox engine then audit it"),
          lambda o: f"tool={o['tool']}, {len(o.get('steps', []))} steps")
    check("self-check runs", lambda: a.self_check("design_engine", {},
                                                  agent.ToolResult("x", [], {"final": {
                                                      "isp_vac_s": 600.0, "propellant": "methalox",
                                                      "t_wall_hot_K": 500, "t_wall_cold_K": 600}})),
          lambda n: f"{len(n)} flag(s)")

    print()
    if FAILED:
        print(f"FAILED: {FAILED}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
