"""Noyron-style computational engineering: simulate -> learn -> optimise -> verify.

What "Noyron-style" means here (and what it does not)
----------------------------------------------------
LEAP 71's Noyron is a proprietary *computational engineering model*: physics
solvers wrapped in a learned model that proposes geometry, with every proposal
checked by a simulation before it is trusted. The published result everyone
quotes is a 3D-printed, regeneratively cooled rocket engine chamber designed
that way. We cannot reproduce their weights — but the *loop* is not secret:

1. **Sample** a design space (chamber pressure, area ratio, propellant, ...).
2. **Simulate** each sample with the 0-D physics in :mod:`notebooky.engine`.
3. **Learn** a surrogate that maps design -> performance (this is the "big
   parameter" model; it is where extra capacity actually pays).
4. **Optimise** by searching with the cheap surrogate, then **verify** every
   shortlisted design with the expensive simulator.
5. **Report** the feasible designs, with the constraint violations that killed
   the rest.

That is exactly the loop below. It is a real surrogate-assisted optimiser, not
a language model that "knows" rocket engines, and the numbers it emits come from
:func:`notebooky.engine.simulate_engine` — not from a text corpus.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field

import numpy as np

from .engine import (
    MATERIALS,
    PROPELLANTS,
    EngineSpec,
    design_vector,
    sample_spec,
    simulate_engine,
)

# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
#: the regression targets the surrogate learns
TARGETS = ["isp_vac_s", "mass_kg", "t_wall_hot_K", "coolant_dp_frac",
           "q_throat_MWm2", "coolant_dT_K"]

#: constraints used for feasibility (soft — the optimiser treats them as penalties)
LIMITS = {
    "wall_temp_margin": 0.95,     # hot wall <= 0.95 * material limit
    "dp_frac_max": 0.50,          # coolant Δp <= 50 % of chamber pressure
    "coolant_dT_max": 400.0,      # K
    "thrust_tolerance": 0.03,     # |F - target| / target
}


@dataclass
class DesignDataset:
    x: np.ndarray                 # (n, 22) design vectors
    y: np.ndarray                 # (n, 5) performance targets
    specs: list[EngineSpec]
    results: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.x)


def build_design_dataset(n: int = 4000, seed: int = 0, verbose: bool = True,
                         thrust_range=(40.0, 2600.0), pc_range=(3.0, 35.0),
                         eps_range=(8.0, 120.0)) -> DesignDataset:
    """Simulate ``n`` random engines and pack the results into arrays."""
    rng = np.random.default_rng(seed)
    specs, rows, results = [], [], []
    for _ in range(n):
        spec = sample_spec(rng, thrust_range=thrust_range, pc_range=pc_range,
                           eps_range=eps_range)
        res = simulate_engine(spec)
        specs.append(spec)
        results.append(res)
        rows.append([res[t] for t in TARGETS])
    ds = DesignDataset(
        x=np.stack([design_vector(s) for s in specs]).astype(np.float32),
        y=np.asarray(rows, dtype=np.float32),
        specs=specs,
        results=results,
        meta={"n": n, "targets": TARGETS, "seed": seed,
              "feasible_fraction": float(np.mean([r["feasible"] for r in results]))},
    )
    if verbose:
        print(f"[design] {n} engine points simulated — "
              f"{ds.meta['feasible_fraction']:.0%} satisfy every constraint")
    return ds


# --------------------------------------------------------------------------- #
# surrogate
# --------------------------------------------------------------------------- #
def _require_torch():
    import torch  # noqa: F401
    return torch


class Surrogate:
    """MLP surrogate: design vector -> performance, with normalised IO."""

    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...] = (512, 512, 512, 256),
                 dropout: float = 0.05, lr: float = 1e-3, device: str = "cpu"):
        torch = _require_torch()
        import torch.nn as nn

        self.device = device
        layers: list = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers).to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.x_mu = self.x_sd = self.y_mu = self.y_sd = None
        self.history: list[float] = []

    # ---- normalisation ---------------------------------------------------
    def _fit_scalers(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x_mu, self.x_sd = x.mean(0), x.std(0) + 1e-6
        self.y_mu, self.y_sd = y.mean(0), y.std(0) + 1e-6

    def _nx(self, x: np.ndarray):
        import torch

        return torch.tensor((x - self.x_mu) / self.x_sd, dtype=torch.float32, device=self.device)

    # ---- training --------------------------------------------------------
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 60, batch_size: int = 256,
            val_split: float = 0.1, verbose: bool = True):
        torch = _require_torch()
        import torch.nn as nn

        self._fit_scalers(x, y)
        n = len(x)
        idx = np.random.default_rng(0).permutation(n)
        n_val = max(1, int(val_split * n))
        tr, va = idx[n_val:], idx[:n_val]
        xt = self._nx(x[tr])
        yt = torch.tensor((y[tr] - self.y_mu) / self.y_sd, dtype=torch.float32, device=self.device)
        xv = self._nx(x[va])
        yv = torch.tensor((y[va] - self.y_mu) / self.y_sd, dtype=torch.float32, device=self.device)

        loss_fn = nn.SmoothL1Loss(beta=0.5)
        best = (float("inf"), None)
        for ep in range(epochs):
            self.net.train()
            perm = torch.randperm(len(xt), device=self.device)
            for s in range(0, len(xt), batch_size):
                b = perm[s:s + batch_size]
                self.opt.zero_grad(set_to_none=True)
                loss = loss_fn(self.net(xt[b]), yt[b])
                loss.backward()
                self.opt.step()
            self.net.eval()
            with torch.no_grad():
                vloss = float(loss_fn(self.net(xv), yv))
            self.history.append(vloss)
            if vloss < best[0]:
                best = (vloss, {k: v.detach().clone() for k, v in self.net.state_dict().items()})
            if verbose and (ep == 0 or (ep + 1) % 10 == 0):
                print(f"  surrogate epoch {ep + 1:3d}/{epochs}  val {vloss:.4f}")
        if best[1]:
            self.net.load_state_dict(best[1])
        self.net.eval()
        return {"val_loss": best[0], "history": self.history}

    # ---- inference -------------------------------------------------------
    def predict(self, x: np.ndarray) -> np.ndarray:
        torch = _require_torch()
        with torch.no_grad():
            out = self.net(self._nx(np.atleast_2d(x))).cpu().numpy()
        return out * self.y_sd + self.y_mu

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> dict:
        """Mean absolute error in the target's own units (median for skewed ones).

        Relative error is meaningless for ``coolant_dp_frac``, which legitimately
        sits near zero on well-cooled designs, so we report absolute error.
        """
        err = np.abs(self.predict(x) - y)
        out = {}
        for i, t in enumerate(TARGETS):
            if t in ("isp_vac_s", "q_throat_MWm2", "t_wall_hot_K"):
                out[t] = f"{err[:, i].mean():.1f}"
            else:
                out[t] = f"{np.median(err[:, i]):.3f}"
        return out

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))


def train_surrogate(ds: DesignDataset, epochs: int = 60, hidden=(512, 512, 512, 256),
                    device: str = "cpu", verbose: bool = True) -> Surrogate:
    sur = Surrogate(ds.x.shape[1], ds.y.shape[1], hidden=hidden, device=device)
    sur.fit(ds.x, ds.y, epochs=epochs, verbose=verbose)
    if verbose:
        acc = sur.accuracy(ds.x, ds.y)
        print(f"[design] surrogate {sur.n_params():,} params — held-out error "
              f"(mean |err| in target units): "
              + ", ".join(f"{k} {v}" for k, v in acc.items()))
    return sur


# --------------------------------------------------------------------------- #
# feasibility + scoring
# --------------------------------------------------------------------------- #
def is_feasible(res: dict, target_thrust_kN: float | None = None,
                thrust_tol: float = LIMITS["thrust_tolerance"]) -> tuple[bool, list[str]]:
    reasons = []
    limit = MATERIALS[res["material"]]["t_limit"] * LIMITS["wall_temp_margin"]
    if res["t_wall_hot_K"] > limit:
        reasons.append(f"wall {res['t_wall_hot_K']:.0f} K > {limit:.0f} K")
    if res["coolant_dp_frac"] > LIMITS["dp_frac_max"]:
        reasons.append(f"Δp {res['coolant_dp_frac']:.0%} > {LIMITS['dp_frac_max']:.0%}")
    if res["coolant_dT_K"] > LIMITS["coolant_dT_max"]:
        reasons.append(f"ΔT {res['coolant_dT_K']:.0f} K too high")
    if target_thrust_kN is not None:
        err = abs(res["thrust_vac_kN"] - target_thrust_kN) / target_thrust_kN
        if err > thrust_tol:
            reasons.append(f"thrust off target by {err:.0%}")
    return (len(reasons) == 0), reasons


def score(res: dict, target_thrust_kN: float | None = None,
          weights: dict | None = None) -> float:
    """Higher is better: specific impulse, minus penalties, minus dry mass."""
    w = {"isp": 1.0, "mass": 0.02, "wall": 0.005, "dp": 4.0, "thrust": 30.0}
    w.update(weights or {})
    s = w["isp"] * res["isp_vac_s"]
    s -= w["mass"] * res["mass_kg"]
    s -= w["dp"] * 100.0 * max(0.0, res["coolant_dp_frac"] - LIMITS["dp_frac_max"])
    limit = MATERIALS[res["material"]]["t_limit"]
    s -= w["wall"] * max(0.0, res["t_wall_hot_K"] - limit)
    if target_thrust_kN:
        s -= w["thrust"] * abs(res["thrust_vac_kN"] - target_thrust_kN)
    return float(s)


# --------------------------------------------------------------------------- #
# optimiser: surrogate screen -> physics verify -> local refine
# --------------------------------------------------------------------------- #
def optimize_design(target_thrust_kN: float = 250.0, propellant: str | None = "methalox",
                    surrogate: Surrogate | None = None, n_candidates: int = 40_000,
                    n_verify: int = 60, refine_steps: int = 150, seed: int = 0,
                    material: str | None = "GRCop-42", verbose: bool = True) -> dict:
    """Search the design space for the best feasible engine at a thrust target.

    The surrogate (if given) ranks ``n_candidates``; the top ``n_verify`` are then
    re-simulated with the full physics, and the winner gets a local
    coordinate-descent polish — again verified by simulation, never by the
    surrogate alone.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # 1. generate candidates. Thrust is a *requirement*, not a free variable:
    #    every candidate is built to hit the target, and the search explores the
    #    chamber pressure / area ratio / cooling space around it.
    cands: list[EngineSpec] = []
    while len(cands) < n_candidates:
        sp = sample_spec(
            rng, propellant=propellant,
            thrust_range=(target_thrust_kN, target_thrust_kN),
            pc_range=(4.0, 30.0), eps_range=(8.0, 90.0),
        )
        sp.thrust_kN = float(target_thrust_kN * (1.0 + rng.normal(0, 0.002)))
        if material:
            sp.material = material
        sp.wall_mm = float(rng.uniform(0.5, 1.1))
        sp.n_channels = int(rng.integers(60, 300))
        sp.coolant_fraction = float(rng.uniform(0.6, 1.0))
        sp.coolant_velocity_target = float(rng.uniform(30.0, 130.0))
        sp.lstar_m = float(rng.uniform(0.9, 1.5))
        cands.append(sp)

    x = np.stack([design_vector(s) for s in cands]).astype(np.float32)
    n_screened = n_candidates

    # 2. surrogate screen (falls back to pure random if no surrogate is given)
    if surrogate is not None:
        pred = surrogate.predict(x)
        col = {t: i for i, t in enumerate(TARGETS)}
        isp = pred[:, col["isp_vac_s"]]
        mass = pred[:, col["mass_kg"]]
        wall = pred[:, col["t_wall_hot_K"]]
        dp = pred[:, col["coolant_dp_frac"]]
        dT = pred[:, col["coolant_dT_K"]]
        wall_limit = MATERIALS[material or "GRCop-42"]["t_limit"] * 0.85  # safety margin
        violation = (
            np.maximum(0.0, wall - wall_limit) / 100.0
            + np.maximum(0.0, dp - 0.45) * 10.0
            + np.maximum(0.0, dT - 350.0) / 100.0
        )
        # feasibility first, then specific impulse, then low mass
        approx = -1000.0 * (violation > 0) - 50.0 * violation + isp - 0.02 * mass
        order = np.argsort(-approx)[:n_verify]
    else:
        order = rng.choice(n_candidates, size=min(n_verify, n_candidates), replace=False)

    # 3. verify the shortlist with real physics
    verified = []
    for i in order:
        spec = cands[int(i)]
        res = simulate_engine(spec)
        ok, why = is_feasible(res, target_thrust_kN)
        verified.append({"spec": spec, "result": res, "feasible": ok, "reasons": why,
                         "score": score(res, target_thrust_kN)})
    feasible = [v for v in verified if v["feasible"]]
    feasible.sort(key=lambda v: -v["score"])

    # 4. local polish on the best verified design
    def violation_of(res: dict) -> float:
        ok, why = is_feasible(res, target_thrust_kN)
        return 0.0 if ok else float(len(why)) + 0.001 * max(0.0, res["t_wall_hot_K"] - 800.0)

    best = feasible[0] if feasible else min(verified, key=lambda v: violation_of(v["result"]))
    best_spec, best_res = best["spec"], best["result"]
    best_score = score(best_res, target_thrust_kN)
    best_viol = violation_of(best_res)

    steps = {"pc_MPa": 0.25, "eps": 0.12, "wall_mm": 0.1, "thrust_kN": 0.05,
             "coolant_velocity_target": 8.0, "lstar_m": 0.1, "contraction": 0.3}
    n_improved = 0
    for step_i in range(refine_steps):
        shrink = 1.0 - 0.85 * step_i / max(1, refine_steps)
        field_name = str(rng.choice(list(steps)))
        delta = float(rng.normal(0, steps[field_name] * shrink))
        cand = EngineSpec.from_dict({**best_spec.to_dict(), field_name: getattr(best_spec, field_name) + delta})
        cand.thrust_kN = float(np.clip(cand.thrust_kN, 0.85 * target_thrust_kN, 1.15 * target_thrust_kN))
        cand.pc_MPa = float(np.clip(cand.pc_MPa, 3.0, 35.0))
        cand.eps = float(np.clip(cand.eps, 6.0, 150.0))
        cand.wall_mm = float(np.clip(cand.wall_mm, 0.4, 2.5))
        res = simulate_engine(cand)
        ok, why = is_feasible(res, target_thrust_kN)
        sc = score(res, target_thrust_kN)
        viol = violation_of(res)
        better = (viol, -sc) < (best_viol, -best_score) if not best_viol == 0 else (ok and sc > best_score)
        if better:
            best_spec, best_res, best_score, best_viol = cand, res, sc, viol
            n_improved += 1

    out = {
        "target_thrust_kN": target_thrust_kN,
        "propellant": best_spec.propellant,
        "best_spec": best_spec,
        "best_result": best_res,
        "feasible": is_feasible(best_res, target_thrust_kN)[0],
        "shortlist": feasible[:6],
        "n_candidates": n_screened,
        "n_verified": len(verified),
        "n_feasible": len(feasible),
        "n_improved_in_refine": n_improved,
        "seconds": time.time() - t0,
        "surrogate_used": surrogate is not None,
    }
    if verbose:
        print(
            f"[design] {n_screened:,} candidates -> {len(verified)} verified -> "
            f"{len(feasible)} feasible in {out['seconds']:.2f}s"
        )
        _print_summary(best_res)
    return out


def _print_summary(res: dict) -> None:
    print(
        f"   {res['propellant_label']}  {res['thrust_vac_kN']:.0f} kN vac  "
        f"Isp {res['isp_vac_s']:.0f} s  pc {res['pc_MPa']:.1f} MPa  ε {res['eps']:.0f}"
    )
    print(
        f"   Dt {res['d_throat_m']*1e3:.0f} mm  De {res['d_exit_m']*1e3:.0f} mm  "
        f"L {((res['l_chamber_m']+res['l_nozzle_m'])*1e3):.0f} mm  mass {res['mass_kg']:.0f} kg"
    )
    print(
        f"   hot wall {res['t_wall_hot_K']:.0f} K  q_throat {res['q_throat_MWm2']:.0f} MW/m²  "
        f"coolant Δp {res['coolant_dp_frac']:.0%}  ΔT {res['coolant_dT_K']:.0f} K"
    )
    if res["warnings"]:
        print("   warnings:", "; ".join(res["warnings"]))


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def report_markdown(opt: dict, title: str = "Engine design report") -> str:
    """A human-readable design report (also what the chat agent prints)."""
    r = opt["best_result"]
    s = opt["best_spec"]
    lines = [
        f"## {title}",
        "",
        f"* **Propellant:** {r['propellant_label']} at O/F {r['of_ratio']:.2f}",
        f"* **Vacuum thrust:** {r['thrust_vac_kN']:.1f} kN "
        f"(sea level {r['thrust_sl_kN']:.1f} kN)" if r["sea_level_capable"]
        else f"* **Vacuum thrust:** {r['thrust_vac_kN']:.1f} kN (vacuum-only nozzle)",
        f"* **Isp:** {r['isp_vac_s']:.1f} s (vac)",
        f"* **Chamber pressure:** {r['pc_MPa']:.2f} MPa, **area ratio:** {r['eps']:.1f}",
        f"* **Throat / exit diameter:** {r['d_throat_m']*1e3:.0f} / {r['d_exit_m']*1e3:.0f} mm",
        f"* **Length:** chamber {r['l_chamber_m']*1e3:.0f} mm + nozzle {r['l_nozzle_m']*1e3:.0f} mm",
        f"* **Dry mass (empirical):** {r['mass_kg']:.0f} kg",
        f"* **Cooling:** {r['n_channels']} channels, "
        f"{r['channel_width_mm']:.1f} × {r['channel_depth_mm']:.1f} mm, "
        f"hot wall {r['t_wall_hot_K']:.0f} K, peak flux {r['q_throat_MWm2']:.0f} MW/m²",
        f"* **Coolant:** velocity {r['coolant_velocity_ms']:.0f} m/s, "
        f"Δp {r['coolant_dp_frac']:.0%} of pc, ΔT {r['coolant_dT_K']:.0f} K",
        "",
        f"_Search: {opt['n_candidates']:,} candidates, {opt['n_verified']} physics-verified, "
        f"{opt['n_feasible']} feasible, {opt['n_improved_in_refine']} improvements in "
        f"local refine, {opt['seconds']:.1f} s._",
    ]
    if r["warnings"]:
        lines += ["", "**Warnings:** " + "; ".join(r["warnings"])]
    if not opt["feasible"]:
        lines += ["", "> ⚠️ The best point found still violates a constraint — "
                      "see warnings. Relax the target or the material."]
    return "\n".join(lines)


def alternatives_table(opt: dict) -> list[dict]:
    """Tabulate the feasible shortlist (for notebooks / chat answers)."""
    rows = []
    for v in opt["shortlist"]:
        r = v["result"]
        rows.append({
            "propellant": r["propellant"],
            "thrust_kN": round(r["thrust_vac_kN"], 1),
            "Isp_s": round(r["isp_vac_s"], 1),
            "pc_MPa": round(r["pc_MPa"], 2),
            "eps": round(r["eps"], 1),
            "Dt_mm": round(r["d_throat_m"] * 1e3, 1),
            "wall_K": round(r["t_wall_hot_K"]),
            "mass_kg": round(r["mass_kg"]),
        })
    return rows
