"""0-D rocket engine cycle + isentropic nozzle + regenerative-cooling estimate.

This is the "physics in the loop" half of the Noyron-style pipeline in
:mod:`notebooky.design`. It is deliberately small and inspectable: a lumped
combustion model, ideal (isentropic, calorically-perfect) nozzle flow, a Bartz
gas-side heat-transfer estimate, a 1-D wall conduction solve and a Dittus-Boelter
coolant side. Everything is SI.

What it gets right (order-of-magnitude, against published engines):

* Merlin 1D-class kerolox, ``pc`` 9.7 MPa, ``ε`` 16 → Isp_vac ≈ 305-315 s
* Raptor-class methalox, ``pc`` 30 MPa, ``ε`` 40  → Isp_vac ≈ 345-360 s
* RL10-class hydrolox, ``pc`` 4 MPa, ``ε`` 84     → Isp_vac ≈ 450-465 s

What it does **not** do: finite-rate chemistry, CEA equilibrium composition,
turbopump matching, transient start-up, 2-D/3-D CFD, structural stress, or
combustion instability. Treat the numbers as a design-space sketch, not a
flight-qualification analysis. See ``docs/physics.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
G0 = 9.80665                     # m/s²
R_UNIVERSAL = 8314.462618        # J/(kmol·K)

# --------------------------------------------------------------------------- #
# propellant table (representative CEA-like values at the design O/F)
# --------------------------------------------------------------------------- #
PROPELLANTS: dict[str, dict] = {
    "kerolox": dict(
        label="RP-1 / LOX", cstar=1800.0, gamma=1.14, mol_wt=23.3, tc=3670.0,
        of_opt=2.36, coolant="RP-1", rho_cool=810.0, cp_cool=2100.0,
        k_cool=0.13, mu_cool=4.0e-4, t_cool_in=290.0, eta_default=0.935,
    ),
    "methalox": dict(
        label="CH4 / LOX", cstar=1860.0, gamma=1.13, mol_wt=21.9, tc=3550.0,
        of_opt=3.50, coolant="CH4", rho_cool=420.0, cp_cool=3480.0,
        k_cool=0.19, mu_cool=1.2e-4, t_cool_in=115.0, eta_default=0.965,
    ),
    "hydrolox": dict(
        label="H2 / LOX", cstar=2400.0, gamma=1.20, mol_wt=10.0, tc=3500.0,
        of_opt=5.50, coolant="H2", rho_cool=71.0, cp_cool=14300.0,
        k_cool=0.19, mu_cool=9.0e-6, t_cool_in=30.0, eta_default=0.90,
    ),
}

#: liner / jacket materials: thermal conductivity [W/m/K], density [kg/m³],
#: allowable wall temperature [K]
MATERIALS: dict[str, dict] = {
    "GRCop-42": dict(k=320.0, rho=8900.0, t_limit=900.0),
    "CuCrZr": dict(k=320.0, rho=8890.0, t_limit=800.0),
    "Inconel-718": dict(k=11.4, rho=8190.0, t_limit=1100.0),
    "Haynes-282": dict(k=11.0, rho=8300.0, t_limit=1150.0),
    "C-C-SiC": dict(k=20.0, rho=2500.0, t_limit=1900.0),
    "C-103": dict(k=50.0, rho=8850.0, t_limit=1600.0),
}


# --------------------------------------------------------------------------- #
# spec
# --------------------------------------------------------------------------- #
@dataclass
class EngineSpec:
    """A complete, self-consistent point design."""

    propellant: str = "methalox"
    thrust_kN: float = 2200.0        # vacuum thrust target
    pc_MPa: float = 30.0             # chamber (stagnation) pressure
    eps: float = 40.0                # nozzle area ratio Ae/At
    of_ratio: float | None = None    # None -> use the propellant optimum
    contraction: float = 3.0         # chamber area / throat area
    lstar_m: float = 1.10            # characteristic chamber length
    eta_cstar: float | None = None    # None -> per-propellant calibrated default
                                      # (kerolox 0.92, methalox 0.95, hydrolox 0.90),
                                      # anchored so the model reproduces published Isp
    p_ambient_kPa: float = 101.325
    material: str = "GRCop-42"
    wall_mm: float = 0.8             # liner thickness at the throat
    n_channels: int = 0              # 0 -> size from throat circumference
    coolant_fraction: float = 1.0    # fraction of the fuel used for cooling
    coolant_velocity_target: float = 55.0   # m/s, sizes channel depth (real regen: 30-150)
    half_angle_deg: float = 30.0     # converging-section half angle
    name: str = "engine"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EngineSpec":
        keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in keys})


# --------------------------------------------------------------------------- #
# gas dynamics
# --------------------------------------------------------------------------- #
def mach_from_area_ratio(eps: float, gamma: float, tol: float = 1e-10,
                         iters: int = 200) -> float:
    """Solve the supersonic branch of the area-Mach relation by bisection."""

    def area_ratio(m: float) -> float:
        return (1.0 / m) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)) ** (
            (gamma + 1.0) / (2.0 * (gamma - 1.0))
        )

    lo, hi = 1.0, 2.0
    while area_ratio(hi) < eps and hi < 200:
        hi *= 1.5
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if area_ratio(mid) < eps:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def isentropic_pressure_ratio(mach: float, gamma: float) -> float:
    return (1.0 + 0.5 * (gamma - 1.0) * mach * mach) ** (-gamma / (gamma - 1.0))


def bartz_h_gas(throat_d_m: float, pc_pa: float, cstar: float, gamma: float,
                mol_wt: float, tc: float, area_ratio: float = 1.0) -> float:
    """Bartz (1957) gas-side convective coefficient [W/m²K], lumps a constant."""
    r_specific = R_UNIVERSAL / mol_wt
    cp_g = gamma * r_specific / (gamma - 1.0)
    mu_g, pr_g = 1.15e-4, 0.82
    sigma = 1.0 / (
        (0.5 * 900.0 / tc * 1.6 + 0.5) ** 0.68 * (1.0 + 0.5 * (gamma - 1.0)) ** 0.12
    )
    h = (
        0.026 / max(throat_d_m, 1e-3) ** 0.2
        * (mu_g ** 0.2 * cp_g / pr_g ** 0.6)
        * (pc_pa / cstar) ** 0.8
        * (1.0 / area_ratio) ** 0.9
        * sigma
    )
    return float(h)


def coolant_htc(mdot: float, area: float, d_h: float, rho: float, cp: float,
                k: float, mu: float, boost: float = 1.35) -> tuple[float, float]:
    """Return ``(h_coolant, velocity)`` for one channel.

    Gnielinski correlation (valid to Re ~ 5e6), with a ``boost`` factor for the
    roughened / ribbed channels of printed liners and for the cp spike a
    supercritical coolant sees near its pseudo-critical temperature. Measured
    regen channels sit 1.3-1.8x above the smooth-tube prediction.
    """
    vel = mdot / max(rho * area, 1e-12)
    re = rho * vel * d_h / max(mu, 1e-12)
    pr = cp * mu / max(k, 1e-12)
    f = (0.79 * np.log(max(re, 1e4)) - 1.64) ** -2
    nu = (f / 8.0) * (re - 1000.0) * pr / (
        1.0 + 12.7 * np.sqrt(f / 8.0) * (pr ** (2.0 / 3.0) - 1.0)
    )
    return float(max(nu, 3.66) * k / max(d_h, 1e-6) * boost), float(vel)


# --------------------------------------------------------------------------- #
# geometry sweep used by the thermal model (and by geometry.py)
# --------------------------------------------------------------------------- #
def hot_gas_contour(rc: float, rt: float, re: float, l_cyl: float,
                    l_nozzle: float, n: int = 90,
                    half_angle_deg: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axial stations and radii of the gas-side wall, chamber -> nozzle exit.

    Returns ``(x, r, area_ratio)`` where ``area_ratio = (r/rt)²``.
    """
    tan_a = np.tan(np.radians(half_angle_deg))
    l_conv = max((rc - rt) / tan_a, 1e-4)
    theta_n = np.radians(30.0)
    theta_e = np.radians(float(np.clip(22.5 - 6.0 * np.log10(max((re / rt) ** 2, 1.2)),
                                      8.0, 25.0)))
    x = np.linspace(-l_cyl, l_conv + l_nozzle, n)
    r = np.empty_like(x)
    for i, xi in enumerate(x):
        if xi <= 0.0:                                  # cylindrical chamber
            r[i] = rc
        elif xi <= l_conv:                             # converging cone
            r[i] = rc - (rc - rt) * (xi / l_conv)
        else:                                          # Rao parabolic bell
            t = xi - l_conv
            a = (re - rt - np.tan(theta_n) * l_nozzle) / max(l_nozzle, 1e-9) ** 2
            r[i] = rt + np.tan(theta_n) * t + a * t * t
    r = np.maximum(r, 0.15 * rt)
    return x, r, (r / rt) ** 2


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
# Coolant temperature-rise ceiling, K. Not one number: RP-1 cokes (pyrolysis) above
# ~700 K wall-side, while supercritical methane/hydrogen above their critical
# pressure cannot "boil" at all — the limit there is cracking-free operation and
# liner stress, which tolerate a much larger bulk rise.
DT_COOL_LIMIT = {"kerolox": 400.0, "methalox": 550.0, "hydrolox": 650.0}


def dt_cool_limit(propellant: str) -> float:
    return DT_COOL_LIMIT.get(propellant, 400.0)


def simulate_engine(spec: EngineSpec, use_optimum_of: bool = True) -> dict:
    """Run the 0-D cycle + nozzle + cooling estimate for one design point."""
    p = PROPELLANTS[spec.propellant]
    mat = MATERIALS.get(spec.material, MATERIALS["GRCop-42"])
    warnings: list[str] = []

    gamma = p["gamma"]
    mol_wt = p["mol_wt"]
    tc = p["tc"]
    r_specific = R_UNIVERSAL / mol_wt
    pc = spec.pc_MPa * 1e6
    pa = spec.p_ambient_kPa * 1e3
    of = spec.of_ratio if spec.of_ratio is not None else p["of_opt"]
    eta = spec.eta_cstar if spec.eta_cstar is not None else p["eta_default"]

    # --- nozzle exit state ------------------------------------------------
    me = mach_from_area_ratio(spec.eps, gamma)
    pr = isentropic_pressure_ratio(me, gamma)
    pe = pc * pr
    te = tc / (1.0 + 0.5 * (gamma - 1.0) * me * me)
    ve_ideal = me * np.sqrt(gamma * r_specific * te)
    # divergence loss from the bell exit angle (standard: (1+cos θe)/2)
    theta_e_rad = np.radians(float(np.clip(22.5 - 6.0 * np.log10(max(spec.eps, 1.2)), 8.0, 25.0)))
    divergence = 0.5 * (1.0 + np.cos(theta_e_rad))
    # mild viscous/finite-rate penalty for very long (high-ε) nozzles
    viscous = 1.0 - 0.03 * max(0.0, np.log10(max(spec.eps, 1.0) / 80.0))
    eta_nozzle = eta * divergence * viscous
    ve = ve_ideal * eta_nozzle

    # --- iterate mass flow so that vacuum thrust hits the target ----------
    mdot = max(spec.thrust_kN * 1e3 / max(ve, 1.0), 1e-3)     # first guess
    for _ in range(40):
        at = mdot * p["cstar"] * eta / pc                       # throat area
        ae = spec.eps * at
        f_vac = mdot * ve + pe * ae
        mdot_new = spec.thrust_kN * 1e3 / max(f_vac / mdot, 1e-9)
        if abs(mdot_new - mdot) < 1e-6 * max(mdot, 1e-9):
            break
        mdot = 0.5 * (mdot + mdot_new)

    at = mdot * p["cstar"] * eta / pc
    dt = np.sqrt(4.0 * at / np.pi)
    ae = spec.eps * at
    de = np.sqrt(4.0 * ae / np.pi)
    f_vac = mdot * ve + pe * ae
    f_sl = mdot * ve + (pe - pa) * ae
    isp_vac = f_vac / (mdot * G0)
    isp_sl = f_sl / (mdot * G0)
    cstar_delivered = pc * at / mdot

    # --- chamber geometry -------------------------------------------------
    ac = at * spec.contraction
    dc = np.sqrt(4.0 * ac / np.pi)
    rc, rt = dc / 2.0, dt / 2.0
    v_conv = (np.pi / 3.0) * (rc - rt) * (rc * rc + rc * rt + rt * rt) / np.tan(
        np.radians(spec.half_angle_deg)
    )
    v_chamber = spec.lstar_m * at
    l_cyl = max((v_chamber - v_conv) / max(ac, 1e-9), 0.02)
    if l_cyl <= 0.03:
        warnings.append("L* is small for this contraction ratio — chamber barely cylindrical")

    # --- Rao-style parabolic bell (see geometry.py for the contour) -------
    theta_n = np.radians(30.0)
    theta_e = np.radians(float(np.clip(22.5 - 6.0 * np.log10(max(spec.eps, 1.2)), 8.0, 25.0)))
    l_nozzle = 2.0 * (de / 2.0 - rt) / (np.tan(theta_e) + np.tan(theta_n)) + 0.382 * rt

    # --- cooling: sweep the hot-gas surface and integrate the heat load ---
    mdot_fuel = mdot / (1.0 + of)
    mdot_cool = mdot_fuel * spec.coolant_fraction
    t_wall_m = spec.wall_mm / 1000.0

    # channel count: ~6 mm pitch around the throat if the user did not fix it
    n_ch = spec.n_channels if spec.n_channels > 0 else max(24, int(np.pi * dt / 0.006))
    pitch = np.pi * dt / n_ch
    w_ch = 0.70 * pitch
    rho_c = p["rho_cool"]
    # size the depth from a target coolant velocity (incompressible, in-channel)
    a_ch_target = mdot_cool / max(rho_c * spec.coolant_velocity_target * n_ch, 1e-12)
    h_ch = float(np.clip(a_ch_target / max(w_ch, 1e-6), 1.0e-3, 0.040))
    a_ch = w_ch * h_ch
    d_h = 2.0 * w_ch * h_ch / (w_ch + h_ch)
    mdot_ch = mdot_cool / n_ch
    h_c, vel_c = coolant_htc(
        mdot_ch, a_ch, d_h, p["rho_cool"], p["cp_cool"], p["k_cool"], p["mu_cool"]
    )

    t_coolant = p["t_cool_in"] + 40.0            # bulk temperature, mid-channel (refined below)
    xs, rs, area_ratios = hot_gas_contour(rc, rt, de / 2.0, l_cyl, l_nozzle, n=90)
    q_profile = np.zeros_like(xs)
    for i, (rr, ar) in enumerate(zip(rs, area_ratios)):
        h_g = bartz_h_gas(dt, pc, p["cstar"] * eta, gamma, mol_wt, tc,
                          area_ratio=float(ar))
        mach = mach_from_area_ratio(max(float(ar), 1.0), gamma) if ar >= 1.0 else 0.3
        t_aw = tc * (1.0 + 0.94 * 0.5 * (gamma - 1.0) * mach * mach) / (
            1.0 + 0.5 * (gamma - 1.0) * mach * mach
        )
        r_series = 1.0 / max(h_g, 1e-3) + t_wall_m / mat["k"] + 1.0 / max(h_c, 1e-3)
        q_profile[i] = max((t_aw - t_coolant) / r_series, 0.0)

    ds = np.abs(np.gradient(xs))
    d_area = 2.0 * np.pi * rs * ds                 # wetted wall area per station
    a_hot = float(np.sum(d_area))
    q_total = float(np.sum(q_profile * d_area))    # W

    i_throat = int(np.argmin(rs))
    q_throat = float(q_profile[i_throat])
    h_g_throat = bartz_h_gas(dt, pc, p["cstar"] * eta, gamma, mol_wt, tc, 1.0)
    t_aw_throat = tc * (1.0 + 0.94 * 0.5 * (gamma - 1.0)) / (1.0 + 0.5 * (gamma - 1.0))
    r_throat = 1.0 / max(h_g_throat, 1e-3) + t_wall_m / mat["k"] + 1.0 / max(h_c, 1e-3)
    t_wg = t_coolant + q_throat * (1.0 / max(h_c, 1e-3) + t_wall_m / mat["k"])
    t_wc = t_coolant + q_throat / max(h_c, 1e-3)
    d_t_cool = q_total / max(mdot_cool * p["cp_cool"], 1e-9)
    # second pass: the wall sits next to the *mean* bulk temperature, not the inlet
    t_bulk_mean = p["t_cool_in"] + 0.5 * d_t_cool
    q_throat = max((t_aw_throat - t_bulk_mean) / r_throat, 0.0)
    t_wg = t_bulk_mean + q_throat * (1.0 / max(h_c, 1e-3) + t_wall_m / mat["k"])
    t_wc = t_bulk_mean + q_throat / max(h_c, 1e-3)

    # coolant pressure drop: integrate along the contour, because the channel
    # widens as the circumference grows (constant depth, pitch ∝ r)
    path_factor = 1.7
    dp_total, dp_peak = 0.0, 0.0
    for i in range(1, len(xs)):
        r_loc = rs[i]
        w_loc = 0.70 * (2.0 * np.pi * r_loc) / n_ch
        a_loc = max(w_loc * h_ch, 1e-9)
        dh_loc = 2.0 * w_loc * h_ch / (w_loc + h_ch)
        v_loc = mdot_ch / (rho_c * a_loc)
        re_loc = rho_c * v_loc * dh_loc / max(p["mu_cool"], 1e-12)
        f_loc = 0.184 * max(re_loc, 1e3) ** (-0.2)
        ds_loc = abs(xs[i] - xs[i - 1]) * path_factor
        dp_step = f_loc * (ds_loc / dh_loc) * 0.5 * rho_c * v_loc ** 2
        dp_total += dp_step
        dp_peak = max(dp_peak, dp_step / max(ds_loc, 1e-9))
    dp_cool = dp_total
    dp_rel = dp_cool / pc

    # --- mass ------------------------------------------------------------
    # Primary structure from the wetted area (this part is "derived") …
    mass_wall = a_hot * t_wall_m * mat["rho"] * 1.45
    # … the rest (turbopump, valves, injector, gimbal, TVC) is an empirical
    # correlation anchored on three real engines; ±30 % is honest.
    twr_ref = {"kerolox": 190.0, "methalox": 150.0, "hydrolox": 75.0}[spec.propellant]
    pc_ref = {"kerolox": 9.7, "methalox": 30.0, "hydrolox": 4.0}[spec.propellant]
    nozzle_penalty = 1.0 - 0.18 * float(np.clip((spec.eps - 40.0) / 80.0, 0.0, 1.0))
    mass = (f_vac / G0) / (twr_ref * (spec.pc_MPa / pc_ref) ** 0.10 * nozzle_penalty)
    mass = max(mass, mass_wall * 1.3)
    twr = (f_vac / G0) / max(mass, 1e-9)            # engine thrust-to-weight (input class)

    # --- feasibility flags ------------------------------------------------
    if t_wg > mat["t_limit"]:
        warnings.append(
            f"hot-wall {t_wg:.0f} K exceeds {spec.material} limit {mat['t_limit']:.0f} K"
        )
    if dp_rel > 0.6:
        warnings.append(f"coolant Δp is {dp_rel:.0%} of chamber pressure (>50%)")
    dt_limit = dt_cool_limit(spec.propellant)
    if d_t_cool > dt_limit:
        risk = {"kerolox": "coking risk", "methalox": "methane cracking risk",
                "hydrolox": "coolant stress"}.get(spec.propellant, "coolant stress")
        warnings.append(
            f"coolant ΔT {d_t_cool:.0f} K is high (> {dt_limit:.0f} K) — {risk}")
    if pe > pa * 3 and spec.p_ambient_kPa > 50:
        warnings.append("over-expanded at sea level — expect flow separation on start")
    if me > 12:
        warnings.append("very high exit Mach — viscous loss model breaks down here")
    if vel_c > 300.0:
        warnings.append(f"coolant velocity {vel_c:.0f} m/s is very high (erosion/choking risk)")
    if h_ch >= 0.039:
        warnings.append("channel hits the depth clamp — raise the channel count")

    return {
        "name": spec.name,
        "propellant": spec.propellant,
        "propellant_label": p["label"],
        "of_ratio": of,
        "thrust_vac_kN": f_vac / 1e3,
        "thrust_sl_kN": f_sl / 1e3,
        "isp_vac_s": isp_vac,
        "isp_sl_s": isp_sl,
        "mdot_kgs": mdot,
        "cstar_delivered_ms": cstar_delivered,
        "pc_MPa": spec.pc_MPa,
        "eps": spec.eps,
        "pe_kPa": pe / 1e3,
        "exit_mach": me,
        "ve_ms": ve,
        "A_throat_m2": at,
        "d_throat_m": dt,
        "d_exit_m": de,
        "d_chamber_m": dc,
        "l_chamber_m": l_cyl,
        "l_nozzle_m": l_nozzle,
        "t_wall_hot_K": t_wg,
        "t_wall_cold_K": t_wc,
        "q_throat_MWm2": q_throat / 1e6,
        "q_total_MW": q_total / 1e6,
        "h_gas_Wm2K": h_g_throat,
        "h_coolant_Wm2K": h_c,
        "coolant_velocity_ms": vel_c,
        "coolant_dT_K": d_t_cool,
        "coolant_dp_MPa": dp_cool / 1e6,
        "coolant_dp_frac": dp_rel,
        "mass_kg": mass,
        "mass_wall_kg": mass_wall,
        "twr": twr,
        "sea_level_capable": bool(pe > 0.35 * pa),
        "material": spec.material,
        "n_channels": n_ch,
        "channel_width_mm": w_ch * 1e3,
        "channel_depth_mm": h_ch * 1e3,
        "wall_mm": spec.wall_mm,
        "feasible": len(warnings) == 0,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# helpers for the design module
# --------------------------------------------------------------------------- #
def sample_spec(rng: np.random.Generator, propellant: str | None = None,
                thrust_range=(80.0, 2600.0), pc_range=(3.0, 35.0),
                eps_range=(8.0, 120.0)) -> EngineSpec:
    """Draw one random but plausible engine specification."""
    prop = propellant or str(rng.choice(list(PROPELLANTS)))
    p = PROPELLANTS[prop]
    return EngineSpec(
        propellant=prop,
        thrust_kN=float(rng.uniform(*thrust_range)),
        pc_MPa=float(rng.uniform(*pc_range)),
        eps=float(np.exp(rng.uniform(np.log(eps_range[0]), np.log(eps_range[1])))),
        of_ratio=float(p["of_opt"] * rng.uniform(0.85, 1.2)),
        contraction=float(rng.uniform(2.0, 5.0)),
        lstar_m=float(rng.uniform(0.9, 1.6)),
        eta_cstar=None,   # per-propellant calibrated default
        material=str(rng.choice(list(MATERIALS))),
        wall_mm=float(rng.uniform(0.6, 2.0)),
        n_channels=int(rng.integers(20, 90)),
        coolant_fraction=float(rng.uniform(0.4, 1.0)),
    )


def design_vector(spec: EngineSpec) -> np.ndarray:
    """Encode a spec as a model-ready feature vector (12 dims)."""
    props = list(PROPELLANTS)
    mats = list(MATERIALS)
    onehot_p = [1.0 if spec.propellant == k else 0.0 for k in props]
    onehot_m = [1.0 if spec.material == k else 0.0 for k in mats]
    return np.asarray(
        [
            np.log(spec.thrust_kN),
            np.log(spec.pc_MPa),
            np.log(spec.eps),
            spec.of_ratio if spec.of_ratio is not None else PROPELLANTS[spec.propellant]["of_opt"],
            spec.contraction,
            spec.lstar_m,
            spec.eta_cstar if spec.eta_cstar is not None
            else PROPELLANTS[spec.propellant]["eta_default"],
            spec.wall_mm,
            spec.n_channels / 10.0,
            spec.coolant_fraction,
            *onehot_p,
            *onehot_m,
        ],
        dtype=np.float32,
    )


VECTOR_NAMES = (
    ["log_thrust", "log_pc", "log_eps", "of", "contraction", "lstar", "eta_cstar",
     "wall_mm", "n_channels/10", "coolant_frac"]
    + [f"prop_{k}" for k in PROPELLANTS]
    + [f"mat_{k}" for k in MATERIALS]
)


def spec_from_vector(v: np.ndarray) -> EngineSpec:
    """Decode a design vector back into an :class:`EngineSpec` (inverse of
    :func:`design_vector`). One-hot blocks pick the arg-max propellant/material."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    props, mats = list(PROPELLANTS), list(MATERIALS)
    n_cont = 10
    prop = props[int(np.argmax(v[n_cont:n_cont + len(props)]))]
    mat = mats[int(np.argmax(v[n_cont + len(props):n_cont + len(props) + len(mats)]))]
    return EngineSpec(
        propellant=prop,
        thrust_kN=float(np.clip(np.exp(v[0]), 5.0, 5000.0)),
        pc_MPa=float(np.clip(np.exp(v[1]), 1.0, 45.0)),
        eps=float(np.clip(np.exp(v[2]), 4.0, 250.0)),
        of_ratio=float(np.clip(v[3], 1.0, 8.0)),
        contraction=float(np.clip(v[4], 1.5, 8.0)),
        lstar_m=float(np.clip(v[5], 0.5, 3.0)),
        # eta_c* is not a free design variable: it is calibrated per propellant
        # and is constant across the training set, so decoding the drifted column
        # would produce an engine the surrogate never saw. Leave it to the default.
        eta_cstar=None,
        wall_mm=float(np.clip(v[7], 0.3, 3.0)),
        n_channels=int(np.clip(v[8] * 10.0, 20, 400)),
        coolant_fraction=float(np.clip(v[9], 0.2, 1.0)),
        material=mat,
    )
