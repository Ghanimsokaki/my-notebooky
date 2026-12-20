"""Alcubierre warp metric: shape function, energy density, and the bill.

What this module computes
-------------------------
The Alcubierre (1994) metric, in the "warp bubble" form

    ds² = -c²dt² + (dx - v_s f(r_s) dt)² + dy² + dz²

with ``r_s = |x - x_s(t)|`` and a top-hat shape function ``f`` that is 1 inside
the bubble and 0 outside. The interesting object is the energy density a
*normal* observer measures. Writing ``β = v/c`` and ``f' = df/dr``, the ADM
Hamiltonian constraint for this slicing (flat spatial metric, lapse 1, shift
``β^x = -v f``) gives

    K² - K_ij K^ij = -(β² / 2) f'² (y² + z²) / r²

so

    ρ_E = -(c² / (32 π G)) · v² · f'² · (y² + z²) / r²      [J/m³]
    ρ_m = ρ_E / c²                                          [kg/m³]

Two things to notice, because they are the whole story:

1. **ρ is negative.** You need exotic matter with negative energy density —
   nothing in the Standard Model supplies bulk amounts of it.
2. **ρ = 0 on the axis** and is negative in a torus around the direction of
   travel. The bubble does not "carry" its negative energy in the middle.

The integral of ρ over all space is the total (negative) mass-energy the drive
must supply. For a bubble of radius ``R`` and wall thickness ``Δ`` that scales as

    M ≈ -v² R² / (12 G Δ)

which is brutal: thinner walls are *worse*, and the mass grows with the square
of the speed you want.

The quantum-inequality bound
----------------------------
Ford–Roman / Pfenning–Ford quantum inequalities limit how much negative energy
can exist for how long: for a sampling time τ,

    ρ ≥ -3 ħ / (32 π² c³ τ⁴)

An observer crossing the bubble wall samples it for about ``τ ≈ Δ/v``. Setting
that against the peak density above gives

    Δ ≤ sqrt(3 ħ G / (π c⁵)) · (v/c)  ≈  l_Planck · (v/c)

i.e. **the wall has to be Planck-thin**, and then the mass in the table below is
what falls out. That is why Pfenning & Ford's estimate lands near 10⁶² kg for a
100 m bubble — many solar masses of negative energy, for one ship.

What is *not* here: a working drive, any way to make negative energy in bulk,
a quantum field theory check of the QI, or the horizon/causality problems of the
superluminal case. See ``docs/physics.md`` for the honest bibliography.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# constants (SI)
# --------------------------------------------------------------------------- #
C = 2.99792458e8          # m/s
G = 6.67430e-11           # m³/(kg·s²)
HBAR = 1.054571817e-34    # J·s
L_PLANCK = np.sqrt(HBAR * G / C**3)
M_SUN = 1.98892e30        # kg


# --------------------------------------------------------------------------- #
# shape functions
# --------------------------------------------------------------------------- #
def shape(r, R: float, sigma: float):
    """Normalised tanh top-hat: ≈1 inside ``r<R``, ≈0 outside, wall ~2/σ."""
    r = np.asarray(r, dtype=np.float64)
    denom = np.tanh(sigma * R)
    return 0.5 * (np.tanh(sigma * (r + R)) - np.tanh(sigma * (r - R))) / max(denom, 1e-30)


def _sech2(x):
    """Numerically stable sech²(x) — cosh overflows for large arguments."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    e = np.exp(-2.0 * a)
    return 4.0 * e / (1.0 + e) ** 2


def dshape_dr(r, R: float, sigma: float):
    """d f/d r for the tanh top-hat."""
    r = np.asarray(r, dtype=np.float64)
    denom = 2.0 * np.tanh(sigma * R)
    return (sigma / denom) * (_sech2(sigma * (r + R)) - _sech2(sigma * (r - R)))


def wall_thickness(sigma: float) -> float:
    """Conventional wall thickness for a given sharpness ``σ``."""
    return 2.0 / max(sigma, 1e-30)


def sigma_from_wall(delta: float) -> float:
    return 2.0 / max(delta, 1e-30)


# --------------------------------------------------------------------------- #
# energy density
# --------------------------------------------------------------------------- #
def energy_density(x, y, z, v: float, R: float, sigma: float,
                   x_s: float = 0.0) -> np.ndarray:
    """ρ_E in J/m³ (negative inside the wall, zero on the axis)."""
    x = np.asarray(x, dtype=np.float64)
    X = x - x_s
    rho_cyl2 = np.asarray(y, dtype=np.float64) ** 2 + np.asarray(z, dtype=np.float64) ** 2
    r = np.sqrt(X ** 2 + rho_cyl2)
    r_safe = np.maximum(r, 1e-12)
    fprime = dshape_dr(r_safe, R, sigma)
    return -(C ** 2 / (32.0 * np.pi * G)) * v ** 2 * fprime ** 2 * rho_cyl2 / r_safe ** 2


def mass_density(x, y, z, v: float, R: float, sigma: float, x_s: float = 0.0):
    return energy_density(x, y, z, v, R, sigma, x_s) / C ** 2


def total_energy(v: float, R: float, sigma: float, n_x: int = 420,
                 n_rho: int = 260, extent: float = 3.5) -> dict:
    """Integrate ρ_E over all space (cylindrical symmetry about the travel axis)."""
    X = np.linspace(-extent * R, extent * R, n_x)
    rho = np.linspace(1e-4 * R, extent * R, n_rho)
    XX, RR = np.meshgrid(X, rho, indexing="ij")
    r = np.sqrt(XX ** 2 + RR ** 2)
    fprime = dshape_dr(np.maximum(r, 1e-12), R, sigma)
    rho_e = -(C ** 2 / (32.0 * np.pi * G)) * v ** 2 * fprime ** 2 * RR ** 2 / np.maximum(r, 1e-12) ** 2
    # dV = 2π ρ dρ dX
    energy = float(np.sum(rho_e * 2.0 * np.pi * RR) * (X[1] - X[0]) * (rho[1] - rho[0]))
    mass = energy / C ** 2
    return {
        "energy_J": energy,
        "mass_kg": mass,
        "mass_solar": mass / M_SUN,
        "v_over_c": v / C,
        "R_m": R,
        "wall_m": wall_thickness(sigma),
    }


def analytic_mass(v: float, R: float, delta: float) -> float:
    """Scaling estimate M ≈ -v²R²/(12 G Δ) [kg]."""
    return -(v ** 2 * R ** 2) / (12.0 * G * max(delta, 1e-60))


# --------------------------------------------------------------------------- #
# quantum inequality
# --------------------------------------------------------------------------- #
def quantum_bound_wall(v: float) -> float:
    """Maximum wall thickness allowed by the quantum inequality [m]."""
    return np.sqrt(3.0 * HBAR * G / (np.pi * C ** 5)) * (v / C)


def qi_energy(v: float, R: float) -> dict:
    """Total negative mass-energy once the QI forces the wall to its minimum."""
    delta = quantum_bound_wall(v)
    mass = analytic_mass(v, R, delta)
    return {
        "wall_m": delta,
        "wall_in_planck_lengths": delta / L_PLANCK,
        "sub_planck": bool(delta < L_PLANCK),
        "mass_kg": mass,
        "mass_solar": mass / M_SUN,
        "mass_jupiter": abs(mass) / 1.898e27,
        "energy_J": mass * C ** 2,
    }


# --------------------------------------------------------------------------- #
# parameter studies / visualisation
# --------------------------------------------------------------------------- #
def parameter_study(v_over_c=(0.01, 0.1, 0.5, 1.0), R: float = 100.0,
                    delta: float = 1.0) -> list[dict]:
    """Table of total negative mass for several speeds at a fixed wall thickness."""
    rows = []
    for beta in v_over_c:
        v = beta * C
        num = total_energy(v, R, sigma_from_wall(delta))
        rows.append({
            "v/c": beta,
            "wall_m": delta,
            "mass_numeric_kg": num["mass_kg"],
            "mass_scaling_kg": analytic_mass(v, R, delta),
            "solar_masses": num["mass_solar"],
            "qi_mass_kg": qi_energy(v, R)["mass_kg"],
            "qi_wall_m": quantum_bound_wall(v),
        })
    return rows


def plot_slice(path: str, v_over_c: float = 1.0, R: float = 100.0,
               delta: float = 1.0, n: int = 260) -> str:
    """2D map of ρ_E in the x–ρ plane (ρ = distance from the travel axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = v_over_c * C
    sigma = sigma_from_wall(delta)
    X = np.linspace(-2.5 * R, 2.5 * R, n)
    rho = np.linspace(0.0, 2.5 * R, n)
    XX, RR = np.meshgrid(X, rho, indexing="ij")
    r = np.sqrt(XX ** 2 + RR ** 2)
    fprime = dshape_dr(np.maximum(r, 1e-12), R, sigma)
    field = -(C ** 2 / (32.0 * np.pi * G)) * v ** 2 * fprime ** 2 * RR ** 2 / np.maximum(r, 1e-12) ** 2

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=120)
    scale = np.abs(field).max() or 1.0
    im = ax.pcolormesh(XX / 1e3, RR / 1e3, field / scale, cmap="magma", shading="auto",
                       vmin=-1.0, vmax=0.0)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$\rho_E / |\rho_E|_{\max}$  (0 = empty space, -1 = most negative)")
    ax.set_xlabel("x along travel axis  [km]")
    ax.set_ylabel(r"$\rho$ from axis  [km]")
    ax.set_title(
        f"Alcubierre energy density — v = {v_over_c:g} c, R = {R:g} m, wall = {delta:g} m\n"
        "the negative-energy torus sits around the bubble, not in it"
    )
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_scaling(path: str, R: float = 100.0, delta: float = 1.0) -> str:
    """Negative mass vs speed, with the QI-allowed value for comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    betas = np.logspace(-3, 0, 40)
    masses = [abs(total_energy(b * C, R, sigma_from_wall(delta))["mass_kg"]) for b in betas]
    qi = [abs(qi_energy(b * C, R)["mass_kg"]) for b in betas]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    ax.loglog(betas, masses, lw=2.5, label=f"fixed wall = {delta:g} m (integrated)")
    ax.loglog(betas, qi, lw=2.5, ls="--", label="wall forced to QI minimum")
    ax.axhline(M_SUN, color="gray", ls=":", label="1 solar mass")
    ax.set_xlabel("v / c")
    ax.set_ylabel("required negative mass  [kg]")
    ax.set_title(f"Warp bubble R = {R:g} m: the energy bill")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# honesty section
# --------------------------------------------------------------------------- #
def caveats() -> list[str]:
    return [
        "Negative energy density is required in bulk. The Standard Model offers "
        "the Casimir effect and squeezed light — orders of magnitude too little.",
        "Quantum inequalities (Ford–Roman, Pfenning–Ford) bound how negative and how "
        "long. Applied here, the wall has to be ~5e-44 m — thinner than a Planck "
        "length — and the mass then runs to ~1e73 kg for a 100 m bubble. Published "
        "estimates differ by orders of magnitude because they depend on the shape "
        "function; every one of them lands at 'astronomically impossible'.",
        "The superluminal bubble has no way to be *created* from a subluminal state "
        "without already having the drive (the 'put the bubble in motion' problem).",
        "Inside the bubble the ship is in free fall; the bubble wall is where "
        "physics breaks. Causality, horizons and the Cauchy problem are all open.",
        "Positive-energy subluminal warp shells exist on paper (Bobrick & Martire "
        "2021) but still demand planet-scale energy densities.",
        "This module computes the *classical* energy budget of an assumed metric. "
        "It is a teaching and design-study tool, not a propulsion concept.",
    ]
