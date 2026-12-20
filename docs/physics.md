# Physics notes: what is modelled, how, and how wrong it might be

Every number the notebook prints traces back to one of the equations below. Where a
relation is an empirical fit or a lumped approximation, it says so.

---

## 1. Rocket engine, 0-D cycle (`notebooky/engine.py`)

### 1.1 Throat sizing

Mass continuity through the throat:

```
ṁ = pc · At / c*        ⇒      At = ṁ · c* / pc
```

with `c*` the characteristic velocity of the propellant pair (RP-1/LOX 1800 m/s,
CH₄/LOX 1860 m/s, H₂/LOX 2400 m/s — representative CEA values at the design O/F) and
an efficiency `η_c* = 0.92…0.98` that lumps combustion and nozzle losses.

Because the target is a *thrust*, `ṁ` is found by fixed-point iteration:

```
F_vac(ṁ) = ṁ·v_e + p_e·A_e          ⇒      ṁ ← F_target / (F_vac(ṁ)/ṁ)
```

converging in ~10 iterations.

### 1.2 Nozzle (isentropic, calorically perfect)

Area–Mach relation, solved on the supersonic branch by bisection:

```
A/A* = (1/M)·[ (2/(γ+1))·(1 + (γ-1)M²/2) ]^((γ+1)/(2(γ-1)))
p_e/p_c = (1 + (γ-1)M²/2)^(-γ/(γ-1))
T_e     = T_c / (1 + (γ-1)M²/2)
v_e     = η_c* · M·sqrt(γ·R·T_e),      R = R_u/M_mol
```

Then

```
F_vac = ṁ·v_e + p_e·A_e
F_sl  = ṁ·v_e + (p_e - p_a)·A_e
Isp   = F / (ṁ·g₀)
```

**Deliberate omissions:** finite-rate chemistry and shifting equilibrium (worth 1-3 %
in Isp), boundary-layer/viscous losses (1-2 %), divergence loss (0.5-2 %, larger for
short bells), and two-phase flow. The `η_c*` factor absorbs part of this, which is why
the model reproduces Merlin-class 311-321 s and Raptor-class ~349 s rather than
under-predicting them.

### 1.3 Chamber geometry

```
A_c/A_t = 3 (typical 2-5)
V_c = L* · A_t                       L* ≈ 0.9-1.6 m for hydrocarbons
V_conv = (π/3)(r_c - r_t)(r_c² + r_c·r_t + r_t²)/tan(30°)   (converging frustum)
l_cyl = (V_c - V_conv)/A_c
```

### 1.4 Rao parabolic bell

```
θ_n = 30°,      θ_e = clamp(22.5 - 6·log10(ε), 8°, 25°)
L_n = 2(r_e - r_t) / (tan θ_e + tan θ_n)
r(x) = r_t + tan(θ_n)(x - x_t) + a(x - x_t)²,   a from r(L_n) = r_e
```

This is Rao's parabolic approximation, not a full method-of-characteristics contour
and not a thrust-optimised parabola (TOP). Expect ~1 % thrust error versus a
CFD-optimised bell.

### 1.5 Gas-side heat transfer — Bartz

```
h_g = (0.026/D_t^0.2) (μ^0.2 cp / Pr^0.6) (pc/c*)^0.8 (A_t/A)^0.9 σ
σ  = 1 / [ (0.5·T_wg/T_c·(1+(γ-1)M²/2) + 0.5)^0.68 · (1+(γ-1)M²/2)^0.12 ]
```

with gas properties `μ = 1.15e-4 Pa·s`, `Pr = 0.82`, `cp = γR/(γ-1)`. The adiabatic
wall temperature uses a recovery factor of 0.94:

```
T_aw = T_c (1 + 0.94·(γ-1)M²/2) / (1 + (γ-1)M²/2)
```

Bartz is a 1957 correlation; at 20-30 MPa chamber pressures (Raptor-class) it is
extrapolating. Expect ±30 % on `h_g` at those conditions.

### 1.6 Coolant side

Gnielinski (valid to Re ≈ 5×10⁶) with a 1.35 boost for roughened/printed channels and
the `c_p` spike of a supercritical coolant near its pseudo-critical temperature:

```
f  = (0.79 ln Re - 1.64)^-2
Nu = (f/8)(Re-1000)Pr / [1 + 12.7√(f/8)(Pr^(2/3)-1)]
h_c = Nu·k/D_h · 1.35
```

Channels are sized from a target velocity rather than assumed:

```
n_ch = π·D_t / 0.006    (if the user does not fix it)
w    = 0.70 · π·D_t/n_ch
A_ch = ṁ_cool / (ρ_cool · v_target · n_ch)     ⇒   h_ch = A_ch/w
```

### 1.7 Wall solve

Steady 1-D conduction with two convective boundaries — no iteration needed, it is a
series resistance:

```
R = 1/h_g + t_wall/k_wall + 1/h_c
q'' = (T_aw - T_bulk) / R
T_wg = T_bulk + q''(1/h_c + t_wall/k_wall)      # hot (gas) side
T_wc = T_bulk + q''/h_c                          # coolant side
```

`T_bulk` is the coolant bulk temperature at mid-channel, obtained from a first pass
over the total heat load:

```
Q = ∮ q''(x) dA_wall     (integrated along the contour, with (A_t/A)^0.9 decay)
ΔT_cool = Q / (ṁ_cool · cp_cool)
```

**Honest error bar: ±250 K on the hot-wall temperature.** It is the most sensitive
number in the model and the one most likely to be wrong. Use it to rank designs.

### 1.8 Coolant pressure drop

Integrated station by station along the contour, because the channel widens as the
circumference grows:

```
Δp = Σ  f·(ds/D_h)·½ρv²,   f = 0.184 Re^-0.2,   path factor 1.7
```

Good to roughly a factor of 2 (real manifolds, bends and channel-area variation are
not modelled).

### 1.9 Dry mass

Primary structure is computed from the wetted area (`A_wall·t·ρ·1.45`), but the real
number is dominated by turbopumps, valves and the injector, which a 0-D model cannot
size. So the reported mass is an **empirical correlation** anchored on three engines:

```
m = (F_vac/g₀) / [ TWR_ref · (pc/pc_ref)^0.10 · (1 - 0.18·clip((ε-40)/80)) ]
TWR_ref: kerolox 190, methalox 150, hydrolox 75
```

Calibration: Merlin-class 491 kg (published ~470), Raptor-class 1530 kg (~1525-1630),
RL10-class 166 kg (~168). **±30 %.**

### 1.10 Validation

| engine | model Isp_vac | published | model mass | published |
|---|---|---|---|---|
| Merlin-1D class (kerolox, 9.7 MPa, ε16) | 321 s | 311-321 s | 491 kg | ~470 kg |
| Raptor class (methalox, 30 MPa, ε40) | 349 s | ~350 s | 1530 kg | ~1525-1630 kg |
| RL10 class (hydrolox, 4 MPa, ε84) | 493 s | ~465 s | 166 kg | ~168 kg |

RL10's Isp is ~6 % optimistic — the ideal-expansion assumption with `η_c* = 0.95`
under-penalises a large hydrogen nozzle. Flagged, not hidden.

---

## 2. Design loop (`notebooky/design.py`)

```
for each of N sampled designs:  y = simulate_engine(x)        # labels are physics
surrogate: MLP (512·512·512·256 by default, ~0.67 M params), normalised IO
search:    ~10⁴-10⁵ candidates → surrogate ranks → top-k re-simulated → local refine
```

Feasibility is a hard filter (hot wall ≤ 0.95 × material limit, Δp ≤ 50 % of pc,
ΔT ≤ 400 K, |ΔF| ≤ 3 %), and the search maximises Isp subject to it. Typically 5-20 %
of random designs are feasible — the constraint is real, which is the point.

This is the *architecture* of LEAP 71's Noyron (solver in the loop, surrogate for
search, verify before trusting), not a reimplementation of it.

---

## 3. Vehicle stability (`notebooky/geometry.py`)

Barrowman (1966), subsonic, small angle of attack. Nose contribution `CNα = 2` at
`x = 0.466·L_nose` (LV-Haack approximation); fins:

```
CNα_f = 4N(s/d)² / [1 + sqrt(1 + (2 l_m/(c_r+c_t))²)]
x_f   = x_LE + m(c_r + 2c_t)/(3(c_r+c_t)) + (1/6)[c_r + c_t - c_r c_t/(c_r+c_t)]
x_CP  = (CNα_nose·x_nose + CNα_f·x_f) / (CNα_nose + CNα_f)
margin = (x_CP - x_CG)/d      [calibers]
```

Assumes the CG; the notebook exposes `cg_fraction` so you can see how the answer
moves. Good for ranking fin geometries, not for flight qualification (no Mach effects,
no fin-body interference, no roll coupling).

---

## 4. Warp metric (`notebooky/warp.py`)

Alcubierre (1994):

```
ds² = -c²dt² + (dx - v f(r_s)dt)² + dy² + dz²,     r_s = |x - x_s(t)|
f(r) = ½[tanh σ(r+R) - tanh σ(r-R)] / tanh σR        (wall thickness ≈ 2/σ)
```

ADM quantities for this slicing (`γ_ij = δ_ij`, `α = 1`, `β^x = -v f`):

```
K_ij K^ij = v² f'² [ (x-x_s)²/r² + ½(y²+z²)/r² ]
K²        = v² f'² (x-x_s)²/r²
K² - K_ij K^ij = -½ v² f'² (y²+z²)/r²
```

Hamiltonian constraint `³R + K² - K_ijK^ij = (16πG/c⁴)ρ_E` with flat spatial slices:

```
ρ_E = -(c²/(32πG)) · v² · f'² · (y²+z²)/r²        [J/m³]
```

Two features fall out immediately and are visible in the notebook's field map:
`ρ_E = 0` on the axis (the bubble is empty in the middle) and `ρ_E < 0` in a torus
around the direction of travel.

Integrating (cylindrical symmetry about the travel axis, `dV = 2πρ dρ dx`):

```
M ≈ -v²R²/(12GΔ)
```

For `R = 100 m`, `v = c`, `Δ = 1 m`: **−7.7 × 10²⁹ kg ≈ 0.39 M☉**. The numeric
integration and the closed form agree to a factor 0.68 (shape-function geometry).

### Quantum inequality

Ford–Roman / Pfenning–Ford bounds how negative an energy density can be for how long:

```
ρ ≥ -3ℏ/(32π²c³τ⁴)
```

An observer crossing the wall samples it for `τ ≈ Δ/v`. Balancing the two:

```
Δ ≤ sqrt(3ℏG/(πc⁵)) · (v/c) ≈ 5.3 × 10⁻⁴⁴ m at v = c
```

That is **3 × 10⁻⁹ Planck lengths** — below the scale where a classical metric means
anything. Plugging it in anyway gives `M ≈ -2.1 × 10⁷³ kg ≈ 10⁴³ M☉`.

Published numbers (Pfenning & Ford quote ~6 × 10⁶² kg for a 100 m bubble) differ by
orders of magnitude from mine because the prefactor depends on the shape function and
on which energy density is being bounded (coordinate `T⁰⁰` versus the normal-observer
`ρ`). **The conclusion — you need a negative mass comparable to a star or worse, in a
wall thinner than anything physical — is robust; the prefactor is not.**

---

## 5. What would make these numbers better

1. **CEA / RPA** for equilibrium chemistry and a proper Rao/TOP contour instead of the
   parabolic approximation.
2. **A real thermal solver** (2-D axisymmetric conduction + channel ribs) to replace
   the 1-D series-resistance wall. That is where the ±250 K lives.
3. **Mass properties from a CAD model** (volumes × densities) instead of the empirical
   engine correlation, which also fixes the CG assumption in Barrowman.
4. **Cross-validated RUL** with per-unit splits and the FD002/FD004 domain shift,
   instead of a single tail window per test unit.
5. **A constraint-aware generative model** (masked/conditional sampler that emits only
   feasible designs) instead of reject-sampling — that is the natural next step beyond
   the surrogate + search loop.
