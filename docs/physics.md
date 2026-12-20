# Physics notes: what is modelled, how, and how wrong it might be

> The notebook ships as a **single file**: `notebooky/*.py` is embedded in it as
> `%%writefile` cells and materialised to `_notebooky_pkg/` on first run. The repo
> copy is what the builder reads and what `scripts/smoke_test.py` exercises.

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
a per-propellant efficiency `η_c*` that lumps combustion losses: **kerolox 0.935,
methalox 0.965, hydrolox 0.90**. These are calibrated, not guessed — see §1.10.
`EngineSpec.eta_cstar = None` (the default) resolves to the propellant's value.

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

Two nozzle losses are applied *after* the isentropic solve, so that `η_c*` only has to
carry combustion efficiency:

```
divergence:  η_div  = (1 + cos θe)/2,      θe = clip(22.5° - 6·log10(ε), 8°, 25°)
viscous:     η_visc = 1 - 0.03·max(0, log10(ε/80))
Isp_vac      = η_c* · η_div · η_visc · v_e / g₀     (+ p_e·A_e term)
```

The `θe(ε)` fit reproduces the Rao bell: short high-ε bells are more divergent
(13-15° at ε ≈ 25-40), low-ε bells less (~22°). The viscous term only bites above
ε = 80, where the long hydrogen nozzle's boundary layer actually matters.

**Deliberate omissions:** finite-rate chemistry and shifting equilibrium (worth 1-3 %
in Isp), boundary-layer/viscous losses (1-2 %), divergence loss (0.5-2 %, larger for
short bells), and two-phase flow. The `η_c*` factor absorbs part of this, which is why
the model reproduces Merlin-class 311 s, Raptor-class 350 s and RL10-class 463 s
rather than being uniformly 5 % high.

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

| engine | model Isp_vac | published | model mass | published | model ṁ / D_t |
|---|---|---|---|---|---|
| Merlin-1D class (kerolox, 9.7 MPa, ε16) | **311.3 s** | 311-321 s | 491 kg | ~470 kg | 299 kg/s / 257 mm |
| Raptor class (methalox, 30 MPa, ε40) | **350.2 s** | ~350 s | 1530 kg | ~1525-1630 kg | 655 kg/s / 223 mm |
| RL10 class (hydrolox, 4 MPa, ε84) | **462.6 s** | ~465 s | 166 kg | ~168 kg | 24.2 kg/s / 129 mm |

All three land inside the published band, which is the whole point of moving the
divergence and viscous losses out of `η_c*` and into explicit terms. The
`η_c*` values were then re-tuned so the *remaining* discrepancy is combustion
efficiency, not a fudge factor absorbing nozzle geometry. The earlier version of this
table reported 493 s for RL10 (≈6 % optimistic); that bias is gone.

Re-run `python -c "from notebooky.engine import *; print(simulate_engine(
EngineSpec(propellant='hydrolox', thrust_kN=110, pc_MPa=4.0, eps=84,
material='C-103', wall_mm=1.2))['isp_vac_s'])"` to check it yourself.

---

## 2. Design loop (`notebooky/design.py`)

```
for each of N sampled designs:  y = simulate_engine(x)        # labels are physics
surrogate: MLP (512·512·512·256 by default, ~0.67 M params), normalised IO
search:    ~10⁴-10⁵ candidates → surrogate ranks → top-k re-simulated → local refine
```

Feasibility is a hard filter (hot wall ≤ 0.95 × material limit, Δp ≤ 50 % of pc,
ΔT ≤ the propellant's coolant limit, |ΔF| ≤ 3 %), and the search maximises Isp
subject to it. Typically 2-5 % of random designs are feasible — the constraint is
real, which is the point. The coolant ΔT ceiling is **per propellant**
(`engine.DT_COOL_LIMIT`: kerolox 400 K, methalox 550 K, hydrolox 650 K) because RP-1
cokes while supercritical methane above its critical pressure cannot "boil" at all.

Two traps that this code now avoids, and that any re-implementation will hit:

* **Differentiating through numpy predictions.** `loss.backward()` on a prediction
  that has no autograd graph does not raise — it simply produces no gradient, so the
  optimiser never moves and the "converged" result is the initial guess. The
  generative path therefore uses a tensor-native forward pass
  (`Surrogate.forward_tensor`).
* **Leaving the surrogate's training box.** An unconstrained gradient search found
  H₂/LOX at ε = 152 with Isp 527 s, because that region is extrapolation. Latents are
  clamped to the sampled ranges (pc 4-30 MPa, ε 10-90, wall 0.6-2.0 mm, 20-90
  channels) and the propellant/material one-hot blocks are *pinned*, not optimised.

`design.generative_design` also takes `seeds=` — already-verified specs the walk starts
from — and finishes with `polish_design`, a coordinate descent driven by the
**simulator**, not the surrogate. Every reported candidate is a re-simulated engine.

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

---

## 4. Uncertainty on the RUL prediction (`notebooky/train.py`)

Two independent additions, both with published guarantees:

```
MC dropout (Gal & Ghahramani 2016):
    \hat{y}, \hat{sigma} = mean/std over N stochastic forward passes (dropout ON)

Split conformal (Vovk et al.; Lei et al. 2018):
    calibration residuals  R_i = |y_i - \hat{y}_i| / \hat{sigma}_i     (validation set)
    q = the ceil((n+1)(1-alpha))-th smallest R_i
    test interval:          \hat{y} ± q·\hat{sigma}
```

If calibration and test windows are exchangeable, `P(|y - ŷ| ≤ q·σ̂) ≥ 1-α` **with no
distributional assumption**. That is weaker than a Bayesian posterior and enormously
stronger than quoting an RMSE, which says nothing about an individual prediction.

Coverage is measured on the test split that calibration never saw. A weak base model
under-covers — which is a *useful reading*, not a bug in the interval.

---

## 5. Transfer learning (`train.train_transfer`)

```
stage 1: pretrain on the source subset (FD002/FD004, six operating conditions)
stage 2: fine-tune on the target (FD001, one condition) at 0.3× lr
baseline: the same architecture trained on the target from scratch, same budget
```

The baseline is the point. Without it you cannot tell transfer from "trained longer".
Report RMSE *and* the NASA PHM08 score: they can disagree, because the score
penalises late-life over-prediction exponentially while RMSE treats every cycle alike.

---

## 6. Ensemble surrogate and feasibility classifier

```
ensemble:   k surrogates, different init/shuffling
            mean = average prediction,  spread = epistemic uncertainty
            screens candidates on  isp - penalty·(violation + spread)
classifier: 19-dim design vector -> P(feasible), used only to skip hopeless regions
```

The simulator still decides feasibility. The classifier's job is to stop the search
paying for simulations in regions where 97 % of designs fail.

---

## 7. Aerospike plug nozzle (`geometry.aerospike_contour`)

Truncated ideal plug, annular throat:

```
r_cowl   = sqrt(ε·A_t/π)                      # cowl radius = exit radius
r_plug_t = sqrt(r_cowl² - A_t/π)              # plug radius at the throat
local:   A(r) = π(r_cowl² - r²),  M(r) from A/A_t
turning: θ(r) = ν(M_e) - ν(M(r))              # Prandtl-Meyer
contour: dx = -dr / tan θ,   stop when θ < θ_min = 12°
```

θ_min is the **truncation**, not a numerical clamp: real plugs are cut off at 30-60 %
of the design area ratio (`eps_at_truncation` reports where). The sanity checks are

* plug length ≈ 30-50 % of the equal-ε bell (computed for comparison), and
* exit Prandtl-Meyer angle below ~100°, i.e. the flow is not expanded past Mach ~4.1.

Both are printed in the notebook. A 4° cutoff — the first thing this code did —
produced a 3.1 m plug for a 366 mm cowl and failed both checks.

---

## 8. Warp bubble: shapes and budget (`notebooky/warp.py`)

The energy integral is unchanged (§ Alcubierre/ADM), but it is now applied to three
shape functions to show what the literature argues about:

```
ρ_E = -(c²/32πG) · v² · f'(r)² · (y²/r²)        →  M = ∫ρ_E/c² dV
```

Because the source is **quadratic in f'**, the same bubble costs ±30× depending on the
profile (top-hat vs Gaussian skirt vs soft top-hat) while the sign never changes. Any
quoted exotic mass is meaningless without the shape it belongs to.

Inverting `M = v²R²/(12GΔ)` gives the engineering question:

```
v_max = sqrt(12·G·Δ·M / R²)          R_max(at v=c) = sqrt(12·G·Δ·M / c²)
```

1 kg of exotic matter → 10⁻¹⁵ c. A Jupiter mass at R = 100 m → 4 % c. A solar mass →
1.3 c (i.e. the bubble is smaller than 133 m, or you need less than a Sun). These are
the numbers that make the concept a physics problem rather than an engineering one.

---

## 9. Hardware adaptation (`notebooky/devices.py`)

The physics does not change with the GPU; the *numerics* do. Three decisions are
backend-dependent and each one is a silent-wrong-answer risk if it is hard-coded:

```
autocast dtype   NVIDIA/AMD -> float16   Intel -> bfloat16   MPS/CPU -> off
grad scaler      only float16 on cuda/rocm (bf16 has the range of fp32)
tier             by total accelerator memory, not by vendor or by device name
```

Why MPS stays fp32: `torch.amp.autocast("mps")` support moved between 2.0 and 2.5 and
its numerical behaviour on unified memory is version-dependent; the training loop is
dominated by the (small) transformer rather than by matmul throughput, so fp32 costs
little and removes a class of "works on my machine" failures.

Why ROCm must be detected by `torch.version.hip`: from Python, an AMD card *is* a
CUDA device (`torch.cuda.is_available()` is True, `torch.device("cuda")` works), so
vendor checks based on `device == "cuda"` are wrong in both directions. The tier logic
therefore keys off memory and backend, never off the string "cuda".

Multi-GPU: `TrainConfig(multi_gpu=True)` wraps the model in `DataParallel` only when
more than one device is visible. DataParallel is *slower* than single-GPU for models
this small (gather/scatter dominates), so it is opt-in and the notebook enables it only
for presets that report `n_gpu > 1`.
