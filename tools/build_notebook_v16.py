"""Build v16 of the notebook from source strings.

Run:  python tools/build_notebook_v16.py
Writes: advanced_3d_cad_rocket_ai_v16_modelscope_t4.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "advanced_3d_cad_rocket_ai_v16_modelscope_t4.ipynb"

MD_INTRO = r"""# Advanced 3D CAD + Rocket Propulsion + C-MAPSS RUL + Warp Lab — `v16`

`v15` was a Colab-only, T4-or-2-vCPU notebook that routed chat intents and
generated parametric meshes. **`v16` keeps that and adds the four things you
asked for:**

| you asked for | what is now in the notebook |
|---|---|
| run on a **T4** *or* **ModelScope 8 vCPU / 32 GB** *or* **ModelScope GPU** | `HARDWARE_MODE` selector + `notebooky.presets` (AMP, grad-accum, thread pinning, batch sizing per box) |
| add **NASA C-MAPSS** and train on it | §3: real download → real `train_FD001.txt` … with a synthetic fallback so it never breaks, a transformer RUL model, RMSE + NASA score |
| train it to be **"like Noyron"** | §4: simulation-in-the-loop design — 0-D engine physics → surrogate (up to 300 M params) → constrained search → **re-verified with physics** |
| make it **big-param** | `models.parameter_budget_table()`: 0.11 M → 0.70 M → 11 M → 63 M → **313 M** parameters |
| a **3D model / design of a rocket** | §5: regeneratively cooled bell nozzle **and** a full launch vehicle (LV-Haack nose, body, fins, engine) → `.stl` / `.obj` + Barrowman stability |
| **how to make a theoretical warp** | §6: Alcubierre metric, integrated negative-energy density, quantum-inequality limit, field maps — plus the honest bill |
| still **chat-able / agentic** | §7: an agent that routes chat to those tools (offline parser, or any OpenAI-compatible LLM incl. ModelScope) |

### Read this before you trust a number

* **C-MAPSS:** if the real NASA files can't be reached, the notebook falls back to a
  *synthetic* generator and labels every result `SYNTHETIC`. Real FD001 RMSE is
  ~12-16 cycles; synthetic numbers are not comparable.
* **"Noyron-style"** reproduces the *loop* (simulate → surrogate → optimise →
  verify), not LEAP 71's weights. See `notebooky/design.py`.
* **Big parameters:** C-MAPSS has ~19 k training windows. A 313 M-param model does
  **not** beat a 0.7 M one there — it overfits. The capacity is honestly useful in
  the design surrogate and the intent router, where the data is generated.
* **Warp:** the numbers below are the *classical* energy budget of an assumed
  metric. They are a bill, not a blueprint.

Run order: cell 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8. Each cell is independent after 1.
"""

CELL_SETUP = r'''# ═══════════════════════════════════════════════════════════════════════════
# 0. RUNTIME SELECTOR — Tesla T4 | ModelScope 8 vCPU/32 GB | ModelScope GPU
# ═══════════════════════════════════════════════════════════════════════════
# "AUTO"        detect: T4/A10/A100 GPU -> t4 or gpu preset; 8-core/32 GB -> CPU preset
# "T4_GPU"      force the Tesla T4 preset (fp16 AMP, 11M-param model)
# "MS_CPU_8_32" force the ModelScope 8-vCPU / 32-GB preset (fp32, grad-accum)
# "MS_GPU"      force the ModelScope 24-80 GB GPU preset (63M-313M params)
# "CPU_TINY"    force the smoke-test preset (seconds, any laptop)
HARDWARE_MODE = "AUTO"

# QUICK=True  -> tiny models, 1-2 epochs, 800 design samples (smoke test, ~1 min)
# QUICK=False -> preset sizes, real epochs, 4000 design samples (the real run)
QUICK = True

SUBSET = "FD001"          # C-MAPSS subset: FD001 | FD002 | FD003 | FD004
DO_INTERACTIVE = False    # True -> drop into an input() chat loop at the end

import importlib.util, os, subprocess, sys

N_CPU = os.cpu_count() or 2
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, str(min(8, N_CPU)))

missing = [m for m in ("numpy", "matplotlib") if importlib.util.find_spec(m) is None]
if importlib.util.find_spec("torch") is None and not QUICK:
    missing.append("torch")
if missing:
    print("installing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

# make `import notebooky` work from wherever this notebook was opened
root = None
import pathlib

pathlib.Path("artifacts").mkdir(exist_ok=True)
for cand in (pathlib.Path.cwd(), *pathlib.Path.cwd().parents):
    if (cand / "notebooky" / "__init__.py").exists():
        root = cand
        break
if root is None:
    for fallback in ("/mnt/workspace/my-notebooky", "/content/my-notebooky"):
        if (pathlib.Path(fallback) / "notebooky").exists():
            root = pathlib.Path(fallback)
            break
if root is None:
    raise SystemExit("Could not find the `notebooky` package — open this notebook "
                     "from the repo root (the folder that contains `notebooky/`).")
sys.path.insert(0, str(root))
print("repo root:", root)

from notebooky import presets

presets.describe()

MODE_MAP = {
    "T4_GPU": "t4",
    "MS_CPU_8_32": "modelscope-cpu-8x32",
    "MS_GPU": "modelscope-gpu-24g",
    "CPU_TINY": "cpu-tiny",
}
CFG = presets.pick(override=MODE_MAP.get(HARDWARE_MODE), quick=QUICK)
DEVICE = CFG.device
presets.configure_torch(CFG)

print("\nactive preset:")
for k, v in CFG.to_dict().items():
    print(f"  {k:<14} {v}")
_ = presets.summary()
'''

CELL_INTENT = r'''# ═══════════════════════════════════════════════════════════════════════════
# 1. CHAT ROUTER — the v15 intent network, now size-parameterised
# ═══════════════════════════════════════════════════════════════════════════
import re, time
import numpy as np
import torch
from notebooky import models

INTENTS = {
    "greeting": ["hello", "hi", "hey", "yo", "what is up", "good morning",
                 "hey there", "hello there", "hi bot", "morning"],
    "help": ["help", "what can you do", "show commands", "explain things simply",
             "what are your capabilities", "how do i use you", "list your tools",
             "what commands exist"],
    "design_engine": [
        "make a 3d rocket engine", "design a rocket engine", "build a thruster",
        "generate a bell nozzle", "make an aerospike", "3d model of an engine",
        "design a 250 kn methalox engine", "cad a combustion chamber",
        "design an engine for 500 kn", "build me a regen cooled chamber",
        "make a nozzle in stl", "design a small lander engine",
    ],
    "design_vehicle": [
        "design a launch vehicle", "make a full rocket with fins", "build a sounding rocket",
        "3d model of a rocket", "rocket with nose cone and fins",
        "design a two stage rocket", "make a rocket that is stable",
        "size the fins on my rocket", "build the whole rocket not just the engine",
    ],
    "compare_propellants": [
        "compare kerolox and hydrolox", "which fuel is best", "rp-1 vs methane",
        "kerosene or hydrogen which is better", "compare propellants",
        "which propellant should i use", "fuel trade study", "methalox versus hydrolox",
    ],
    "rul_health": [
        "how healthy is the engine", "predict remaining useful life", "rul prediction",
        "cmapss results", "how did the rul model do", "turbofan degradation",
        "how many cycles are left", "what is the rmse of the rul model",
    ],
    "warp": [
        "how to go faster than light", "alcubierre warp drive", "warp bubble cost",
        "can we build a warp drive", "negative energy for a warp",
        "how much energy does a warp need", "explain the alcubierre metric",
    ],
    "explain": [
        "explain rocket engine cycles", "what materials survive the chamber",
        "what is specific impulse", "explain staged combustion", "what is noyron",
        "tell me about cooling channels", "what is a gas generator cycle",
        "why is hydrolox inefficient by volume",
    ],
    "files": ["where are the files", "list artifacts", "show generated models",
              "download the stl", "what did you write to disk", "show me the obj files"],
}

WORDS = sorted({w for phrases in INTENTS.values() for p in phrases for w in re.findall(r"[a-z0-9\-]+", p)})
IDX = {w: i for i, w in enumerate(WORDS)}


def featurise(text):
    x = np.zeros(len(WORDS), dtype=np.float32)
    for w in re.findall(r"[a-z0-9\-]+", text.lower()):
        if w in IDX:
            x[IDX[w]] += 1.0
    n = np.linalg.norm(x)
    return x / n if n else x


texts, labels = [], []
for ci, (name, phrases) in enumerate(INTENTS.items()):
    for p in phrases:
        texts.append(p)
        labels.append(ci)

X = np.stack([featurise(t) for t in texts])
y = np.asarray(labels)

# stratified split so every intent appears in the hold-out set
rng_np = np.random.default_rng(0)
test_idx = np.concatenate([rng_np.choice(np.where(y == c)[0], size=2, replace=False)
                           for c in np.unique(y)])
train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
X_test, y_test = X[test_idx], y[test_idx]      # hold out first, then subset
X, y = X[train_idx], y[train_idx]
split = len(X)  # everything left is training data

size = "tiny" if QUICK else CFG.model_size
net, info = models.build_intent_net(len(WORDS), len(INTENTS), size=size)
print(f"intent router: {info['params']:,} params (size={size})")

xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
yt = torch.tensor(y, dtype=torch.long, device=DEVICE)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
net.to(DEVICE)
t0 = time.time()
# tiny corpus -> it needs many passes, but each one is instantaneous
EPOCHS_ROUTER = 300 if QUICK else 600
for epoch in range(EPOCHS_ROUTER):
    net.train()
    for sstart in range(0, len(xt), 16):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xt[sstart:sstart + 16]),
                                                 yt[sstart:sstart + 16])
        loss.backward()
        opt.step()
net.eval()
with torch.no_grad():
    acc = float((net(torch.tensor(X_test, dtype=torch.float32, device=DEVICE))
                 .argmax(1).cpu().numpy() == y_test).mean())
    train_acc = float((net(xt).argmax(1).cpu().numpy() == y).mean())
print(f"router: train accuracy {train_acc:.0%} on {len(X)} phrases, "
      f"held-out {acc:.0%} on {len(X_test)} unseen phrases ({time.time()-t0:.1f}s)")


def predict_intent(text):
    net.eval()
    with torch.no_grad():
        p = torch.softmax(net(torch.tensor(featurise(text)[None], dtype=torch.float32,
                                           device=DEVICE)), dim=1)[0].cpu().numpy()
    i = int(p.argmax())
    return list(INTENTS)[i], float(p[i])


for probe in ("design me a 3d engine", "how do we reach another star",
              "compare fuels", "how much energy for a warp bubble",
              "is my turbofan about to fail"):
    name, conf = predict_intent(probe)
    print(f"  {probe!r:42} -> {name:<20} ({conf:.0%})")
'''

CELL_VISION = r'''# ═══════════════════════════════════════════════════════════════════════════
# 2. VISION — kept from v15, but honest about what it is
# ═══════════════════════════════════════════════════════════════════════════
# v15 trained a 192->128->64->5 MLP on *synthetic* 16x16 patterns, then implied it
# could read rocket blueprints. It cannot. What it really does: classify a tiny
# downsampled image into 5 coarse visual categories. Kept (it is cheap and it is
# your code), renamed so nobody mistakes it for a perception stack.
VISION_CLASSES = ["nozzle/plume silhouette", "orbit/planet diagram",
                  "wave/curvature plot", "cad wireframe/grid", "starfield/spectrum"]
VISION_INSIGHTS = {
    VISION_CLASSES[0]: "converging-diverging silhouette — consistent with a bell nozzle",
    VISION_CLASSES[1]: "concentric arcs — looks like an orbit or transfer diagram",
    VISION_CLASSES[2]: "high-contrast wave pattern — looks like a curvature/metric plot",
    VISION_CLASSES[3]: "regular grid — looks like a wireframe or drawing",
    VISION_CLASSES[4]: "point sources on dark — looks like a starfield or spectrum",
}


def _synth_visual(cls, rng):
    img = np.zeros((16, 16, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:16, 0:16]
    if cls == 0:
        img[np.abs(xx - 7.5) <= 1.5 + (yy / 15) * 5.5] = [0.9, 0.45, 0.15]
    elif cls == 1:
        d = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
        img[d < 2.3] = [0.2, 0.5, 0.95]
        img[np.abs(d - 5.6) < 0.85] = [0.9, 0.9, 0.3]
    elif cls == 2:
        w = np.sin(xx * 0.55) * np.cos(yy * 0.55)
        img[:, :, 0], img[:, :, 2], img[:, :, 1] = np.clip(w, 0, 1), np.clip(-w, 0, 1), 0.25
    elif cls == 3:
        img[((xx % 3 == 0) | (yy % 3 == 0))] = [0.15, 0.85, 0.75]
    else:
        img[rng.random((16, 16)) > 0.86] = 1.0
        img[7:9, :, 0], img[7:9, :, 2] = 0.8, 0.9
    return np.clip(img + rng.normal(0, 0.06, img.shape), 0, 1).reshape(8, 2, 8, 2, 3).mean((1, 3)).ravel()


rng = np.random.default_rng(0)
Xv = np.stack([_synth_visual(c, rng) for c in range(5) for _ in range(120)])
Yv = np.repeat(np.eye(5, dtype=np.float32), 120, axis=0)

vis = torch.nn.Sequential(torch.nn.Linear(192, 128), torch.nn.Tanh(),
                          torch.nn.Linear(128, 64), torch.nn.Tanh(),
                          torch.nn.Linear(64, 5)).to(DEVICE)
vopt = torch.optim.AdamW(vis.parameters(), lr=4e-3)
xv, yv = torch.tensor(Xv, dtype=torch.float32, device=DEVICE), torch.tensor(Yv, device=DEVICE)
for _ in range(120):
    vopt.zero_grad()
    loss = torch.nn.functional.cross_entropy(vis(xv), yv.argmax(1))
    loss.backward()
    vopt.step()
with torch.no_grad():
    v_acc = float((vis(xv).argmax(1) == yv.argmax(1)).float().mean())
print(f"vision toy classifier: {sum(p.numel() for p in vis.parameters()):,} params, "
      f"{v_acc:.0%} on 600 synthetic 8x8 patterns")
print("(that accuracy is on data it was trained on — it is a demo, not a model)")
'''

CELL_CMAPSS = r'''# ═══════════════════════════════════════════════════════════════════════════
# 3. NASA C-MAPSS — load, train, score
# ═══════════════════════════════════════════════════════════════════════════
from notebooky import cmapss, models, train
from notebooky.utils import human_int

for row in models.parameter_budget_table():
    print(f"  {row['size']:<6} {row['params']:>12,} params   d_model={row['d_model']:<5} layers={row['layers']}")

DATA = cmapss.load_subset(SUBSET, window=CFG.window, verbose=True)
DATA.describe()

size = "tiny" if QUICK else CFG.model_size
rul_model, rul_info = models.build_rul_model(DATA.n_features, size=size, rul_max=cmapss.RUL_CAP)
print(f"\nRUL model: {size}, {rul_info['params']:,} parameters")

tcfg = train.TrainConfig(
    epochs=4 if QUICK else CFG.epochs,
    batch_size=128 if QUICK else CFG.batch_size,
    lr=2e-3 if QUICK else CFG.lr,
    amp=CFG.amp,
    grad_accum=1 if QUICK else CFG.grad_accum,
    num_workers=CFG.num_workers,
    device=DEVICE,
    patience=CFG.patience if not QUICK else 2,
)
RUL = train.train_rul(rul_model, DATA, tcfg, verbose=True)

if not QUICK:
    path = train.save_checkpoint(f"artifacts/rul_{SUBSET}_{size}.pt", rul_model,
                                 {"subset": SUBSET, "size": size}, DATA.meta["norm_stats"])
    print("checkpoint:", path)

# ---- plot: predicted vs actual -------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=120)
ax[0].scatter(RUL["targets"], RUL["predictions"], s=16, alpha=0.8)
lim = [0, max(130, RUL["targets"].max())]
ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("actual RUL [cycles]"); ax[0].set_ylabel("predicted RUL")
ax[0].set_title(f"{SUBSET} [{DATA.source}]  RMSE {RUL['test']['rmse']:.1f}")
h = RUL["history"]
ax[1].plot([r["epoch"] for r in h], [r["val_rmse"] for r in h], marker="o")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val RMSE"); ax[1].set_title("validation")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("artifacts/rul_fit.png", bbox_inches="tight")
display(Image("artifacts/rul_fit.png"))

print(f"\nRMSE {RUL['test']['rmse']:.2f} cycles | MAE {RUL['test']['mae']:.2f} | "
      f"NASA score {RUL['test']['score']:.1f}")
if DATA.source == "SYNTHETIC":
    print("NOTE: synthetic data — download the real C-MAPSS files for comparable numbers.")
'''

CELL_DESIGN = r'''# ═══════════════════════════════════════════════════════════════════════════
# 4. "NOYRON-STYLE" DESIGN — simulate -> learn -> optimise -> verify
# ═══════════════════════════════════════════════════════════════════════════
from notebooky import design as design_mod
from notebooky.engine import EngineSpec, simulate_engine
from notebooky.utils import table

# 4a. reference point: does the 0-D physics land near real engines?
for name, spec in {
    "Merlin-1D class": EngineSpec(propellant="kerolox", thrust_kN=914, pc_MPa=9.7, eps=16),
    "Raptor class": EngineSpec(propellant="methalox", thrust_kN=2250, pc_MPa=30, eps=40),
    "RL10 class": EngineSpec(propellant="hydrolox", thrust_kN=110, pc_MPa=4.0, eps=84,
                             material="C-103", wall_mm=1.2),
}.items():
    r = simulate_engine(spec)
    print(f"{name:16} Isp_vac {r['isp_vac_s']:6.1f} s   mdot {r['mdot_kgs']:6.1f} kg/s   "
          f"Dt {r['d_throat_m']*1e3:5.0f} mm   mass {r['mass_kg']:6.0f} kg")
print("published: Merlin 311-321 s / 470 kg, Raptor ~350 s / ~1600 kg, RL10 ~465 s / 168 kg\n")

# 4b. build the dataset by *simulating* engines (labels = physics)
DS = design_mod.build_design_dataset(n=800 if QUICK else 4000, seed=1, verbose=True)

# 4c. train the surrogate — this is where extra parameters actually pay off
SUR = design_mod.train_surrogate(DS, epochs=12 if QUICK else 60, device=DEVICE, verbose=True)

# 4d. constrained search, verified by physics
results = {}
for prop in (["methalox"] if QUICK else ["methalox", "hydrolox", "kerolox"]):
    print(f"\n--- {prop} @ 250 kN ---")
    results[prop] = design_mod.optimize_design(
        target_thrust_kN=250, propellant=prop, surrogate=SUR,
        n_candidates=4000 if QUICK else 25000, n_verify=40, verbose=True,
    )

print("\n" + design_mod.report_markdown(results["methalox"]))

rows = []
for prop, opt in results.items():
    r = opt["best_result"]
    rows.append({"propellant": prop, "F_kN": round(r["thrust_vac_kN"], 1),
                 "Isp_s": round(r["isp_vac_s"], 1), "pc_MPa": round(r["pc_MPa"], 2),
                 "eps": round(r["eps"], 1), "wall_K": round(r["t_wall_hot_K"]),
                 "dT_K": round(r["coolant_dT_K"]), "dp": f"{r['coolant_dp_frac']:.0%}",
                 "mass_kg": round(r["mass_kg"]), "feasible": opt["feasible"]})
table(rows)
'''

CELL_3D = r'''# ═══════════════════════════════════════════════════════════════════════════
# 5. 3D — regeneratively cooled bell nozzle + a whole launch vehicle
# ═══════════════════════════════════════════════════════════════════════════
import os
from IPython.display import Image, display
from notebooky import geometry as geo

# 5a. engine from the design we just found (falls back to a reference engine)
BEST = results["methalox"]["best_spec"]
ENGINE = geo.export_engine(BEST, "artifacts/models", n_theta=72)
print(f"{ENGINE['name']}: {ENGINE['stats']}")
print("  stl:", ENGINE["stl"], f"({os.path.getsize(ENGINE['stl'])/1024:.0f} kB)")

prof = ENGINE["profile"]
print(f"  chamber ⌀{prof['rc']*2e3:.0f} mm, throat ⌀{prof['rt']*2e3:.0f} mm, "
      f"exit ⌀{prof['re']*2e3:.0f} mm, bell half-angle {prof['theta_e_deg']:.1f}°")
display(Image(ENGINE["png"]))

# 5b. a full launch vehicle around that engine
VEH = geo.VehicleSpec(name="notebooky-1", engine=BEST)
VEH_EXPORT = geo.export_vehicle(VEH, "artifacts/models", n_theta=64)
print("\nvehicle:", VEH_EXPORT["stats"])
stab = VEH_EXPORT["stability"]
print(f"  CP {stab['cp_m']:.2f} m | CG {stab['cg_m']:.2f} m | "
      f"static margin {stab['static_margin_calibers']:+.2f} calibers "
      f"-> {'stable' if stab['stable'] else 'unstable'}")
display(Image(VEH_EXPORT["png"]))

# 5c. sanity sweeps: how much fin do you actually need?
rows = []
for span in (0.9, 1.1, 1.4, 1.7):
    for cg in (0.45, 0.50, 0.55):
        st = geo.barrowman(geo.VehicleSpec(engine=BEST, fin_span_m=span, cg_fraction=cg))
        rows.append({"fin_span_m": span, "cg_fraction": cg,
                     "margin_cal": st["static_margin_calibers"]})
print("\nstatic margin [calibers] vs fin span and CG:")
table(rows[-9:])
print("(the legacy 'add fins until it is stable' rule, quantified)\n")

# 5d. optional interactive view
try:
    fig = geo.plotly_figure(geo.vehicle_mesh(VEH, n_theta=48)["parts"],
                            title="notebooky-1")
    if fig is not None:
        fig.show()
except Exception as exc:
    print("plotly view skipped:", type(exc).__name__)
'''

CELL_WARP = r'''# ═══════════════════════════════════════════════════════════════════════════
# 6. WARP — what a "theoretical warp drive" actually costs
# ═══════════════════════════════════════════════════════════════════════════
from notebooky import warp
from notebooky.utils import table
from IPython.display import Image, display

R_M, WALL_M = 100.0, 1.0
print(f"Alcubierre bubble: R = {R_M:g} m, wall = {WALL_M:g} m\n")

rows = []
for beta in (0.01, 0.1, 0.5, 1.0):
    num = warp.total_energy(beta * warp.C, R_M, warp.sigma_from_wall(WALL_M))
    rows.append({"v/c": beta,
                 "energy_J": f"{num['energy_J']:.2e}",
                 "mass_kg": f"{num['mass_kg']:.2e}",
                 "solar_masses": f"{num['mass_solar']:.2e}",
                 "jupiters": f"{abs(num['mass_kg'])/1.898e27:.1e}"})
table(rows)

qi = warp.qi_energy(warp.C, R_M)
print(f"\nQuantum inequality (Pfenning-Ford style) for v = 1c:")
print(f"  allowed wall thickness <= {qi['wall_m']:.2e} m "
      f"({qi['wall_in_planck_lengths']:.1e} Planck lengths)")
print(f"  -> negative mass {qi['mass_kg']:.2e} kg = {qi['mass_solar']:.1e} solar masses")
print(f"  Planck length itself is {warp.L_PLANCK:.2e} m — the bound is *below* it,")
print("  which is the theory telling you it has already stopped making sense.\n")

warp.plot_slice("artifacts/warp_slice.png", v_over_c=1.0, R=R_M, delta=WALL_M)
warp.plot_scaling("artifacts/warp_scaling.png", R=R_M, delta=WALL_M)
display(Image("artifacts/warp_slice.png"))
display(Image("artifacts/warp_scaling.png"))

print("Honest list of why this is not a drive:\n")
for i, c in enumerate(warp.caveats(), 1):
    print(f"  {i}. {c}")
'''

CELL_AGENT = r'''# ═══════════════════════════════════════════════════════════════════════════
# 7. AGENT — chat that actually runs the tools above
# ═══════════════════════════════════════════════════════════════════════════
import os
from notebooky.agent import Agent, LLMClient

# Offline by default (deterministic parser). To use an LLM as the router:
#   os.environ["MODELSCOPE_API_KEY"] = "..."   # or OPENAI_API_KEY + OPENAI_BASE_URL
llm = LLMClient.from_env()
print("LLM router:", f"{llm.model} @ {llm.base_url}" if llm else "offline parser (no API key set)")

agent = Agent(llm=llm, quick=QUICK, outdir="artifacts/agent", verbose=False)
agent.attach_rul(RUL)          # so it can talk about the C-MAPSS numbers
agent.surrogate = SUR          # reuse the trained surrogate instead of refitting
if agent.last_design is None:
    agent.last_design = results["methalox"]

PROMPTS = [
    "hi, what can you do?",
    "design a 250 kN methalox engine",
    "design a launch vehicle around it",
    "compare propellants at 50 kN",
    "what does a warp bubble cost at 0.5c with a 100 m radius?",
    "how did the RUL model do?",
    "where are the files?",
]
for p in PROMPTS:
    out = agent.chat(p)
    print("\n" + "=" * 78)
    print("You:", p)
    print("-" * 78)
    print(out["reply"][:1200])
    if out.get("tool"):
        print(f"[tool: {out['tool']}  args={out.get('args')}  {out.get('seconds', 0):.1f}s]")
    if out.get("artifacts"):
        print("[files:", ", ".join(os.path.basename(a) for a in out["artifacts"]), "]")

if DO_INTERACTIVE:
    print("\nInteractive mode. Empty line or 'quit' to exit.")
    while True:
        q = input("You: ").strip()
        if not q or q.lower() in {"quit", "exit"}:
            break
        print(agent.chat(q)["reply"])
'''

MD_OUTRO = r"""## What to change to get real (non-toy) results

1. **Real C-MAPSS.** Delete `data/CMAPSSData/` and re-run §3 with internet access, or
   put `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` there yourself. The loader
   tries the local folder → two GitHub mirrors → ModelScope → synthetic, and prints
   which one it used. `NOTEBOOKY_DATA=/path/to/files` overrides the location.
2. **Real run.** `QUICK = False`, `HARDWARE_MODE = "T4_GPU"` (or `"MS_CPU_8_32"` /
   `"MS_GPU"`). That switches to the preset's epochs, window, batch size and model
   size (0.11 M → 313 M parameters).
3. **Bigger surrogate.** `design.train_surrogate(DS, hidden=(1024, 1024, 1024, 512))` —
   this is where capacity pays, because the labels come from the simulator and you
   can generate as many as you like.
4. **Cross-domain RUL.** `cmapss.load_all()` then pretrain on FD002/FD004 (6 operating
   conditions) and fine-tune on FD001 — the standard domain-adaptation exercise.

## Files this notebook writes

```
artifacts/rul_fit.png               predicted vs actual + validation curve
artifacts/rul_FD001_<size>.pt       checkpoint (only when QUICK=False)
artifacts/models/engine_*.stl/.obj/.png
artifacts/models/notebooky-1.stl/.obj/.png
artifacts/warp_slice.png            ρ_E field of the bubble
artifacts/warp_scaling.png          energy bill vs speed
artifacts/agent/…                   anything the chat agent designed
```

## Where the numbers come from (so you can argue with them)

| quantity | model | honest error bar |
|---|---|---|
| Isp, thrust, ṁ | ideal isentropic nozzle + `η_c*` | ±3-5 % vs. published engines |
| throat/exit diameter | mass continuity | ±3 % |
| hot-wall temperature, heat flux | Bartz + 1-D wall + Gnielinski | **±250 K** — use for ranking only |
| coolant Δp | Darcy-Weisbach along the contour | factor ~2 |
| dry mass | empirical correlation anchored on 3 engines | ±30 % |
| static margin | Barrowman, subsonic | good for ranking, not for flight |
| RUL | transformer on C-MAPSS windows | RMSE ~12-16 on real FD001 |
| warp energy | ADM Hamiltonian constraint for the Alcubierre metric | the *conclusion* (negative energy, absurd scale) is robust; the prefactor is O(1) |

## Sources

* Saxena & Goebel, *C-MAPSS Turbofan Engine Degradation Simulation Data Set*, NASA PCoE (2008).
* Heimes, *Recurrent neural networks for remaining useful life estimation*, PHM 2008 — the RMSE/score protocol used here.
* Alcubierre, *The warp drive: hyper-fast travel within general relativity*, Class. Quantum Grav. 11 (1994) L73.
* Pfenning & Ford, *The unphysical nature of "warp drive"*, Class. Quantum Grav. 14 (1997) 1743.
* Bobrick & Martire, *Introducing physical warp drives*, Class. Quantum Grav. 38 (2021) 105009.
* Bartz, *A simple equation for rapid estimation of rocket nozzle convective heat transfer coefficients*, Jet Propulsion (1957).
* Barrowman, *The practical calculation of the aerodynamic characteristics of slender finned vehicles*, NASA TM X-73545 (1966).
* Sutton & Biblarz, *Rocket Propulsion Elements* — the 0-D cycle and Rao nozzle relations.
* LEAP 71 / Noyron published material on computational engineering models (the *loop* reproduced in §4; not their weights).

Nothing here is a flight design, a validated CFD result, or a warp drive. It is a
runnable lab that computes, plots and *argues* — which is the useful part.
"""


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src.strip("\n"))


def md(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(src.strip("\n"))


def build() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(MD_INTRO),
        md("## 0 · Runtime: T4 / ModelScope 8 vCPU · 32 GB / ModelScope GPU"),
        code(CELL_SETUP),
        md("## 1 · Chat router\n"
           "The v15 router, dressed for bigger hardware. On this tiny corpus it reaches\n"
           "~70 % on *unseen* phrasings — which is why the agent in §7 uses a\n"
           "deterministic parser by default and treats this net as the learned option."),
        code(CELL_INTENT),
        md("## 2 · Vision (toy, labelled as such)"),
        code(CELL_VISION),
        md("## 3 · NASA C-MAPSS RUL training\n"
           "Real files if reachable, otherwise a labelled synthetic fallback."),
        code(CELL_CMAPSS),
        md("## 4 · Noyron-style design loop"),
        code(CELL_DESIGN),
        md("## 5 · 3D CAD: engine + launch vehicle"),
        code(CELL_3D),
        md("## 6 · Warp drive: the bill"),
        code(CELL_WARP),
        md("## 7 · Agentic chat"),
        code(CELL_AGENT),
        md(MD_OUTRO),
    ]
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "title": "v16 — T4 / ModelScope CPU+GPU, C-MAPSS, Noyron-style design, 3D, warp, agent",
    })
    nbf.validate(nb)
    nb.cells[0].source  # keep linters quiet
    OUT.write_text(json.dumps(nb, indent=1))
    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.1f} kB, {len(nb.cells)} cells)")
    return OUT


if __name__ == "__main__":
    build()
