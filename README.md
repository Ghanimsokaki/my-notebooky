# my-notebooky — a runnable engineering lab in a notebook

An upgrade of `advanced_3d_cad_rocket_ai_v15_t4_and_2vcpu.ipynb` into
**`advanced_3d_cad_rocket_ai_v16_modelscope_t4.ipynb`**, plus the small Python
package (`notebooky/`) that does the actual work.

It runs on **a free Tesla T4**, on **ModelScope with 8 vCPU / 32 GB RAM and no
GPU**, or on a **ModelScope GPU box**, from one `HARDWARE_MODE` switch.

```
v15 (yours)                      v16 (this repo)
─────────────────────────────    ────────────────────────────────────────────────
Colab-only, `!pip`, google.colab  every runtime: T4 / ModelScope CPU / ModelScope GPU
2 hard-pinned CPU threads         8-vCPU aware thread + batch + grad-accum presets
intent router (768-384-192)       same idea, size-parameterised up to 313 M params
text → parametric mesh            + NASA C-MAPSS RUL training
                                  + Noyron-style simulate→surrogate→optimise→verify
                                  + a real Rao-bell engine & launch-vehicle mesh
                                  + Alcubierre warp energy budget
                                  + an agent that actually calls all of it
```

Everything numeric comes from code in this repo, and every model is labelled with
what it can and cannot do. Read [Honest expectations](#honest-expectations) before
quoting a number.

---

## Quickstart

```bash
git clone https://github.com/Ghanimsokaki/my-notebooky
cd my-notebooky
pip install -r requirements.txt          # numpy + matplotlib + torch
jupyter lab advanced_3d_cad_rocket_ai_v16_modelscope_t4.ipynb
```

Then pick your runtime in the first code cell:

| where you are | `HARDWARE_MODE` | what you get |
|---|---|---|
| Colab / Kaggle, Tesla T4 | `"AUTO"` or `"T4_GPU"` | fp16 AMP, 11 M-param RUL model, batch 96 |
| ModelScope notebook, 8 vCPU / 32 GB, no GPU | `"AUTO"` or `"MS_CPU_8_32"` | fp32, grad-accum 2, 0.7 M-param model, 4 workers |
| ModelScope GPU (A10/3090/4090) | `"MS_GPU"` | fp16, 63 M-param model, batch 192 |
| A100/H100 80 GB | `"modelscope-gpu-80g"` via `presets.pick(override=...)` | 313 M-param model |
| any laptop, just checking it works | `"CPU_TINY"` | whole notebook in ~1 minute |

`QUICK = True` (default) is a smoke test: tiny models, 3 epochs, 800 simulated
designs. Set `QUICK = False` for the real run.

### On ModelScope specifically

```bash
pip install modelscope          # optional: hub access + dataset snapshot
export MODELSCOPE_API_KEY=...   # optional: lets the chat agent use a Qwen model as router
```

* Put the notebook (and the `notebooky/` folder) in your work directory —
  `/mnt/workspace` on ModelScope Notebook is a good place. The setup cell finds the
  package by walking up from the current directory, and also tries
  `/mnt/workspace/my-notebooky`.
* The 8-vCPU preset sets `OMP/MKL/OPENBLAS_NUM_THREADS` to `min(8, cores)` and uses
  `DataLoader(num_workers=4)`. Nothing is hard-pinned to 2 threads.
* C-MAPSS download: if `raw.githubusercontent.com` is blocked, drop the three
  `train_FD00x.txt` / `test_FD00x.txt` / `RUL_FD00x.txt` files into
  `data/CMAPSSData/` (or set `NOTEBOOKY_DATA=/path/to/files`). Without them the
  notebook uses a **synthetic** stand-in and says so.

---

## What is in the box

| module | what it does |
|---|---|
| `notebooky/presets.py` | hardware detection, presets for T4 / 8×32 / GPU, thread + AMP setup |
| `notebooky/cmapss.py` | C-MAPSS loader: local → GitHub mirrors → ModelScope → synthetic; per-condition normalisation, windows, RUL targets |
| `notebooky/models.py` | RUL transformer + GRU baseline + intent net, sizes `tiny`→`xxl` (0.11 M → **313 M** params, counted on the `meta` device so it costs no RAM) |
| `notebooky/train.py` | training loop: AMP, grad-accum, cosine+warmup, early stop, **CUDA OOM back-off**, RMSE / MAE / NASA score |
| `notebooky/engine.py` | 0-D engine cycle: isentropic nozzle, Bartz heat flux, 1-D wall, Gnielinski coolant, Δp along the contour, mass estimate |
| `notebooky/design.py` | Noyron-style loop: simulate 1000s of engines → train surrogate → constrained search → **verify with physics** |
| `notebooky/geometry.py` | Rao parabolic bell + hollow shell → watertight **STL/OBJ**; LV-Haack nose + body + fins + engine; Barrowman stability |
| `notebooky/warp.py` | Alcubierre energy density (ADM), integrated negative mass, quantum-inequality bound, field maps |
| `notebooky/agent.py` | chat agent: offline intent parser **or** any OpenAI-compatible LLM (incl. ModelScope) calling the same tools |

### Command line

```bash
# train on C-MAPSS with a chosen preset
python scripts/train_cmapss.py --preset modelscope-cpu-8x32 --subset FD001 --epochs 20

# talk to the agent
python scripts/chat.py                       # offline parser
MODELSCOPE_API_KEY=... python scripts/chat.py --llm

# optional Gradio UI (pip install gradio)
python app/gradio_app.py
```

---

## Honest expectations

This is the part most "AI rocket" notebooks skip.

**C-MAPSS numbers.** Published results on FD001 sit at RMSE ≈ 12-16 cycles. You
should land there with `QUICK=False`, the `large`/`xl` preset and ~30 epochs on real
data. If the notebook prints `[SYNTHETIC]`, the RMSE you see is from generated data
and is **not comparable** to the literature — the synthetic stand-in only exists so
the pipeline never dead-ends.

**"Big parameters" on C-MAPSS is mostly theatre.** FD001 has ~20 k training windows
of 15 features. A 313 M-parameter transformer overfits faster and scores worse than
a well-regularised 0.7 M one; the table in the notebook shows all five sizes because
it was asked for, and the notebook trains the size your preset allows. Capacity
actually pays in two places here: the **design surrogate** (labels are generated by a
simulator, so you can make as much data as you want) and the **intent router**.

**"Noyron-style" is the loop, not the weights.** LEAP 71's Noyron is proprietary.
What is reproducible is the architecture: physics solver in the loop, a learned
surrogate to search fast, and every shortlisted design re-checked by the solver.
That is §4 of the notebook, and `design.optimize_design` prints how many candidates
were screened, how many were physics-verified, and how many survived the constraints
(typically 5-20 % of random designs are feasible at all — a real trade-off).

**Engine numbers are a sketch.** Isp/thrust/geometry land within a few percent of
Merlin / Raptor / RL10-class published figures. Hot-wall temperature and heat flux
have ±250 K honest uncertainty; coolant Δp is good to roughly a factor of 2; dry
mass is an empirical correlation (±30 %). Use them to compare designs, not to cut
metal. Full error table in `docs/physics.md`.

**The warp section is a bill, not a blueprint.** For a 100 m bubble at 1c with a 1 m
wall, the notebook integrates the Alcubierre energy density and gets
≈ **−7.7 × 10²⁹ kg** (0.39 solar masses) of negative energy. Apply the quantum
inequality and the allowed wall is ~10⁻⁴⁴ m — below the Planck length, which is the
theory telling you it has stopped being applicable — and the mass runs past 10⁷³ kg.
Published estimates differ by orders of magnitude because they depend on the shape
function; every one of them lands at "astronomically impossible". That is the honest
answer to "how do I make a theoretical warp drive": you solve the metric, you compute
the source term, and you discover the source term is unavailable.

---

## Data

**NASA C-MAPSS** (Saxena & Goebel, PCoE, 2008) — turbofan run-to-failure, four
subsets, 100-260 units each, 21 sensors + 3 operating settings. The loader tries, in
order:

1. `data/CMAPSSData/` or `$NOTEBOOKY_DATA` (local files — nothing is committed here),
2. two GitHub mirrors (verified to exist: `jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction`,
   `edwardzjl/CMAPSSData`),
3. a ModelScope dataset snapshot if `modelscope` is installed,
4. **synthetic C-MAPSS-shaped data**, always labelled `SYNTHETIC`.

**Engine design data** is generated by `notebooky.engine` — the labels *are* physics,
which is why the surrogate can be large without overfitting.

**Text for the intent router** is a small in-repo corpus (v15 streamed Hugging Face
datasets at import time, which breaks offline and slows startup; the streaming path is
still in the git history of v15 if you want it back).

Data files and generated artifacts are git-ignored: `data/`, `artifacts/`, `*.stl`.

---

## Repo layout

```
advanced_3d_cad_rocket_ai_v15_t4_and_2vcpu.ipynb   your original, untouched
advanced_3d_cad_rocket_ai_v16_modelscope_t4.ipynb  the upgrade (8 sections)
notebooky/                                         the package
tools/build_notebook_v16.py                        regenerates the v16 notebook
scripts/train_cmapss.py  scripts/chat.py           CLI entry points
app/gradio_app.py                                  optional chat UI
docs/physics.md                                    derivations, assumptions, error bars
```

## Limitations (read these)

* No CFD, no FEA, no finite-rate chemistry, no turbopump matching, no combustion
  instability. The 0-D model can tell you a design is *implausible*; it cannot
  qualify one.
* The vehicle is a shell with fins — no tank sizing, no staging optimisation, no
  aerodynamics beyond Barrowman.
* The vision cell is a toy trained on synthetic 8×8 patterns; it is kept because it
  was in v15, and it is labelled as a toy in the notebook.
* The agent never invents numbers: it routes to the modules above. If an LLM is
  configured it chooses tools and phrases results, nothing more.
* The warp module solves the classical energy budget of an assumed metric. It is a
  teaching and design-study tool.

## Sources

* Saxena & Goebel, *C-MAPSS Turbofan Engine Degradation Simulation Data Set*, NASA PCoE (2008).
* Heimes, *Recurrent neural networks for remaining useful life estimation*, PHM 2008.
* Alcubierre, *The warp drive: hyper-fast travel within general relativity*, CQG 11 (1994) L73.
* Pfenning & Ford, *The unphysical nature of "warp drive"*, CQG 14 (1997) 1743.
* Bobrick & Martire, *Introducing physical warp drives*, CQG 38 (2021) 105009.
* Bartz, *A simple equation for rapid estimation of rocket nozzle convective heat transfer coefficients* (1957).
* Barrowman, *The practical calculation of the aerodynamic characteristics of slender finned vehicles*, NASA TM X-73545 (1966).
* Sutton & Biblarz, *Rocket Propulsion Elements*.

Apache-2.0, same as the original.
