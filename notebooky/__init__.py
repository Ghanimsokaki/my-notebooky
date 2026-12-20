"""notebooky — a small, honest engineering lab in a notebook.

Modules
-------
presets   hardware presets (Tesla T4, ModelScope 8 vCPU / 32 GB, generic GPU)
cmapss    NASA C-MAPSS turbofan degradation data (real download + synthetic fallback)
models    RUL sequence models with parameter-size presets (tiny .. xxl)
train     training/eval loops with AMP, grad accumulation, OOM back-off
engine    0-D rocket engine cycle: combustion -> isentropic nozzle -> regen cooling
design    "Noyron-style" simulation-in-the-loop design: dataset, surrogate, optimiser
geometry  parametric thrust chamber + Rao bell + launch-vehicle mesh -> STL / OBJ
warp      Alcubierre metric, energy density, quantum-inequality estimate
agent     chat-able agentic loop (ModelScope / OpenAI-compatible / offline planner)

Everything except the deep-learning paths runs with numpy alone; the ML paths
need torch. Nothing in here is a claim of a working warp drive or a rocket that
has flown — see docs/physics.md for what is modelled and what is hand-waved.
"""

__version__ = "0.1.0"

__all__ = [
    "presets",
    "utils",
    "cmapss",
    "models",
    "train",
    "engine",
    "design",
    "geometry",
    "warp",
    "agent",
]
