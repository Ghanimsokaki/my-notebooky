"""A chat-able, tool-using agent for this lab.

Two brains, one interface
-------------------------
* **Offline planner** (default): a deterministic intent parser. No API key, no
  network, no GPU. It reads numbers out of the sentence ("make me a 250 kN
  methalox engine", "warp at 0.3c with a 50 m bubble") and calls the real
  numerical modules.
* **LLM planner** (optional): any OpenAI-compatible chat endpoint — including
  ModelScope's ``https://api-inference.modelscope.cn/v1`` — driving the same
  tools through a JSON tool-call protocol, with the numeric results fed back.

Either way the *numbers* come from :mod:`notebooky.engine`,
:mod:`notebooky.geometry`, :mod:`notebooky.warp` and :mod:`notebooky.train`.
The language model only chooses which tool to run and how to phrase the answer;
it is never the source of a number. That is the whole point of an agentic lab:
the model orchestrates, physics answers.

Usage
-----
>>> agent = Agent()
>>> agent.chat("design a 250 kN methalox engine")          # offline
>>> agent.chat("what does the warp drive cost at 0.5c?")
>>> agent.llm = LLMClient.from_env()                       # optional upgrade
>>> agent.chat("compare kerolox and hydrolox for 50 kN")
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import design as design_mod
from . import engine as engine_mod
from . import geometry as geo_mod
from . import warp as warp_mod
from .utils import ARTIFACT_DIR, ensure_dir, human_int

# --------------------------------------------------------------------------- #
# knowledge base (short, written answers — no scraping, no hallucinated specs)
# --------------------------------------------------------------------------- #
KNOWLEDGE: dict[str, str] = {
    "propellants": (
        "Chemical propellant families, in one line each. **Kerolox** (RP-1/LOX): dense, "
        "cheap, Isp_vac 300-315 s, cokes in regen channels. **Methalox** (CH4/LOX): "
        "Isp 340-360 s, clean-burning, cryogenic (111 K), the current default for reuse. "
        "**Hydrolox** (H2/LOX): Isp 440-465 s, very low density so tanks are huge. "
        "**Hypergolics** (N2O4/UDMH, MMH): storable, ignite on contact, toxic. "
        "**Solids** (APCP): simple, high thrust, no throttle, Isp 250-270 s. "
        "**Green** (AF-M315E, HTP, N2O): lower toxicity storable alternatives. "
        "**Electric** (Xe, Kr, Ar, Bi): Isp 1500-4000+ s at millinewtons. "
        "**Nuclear thermal** (H2 through a reactor): Isp 800-1000 s."
    ),
    "cycles": (
        "Engine cycles. **Gas generator**: a small burner drives the turbine and dumps "
        "overboard — simple, ~3-5 % Isp loss. **Expander**: propellant vapour drives the "
        "turbine, no dump, thrust-limited by heat pickup (RL10). **Staged combustion**: "
        "all flow goes through the preburner into the chamber — highest performance, "
        "harsh turbine conditions. **Full-flow staged combustion (FFSC)**: separate fuel- "
        "and oxidiser-rich preburners, both pumps driven, nothing dumped (Raptor). "
        "**Pressure-fed**: no pumps, heavy tanks, used on landers and upper stages."
    ),
    "nozzles": (
        "**Bell (Rao) nozzle**: 98-99 % of ideal thrust, compact, what nearly everyone "
        "flies — the profile in `notebooky.geometry` is Rao's parabolic approximation "
        "(θn = 30°, θe from the area ratio, 80-90 % bell). **Aerospike**: altitude-"
        "compensating, no fixed exit, heavy and hard to cool. **Expanding/plug**: same "
        "idea, different plumbing. **Conical**: cheap, ~2 % worse than a bell."
    ),
    "materials": (
        "Hot-side materials. **GRCop-42 / GRCop-84** (Cu-Cr-Nb): k ≈ 300-350 W/m·K, "
        "usable to ~900 K, the standard printed liner. **CuCrZr**: similar, older. "
        "**Inconel 718 / Haynes 282**: strong to 1000-1150 K, k ≈ 11 W/m·K so they run "
        "hot. **C-103 niobium**: 1600 K, used for radiatively cooled nozzles. "
        "**C/C-SiC**: 1900 K, oxidises unless coated. **Aluminium** melts at 933 K — "
        "never a bare chamber wall."
    ),
    "rul": (
        "The C-MAPSS task is **Remaining Useful Life** regression: given a window of "
        "sensor history from a turbofan, predict cycles-to-failure. The literature "
        "targets for FD001 are RMSE ≈ 12-16 cycles; the asymmetric NASA score punishes "
        "late predictions harder than early ones (late = you flew a failing engine)."
    ),
    "noyron": (
        "Noyron (LEAP 71) is a *computational engineering model*: physics solvers "
        "inside a learned loop that proposes geometry and has every proposal verified "
        "by simulation, which is how they produced a printed, regen-cooled chamber. "
        "There is no public weights file. `notebooky.design` reproduces the *loop* — "
        "sample, simulate, fit a surrogate, optimise, re-verify — with the 0-D physics "
        "in `notebooky.engine`. Different solver, same recipe."
    ),
    "warp": (
        "Alcubierre (1994): a metric that contracts space in front of a bubble and "
        "expands it behind, letting the bubble's *coordinate* speed exceed c while the "
        "ship is in free fall. It needs negative energy density, and the bill is "
        "absurd: ~0.4 solar masses for R = 100 m at 1c with a 1 m wall, and the "
        "quantum inequality forces walls thinner than a Planck length, which pushes the "
        "estimate past 10^73 kg. Run `agent.chat('warp at 1c')` for the numbers."
    ),
    "stability": (
        "Rocket stability is Barrowman: sum CNα·x over nose and fins to get the centre "
        "of pressure, compare with the centre of gravity, and divide by body diameter "
        "to get static margin in calibers. 1-2 calibers is the sounding-rocket target; "
        "negative margin tumbles."
    ),
    "datasets": (
        "Two datasets do the work here. **NASA C-MAPSS** (turbofan run-to-failure, "
        "FD001-FD004) trains the RUL model. **Simulation-generated engine designs** "
        "(from `notebooky.engine`) train the design surrogate — that second one is "
        "synthetic on purpose: the labels *are* physics."
    ),
}

TOPIC_ALIASES = {
    "propellant": "propellants", "fuel": "propellants", "kerosene": "propellants",
    "methane": "propellants", "hydrogen": "propellants", "hydrazine": "propellants",
    "cycle": "cycles", "staged": "cycles", "expander": "cycles", "raptor": "cycles",
    "nozzle": "nozzles", "bell": "nozzles", "aerospike": "nozzles",
    "material": "materials", "alloy": "materials", "cooling": "materials",
    "rul": "rul", "cmapss": "rul", "turbofan": "rul", "remaining": "rul",
    "noyron": "noyron", "leap": "noyron", "surrogate": "noyron",
    "warp": "warp", "alcubierre": "warp", "spacetime": "warp", "faster": "warp",
    "stability": "stability", "barrowman": "stability", "fin": "stability",
    "dataset": "datasets", "data": "datasets",
}


# --------------------------------------------------------------------------- #
# optional LLM client (OpenAI-compatible: ModelScope, vLLM, OpenAI, Ollama)
# --------------------------------------------------------------------------- #
@dataclass
class LLMClient:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    timeout: int = 90

    @classmethod
    def from_env(cls, model: str | None = None) -> "LLMClient | None":
        """Build a client from environment variables, or ``None`` if unconfigured.

        Recognised variables:
        ``MODELSCOPE_API_KEY`` / ``MODELSCOPE_SDK_TOKEN`` (base URL defaults to
        ModelScope's inference endpoint) or ``OPENAI_API_KEY`` + ``OPENAI_BASE_URL``.
        """
        ms_key = os.environ.get("MODELSCOPE_API_KEY") or os.environ.get("MODELSCOPE_SDK_TOKEN")
        if ms_key:
            return cls(
                base_url=os.environ.get("MODELSCOPE_BASE_URL", "https://api-inference.modelscope.cn/v1"),
                api_key=ms_key,
                model=model or os.environ.get("MODELSCOPE_MODEL", "Qwen/Qwen2.5-72B-Instruct"),
            )
        oa_key = os.environ.get("OPENAI_API_KEY")
        if oa_key:
            return cls(
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key=oa_key,
                model=model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            )
        return None

    def chat(self, messages: list[dict], max_tokens: int = 900) -> str:
        import urllib.error
        import urllib.request

        url = self.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
            return payload["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"LLM request failed ({type(exc).__name__}: {exc})") from exc


# --------------------------------------------------------------------------- #
# numeric helpers for the offline parser
# --------------------------------------------------------------------------- #
def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text)]


def _find_thrust(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(kn|kilonewton|n\b|mn|newton)", text, re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("mn") or unit == "mn":
        return val * 1e3
    if unit.startswith("kn") or unit.startswith("kilo"):
        return val
    if unit == "n" or unit.startswith("newton"):
        return val / 1e3
    return val


def _find_beta(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times|\s)?\s*(?:the\s+)?(?:speed\s+of\s+light|c\b)", text)
    if m:
        return float(m.group(1))
    m = re.search(r"(?:beta|v/c)\s*=?\s*(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def _find_radius(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(km|kilometre|kilometer|m|meter|metre)\b", text, re.I)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2).lower()
    return val * 1000.0 if unit.startswith("k") else val


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
@dataclass
class ToolResult:
    text: str
    artifacts: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)


class Agent:
    """The chat agent. Holds a surrogate, any trained RUL result, and memory."""

    def __init__(self, llm: LLMClient | None = None, outdir: str | None = None,
                 quick: bool = True, verbose: bool = True):
        self.llm = llm if llm is not None else LLMClient.from_env()
        self.outdir = ensure_dir(outdir or (ARTIFACT_DIR / "agent"))
        self.quick = quick
        self.verbose = verbose
        self.history: list[dict] = []
        self.surrogate = None
        self.rul_result: dict | None = None
        self.last_design: dict | None = None
        self.last_vehicle: dict | None = None
        self.tools: dict[str, Callable[..., ToolResult]] = {
            "design_engine": self.design_engine,
            "design_vehicle": self.design_vehicle,
            "warp_estimate": self.warp_estimate,
            "predict_rul": self.predict_rul,
            "explain": self.explain,
            "compare_propellants": self.compare_propellants,
            "list_artifacts": self.list_artifacts,
            "help": self.help,
        }

    # ---------------- tool: engine design --------------------------------
    def design_engine(self, thrust_kN: float = 250.0, propellant: str = "methalox",
                      material: str = "GRCop-42", make_3d: bool = True,
                      n_candidates: int = 12000) -> ToolResult:
        if self.surrogate is None:
            n = 900 if self.quick else 2600
            ds = design_mod.build_design_dataset(n=n, seed=1, verbose=self.verbose)
            self.surrogate = design_mod.train_surrogate(
                ds, epochs=20 if self.quick else 60, verbose=self.verbose)
        opt = design_mod.optimize_design(
            target_thrust_kN=float(thrust_kN), propellant=propellant, material=material,
            surrogate=self.surrogate, n_candidates=n_candidates, n_verify=40,
            verbose=self.verbose,
        )
        self.last_design = opt
        report = design_mod.report_markdown(opt)
        artifacts: list[str] = []
        if make_3d:
            exp = geo_mod.export_engine(opt["best_spec"], self.outdir, n_theta=64)
            artifacts = [p for p in (exp["stl"], exp["obj"], exp["png"]) if p]
            report += (
                f"\n\n**3D mesh written:** `{os.path.basename(exp['stl'])}` — "
                f"{exp['stats']['n_triangles']:,} triangles, "
                f"{exp['stats']['surface_area_m2']:.2f} m² of surface."
            )
        return ToolResult(report, artifacts, {"opt": opt})

    # ---------------- tool: launch vehicle -------------------------------
    def design_vehicle(self, thrust_kN: float = 250.0, propellant: str = "methalox",
                       diameter_m: float = 1.6, body_length_m: float = 12.0) -> ToolResult:
        spec = engine_mod.EngineSpec(
            propellant=propellant, thrust_kN=float(thrust_kN),
            pc_MPa=8.0 if thrust_kN < 400 else 12.0,
            eps=25.0, wall_mm=0.8, n_channels=120,
        )
        veh = geo_mod.VehicleSpec(
            diameter_m=float(diameter_m), body_length_m=float(body_length_m), engine=spec,
            name=f"notebooky-{int(thrust_kN)}kN",
        )
        st = geo_mod.barrowman(veh)
        exp = geo_mod.export_vehicle(veh, self.outdir, n_theta=64)
        self.last_vehicle = exp
        text = (
            f"**{veh.name}** — {veh.diameter_m:.2f} m diameter, "
            f"{veh.total_length:.1f} m long, {veh.n_fins} fins, one "
            f"{spec.propellant} engine at {thrust_kN:.0f} kN.\n\n"
            f"* Centre of pressure: {st['cp_m']:.2f} m from the nose\n"
            f"* Centre of gravity (assumed {veh.cg_fraction:.0%} of length): {st['cg_m']:.2f} m\n"
            f"* CNα = {st['cn_alpha_per_rad']:.2f} per rad\n"
            f"* **Static margin: {st['static_margin_calibers']:+.2f} calibers** — "
            f"{'stable' if st['stable'] else 'UNSTABLE, enlarge the fins or move mass forward'}\n\n"
            f"Mesh: `{os.path.basename(exp['stl'])}` — {exp['stats']['n_triangles']:,} triangles."
        )
        return ToolResult(text, [p for p in (exp["stl"], exp["png"]) if p], {"vehicle": exp})

    # ---------------- tool: warp ----------------------------------------
    def warp_estimate(self, v_over_c: float = 1.0, radius_m: float = 100.0,
                      wall_m: float = 1.0) -> ToolResult:
        v = float(v_over_c) * warp_mod.C
        num = warp_mod.total_energy(v, float(radius_m), warp_mod.sigma_from_wall(float(wall_m)))
        qi = warp_mod.qi_energy(v, float(radius_m))
        png = warp_mod.plot_slice(
            str(self.outdir / f"warp_{v_over_c:g}c_{int(radius_m)}m.png"),
            v_over_c=float(v_over_c), R=float(radius_m), delta=float(wall_m),
        )
        text = (
            f"**Alcubierre bubble: v = {v_over_c:g}c, R = {radius_m:g} m, wall = {wall_m:g} m**\n\n"
            f"* Integrated energy density: **{num['energy_J']:.2e} J** "
            f"→ **{num['mass_kg']:.2e} kg** of negative mass "
            f"({num['mass_solar']:.2e} solar masses)\n"
            f"* Quantum-inequality wall limit: {qi['wall_m']:.2e} m "
            f"({qi['wall_in_planck_lengths']:.1e} Planck lengths"
            f"{', i.e. below the Planck scale — the classical description has already failed' if qi['sub_planck'] else ''})\n"
            f"* With the wall forced to that limit: **{qi['mass_kg']:.2e} kg** "
            f"({qi['mass_solar']:.1e} M☉), {qi['energy_J']:.1e} J\n\n"
            f"Field map: `{os.path.basename(png)}` (negative-energy torus around the bubble).\n\n"
            + "\n".join(f"* {c}" for c in warp_mod.caveats()[:3])
        )
        return ToolResult(text, [png], {"numeric": num, "qi": qi})

    # ---------------- tool: RUL -----------------------------------------
    def attach_rul(self, result: dict) -> None:
        """Give the agent the metrics from a finished training run."""
        self.rul_result = result

    def predict_rul(self, note: str = "") -> ToolResult:
        if self.rul_result is None:
            return ToolResult(
                "No RUL model is attached yet. Run the C-MAPSS cell "
                "(`notebooky.train.train_rul`) and call `agent.attach_rul(result)` — "
                "then I can talk about RMSE, the NASA score and the worst units."
            )
        r = self.rul_result
        pred, true = np.asarray(r["predictions"]), np.asarray(r["targets"])
        err = pred - true
        worst = np.argsort(-np.abs(err))[:3]
        lines = [
            f"**C-MAPSS {r['subset']} [{r['source']}]** — {human_int(r['params'])} parameters, "
            f"{r['seconds']:.0f} s on {r['device']}.",
            "",
            f"* RMSE {r['test']['rmse']:.2f} cycles",
            f"* MAE {r['test']['mae']:.2f} cycles",
            f"* NASA score {r['test']['score']:.1f}",
            f"* mean signed error {err.mean():+.2f} cycles "
            f"({'late' if err.mean() > 0 else 'early'} predictions on average)",
            "",
            "Worst units (|error| in cycles):",
            *[f"* unit {int(r['units'][i])}: predicted {pred[i]:.0f} vs actual {true[i]:.0f} "
              f"({err[i]:+.0f})" for i in worst],
        ]
        if r.get("source") == "SYNTHETIC":
            lines += ["", "> ⚠️ These numbers come from the synthetic fallback, not the real "
                          "C-MAPSS files. Download the data for a comparable result."]
        return ToolResult("\n".join(lines), [], {"metrics": r["test"]})

    # ---------------- tool: explain -------------------------------------
    def explain(self, topic: str = "") -> ToolResult:
        low = (topic or "").lower()
        for key, entry in KNOWLEDGE.items():
            if key in low:
                return ToolResult(entry, [], {"topic": key})
        for alias, key in TOPIC_ALIASES.items():
            if alias in low:
                return ToolResult(KNOWLEDGE[key], [], {"topic": key})
        return ToolResult(
            "I can explain: " + ", ".join(sorted(KNOWLEDGE)) +
            ". Or ask me to *design* something (engine, vehicle), *estimate* a warp "
            "bubble, or report *RUL* metrics."
        )

    # ---------------- tool: compare -------------------------------------
    def compare_propellants(self, thrust_kN: float = 250.0, eps: float = 40.0) -> ToolResult:
        rows, lines = [], []
        for prop in engine_mod.PROPELLANTS:
            spec = engine_mod.EngineSpec(
                propellant=prop, thrust_kN=float(thrust_kN), pc_MPa=10.0, eps=float(eps),
                material="GRCop-42", wall_mm=0.8, n_channels=140,
                coolant_velocity_target=70.0,
            )
            r = engine_mod.simulate_engine(spec)
            rows.append(r)
            lines.append(
                f"* **{r['propellant_label']}** — Isp {r['isp_vac_s']:.0f} s, "
                f"ṁ {r['mdot_kgs']:.1f} kg/s, Dt {r['d_throat_m']*1e3:.0f} mm, "
                f"De {r['d_exit_m']*1e3:.0f} mm, dry {r['mass_kg']:.0f} kg, "
                f"hot wall {r['t_wall_hot_K']:.0f} K, Δp {r['coolant_dp_frac']:.0%}"
            )
        text = (f"Same thrust ({thrust_kN:.0f} kN) and area ratio (ε={eps:.0f}) at "
                f"pc = 10 MPa:\n\n" + "\n".join(lines) +
                "\n\nHigher Isp wins on mass ratio; higher density wins on tank size. "
                "Hydrolox needs ~3.5× the tank volume of kerolox for the same impulse.")
        return ToolResult(text, [], {"rows": rows})

    # ---------------- tool: help ----------------------------------------
    def help(self) -> ToolResult:
        text = (
            "I am a small engineering lab you can talk to. Everything I tell you comes "
            "from a numerical module, not from memory:\n\n"
            "* **Design an engine** — \"design a 250 kN methalox engine\" → 0-D cycle + "
            "cooling solve, then a surrogate-assisted search, then a 3D mesh (.stl/.obj).\n"
            "* **Design a launch vehicle** — \"design a launch vehicle\" → nose, body, fins "
            "+ Barrowman static margin.\n"
            "* **Compare propellants** — \"compare propellants at 50 kN\".\n"
            "* **Train / report RUL** — the C-MAPSS cell trains the model; ask me "
            "\"how did the RUL model do?\"\n"
            "* **Warp bubble cost** — \"warp at 0.5c with a 100 m radius\".\n"
            "* **Explain** — kerolox, methalox, cycles, nozzles, materials, stability, "
            "Noyron, warp, datasets.\n"
            "* **Files** — \"where are the files?\"\n\n"
            "Set `MODELSCOPE_API_KEY` (or `OPENAI_API_KEY`) and I will route through an "
            "LLM instead of the built-in parser — same tools, nicer prose."
        )
        return ToolResult(text, [], {})

    # ---------------- tool: artifacts -----------------------------------
    def list_artifacts(self) -> ToolResult:
        files = sorted([p for p in self.outdir.rglob("*") if p.is_file()])
        if not files:
            return ToolResult("No artifacts yet — design something first.")
        lines = [f"* `{p.name}` — {p.stat().st_size/1024:.0f} kB" for p in files]
        return ToolResult("Artifacts in `artifacts/agent`:\n\n" + "\n".join(lines),
                          [str(p) for p in files], {})

    # ---------------- routing -------------------------------------------
    def _route(self, text: str) -> tuple[str, dict]:
        """Deterministic intent -> (tool name, kwargs)."""
        t = text.lower()
        thrust = _find_thrust(t)
        beta = _find_beta(t)
        radius = _find_radius(t)

        if any(k in t for k in ("warp", "alcubierre", "negative energy", "faster than light")):
            return "warp_estimate", {
                "v_over_c": beta if beta is not None else 1.0,
                "radius_m": radius if radius is not None else 100.0,
                "wall_m": 1.0,
            }
        if any(k in t for k in ("rul", "remaining useful", "cmapss", "turbofan", "engine health")):
            return "predict_rul", {}
        if any(k in t for k in ("compare", "versus", " vs ")) and any(
                k in t for k in ("propellant", "fuel", "kerolox", "methalox", "hydrolox")):
            return "compare_propellants", {"thrust_kN": thrust or 250.0}
        if any(k in t for k in ("vehicle", "rocket design", "launch vehicle", "full rocket",
                                "fins", "stage")):
            return "design_vehicle", {
                "thrust_kN": thrust or 250.0,
                "propellant": _propellant(t),
            }
        if any(k in t for k in ("design", "engine", "nozzle", "thruster", "build", "make",
                                "cad", "3d model", "mesh", "obj", "stl")) and not any(
                k in t for k in ("warp", "explain", "what is")):
            return "design_engine", {
                "thrust_kN": thrust or 250.0,
                "propellant": _propellant(t),
            }
        if any(k in t for k in ("file", "artifact", "download", "where is")):
            return "list_artifacts", {}
        if any(k in t for k in ("help", "what can you do", "what do you do", "commands",
                                "hello", "hi ", "hey", "who are you")) or t.strip() in {
                "hi", "hello", "hey", "help"}:
            return "help", {}
        return "explain", {"topic": text}

    # ---------------- public chat ---------------------------------------
    def chat(self, text: str, use_llm: bool | None = None) -> dict:
        """One conversational turn. Returns reply text, tool used and artifacts."""
        t0 = time.time()
        self.history.append({"role": "user", "content": text})
        use_llm = (self.llm is not None) if use_llm is None else use_llm

        if use_llm:
            out = self._chat_llm(text)
        else:
            tool, kwargs = self._route(text)
            try:
                res = self.tools[tool](**kwargs)
            except Exception as exc:  # noqa: BLE001 - keep the chat alive
                res = ToolResult(f"`{tool}` failed: {type(exc).__name__}: {exc}")
            out = {
                "reply": res.text,
                "tool": tool,
                "args": kwargs,
                "artifacts": res.artifacts,
                "seconds": time.time() - t0,
            }

        self.history.append({"role": "assistant", "content": out["reply"]})
        return out

    def _chat_llm(self, text: str) -> dict:
        """Ask the LLM to pick a tool; execute it; ask it to summarise the result."""
        specs = self.tool_specs()
        system = (
            "You are the control layer of an engineering lab. You may call exactly one "
            "tool per turn by replying with JSON only: {\"tool\": name, \"args\": {...}}. "
            "If no tool is needed, reply with plain prose. Never invent numbers.\n\n"
            f"Tools:\n{json.dumps(specs, indent=2)}"
        )
        messages = [{"role": "system", "content": system}]
        messages += [{"role": m["role"], "content": m["content"]} for m in self.history[-8:]]

        try:
            raw = self.llm.chat(messages)
        except Exception as exc:  # noqa: BLE001
            tool, kwargs = self._route(text)
            res = self.tools[tool](**kwargs)
            return {"reply": f"(LLM unavailable: {exc})\n\n" + res.text, "tool": tool,
                    "args": kwargs, "artifacts": res.artifacts, "seconds": 0.0}

        call = _extract_call(raw)
        if call is None:
            return {"reply": raw, "tool": None, "args": {}, "artifacts": [], "seconds": 0.0}

        tool = call.get("tool")
        args = call.get("args", {}) or {}
        if tool not in self.tools:
            return {"reply": f"Unknown tool {tool!r}. I have: {sorted(self.tools)}",
                    "tool": None, "args": {}, "artifacts": [], "seconds": 0.0}
        try:
            res = self.tools[tool](**args)
        except Exception as exc:  # noqa: BLE001
            return {"reply": f"Tool {tool} failed: {type(exc).__name__}: {exc}",
                    "tool": tool, "args": args, "artifacts": [], "seconds": 0.0}

        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content":
                "TOOL RESULT (use these numbers verbatim, do not invent any):\n" + res.text},
        ]
        try:
            summary = self.llm.chat(messages)
        except Exception:
            summary = res.text
        return {"reply": summary, "tool": tool, "args": args,
                "artifacts": res.artifacts, "seconds": 0.0}

    # ---------------- tool schema for the LLM ---------------------------
    def tool_specs(self) -> list[dict]:
        return [
            {"name": "design_engine",
             "description": "Design a regeneratively cooled rocket engine and export a 3D mesh.",
             "args": {"thrust_kN": "number, vacuum thrust",
                      "propellant": "kerolox | methalox | hydrolox",
                      "material": "GRCop-42 | CuCrZr | Inconel-718 | Haynes-282 | C-C-SiC",
                      "make_3d": "bool"}},
            {"name": "design_vehicle",
             "description": "Design a whole launch vehicle (nose, body, fins, engine) with "
                            "Barrowman stability.",
             "args": {"thrust_kN": "number", "propellant": "string",
                      "diameter_m": "number", "body_length_m": "number"}},
            {"name": "warp_estimate",
             "description": "Energy cost of an Alcubierre warp bubble.",
             "args": {"v_over_c": "number", "radius_m": "number", "wall_m": "number"}},
            {"name": "predict_rul", "description": "Report the trained C-MAPSS RUL metrics.",
             "args": {}},
            {"name": "explain", "description": "Explain a propulsion/physics topic.",
             "args": {"topic": "string"}},
            {"name": "compare_propellants",
             "description": "Compare propellants at a fixed thrust.",
             "args": {"thrust_kN": "number", "eps": "number"}},
            {"name": "list_artifacts", "description": "List generated files.", "args": {}},
        ]


def _propellant(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("methane", "methalox", "ch4", "raptor")):
        return "methalox"
    if any(k in t for k in ("hydrogen", "hydrolox", "h2", "rl10")):
        return "hydrolox"
    if any(k in t for k in ("kerosene", "kerolox", "rp-1", "rp1", "merlin")):
        return "kerolox"
    return "methalox"


def _extract_call(raw: str) -> dict | None:
    """Pull a {"tool": ..., "args": {...}} object out of a model reply."""
    raw = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = raw.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(raw[start:i + 1])
                    break
    for c in candidates:
        try:
            obj = json.loads(c)
        except Exception:
            continue
        if isinstance(obj, dict) and "tool" in obj:
            return obj
    return None


# --------------------------------------------------------------------------- #
# convenience: a scripted demo used by the notebooks
# --------------------------------------------------------------------------- #
DEMO_PROMPTS = [
    "hi, what can you do?",
    "design a 250 kN methalox engine",
    "make it 3d and show me the mesh",
    "compare propellants at 50 kN",
    "what does a warp bubble cost at 0.5c with a 100 m radius?",
    "how did the RUL model do?",
    "which datasets did you train on?",
]


def demo(agent: Agent | None = None, prompts: list[str] | None = None) -> list[dict]:
    agent = agent or Agent(quick=True, verbose=False)
    outs = []
    for p in (prompts or DEMO_PROMPTS):
        out = agent.chat(p)
        outs.append(out)
        print(f"\n{'='*70}\nYou: {p}\n{'-'*70}\n{out['reply'][:900]}")
        if out.get("tool"):
            print(f"[tool: {out['tool']} {out.get('args')} in {out.get('seconds',0):.1f}s]")
    return outs
