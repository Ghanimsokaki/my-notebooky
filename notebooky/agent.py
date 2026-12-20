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


def _find_pressure(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mpa|bar\b)", text, re.I)
    if not m:
        return None
    val = float(m.group(1))
    return val * 0.1 if "bar" in m.group(0).lower() else val


def _find_eps(text: str) -> float | None:
    m = re.search(r"(?:eps|epsilon|ε|expansion ratio|area ratio)\s*(?:of|=|≈|~)?\s*(\d+(?:\.\d+)?)",
                  text, re.I)
    return float(m.group(1)) if m else None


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
        self.unc_result: dict | None = None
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
            "audit_design": self.audit_design,
            "uncertainty": self.uncertainty,
            "plan": self.plan,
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
    def attach_uncertainty(self, rep: dict) -> None:
        """Give the agent the calibrated interval report from §4b."""
        self.unc_result = rep

    def uncertainty(self, note: str = "") -> ToolResult:
        """How much to trust one RUL number: MC-dropout spread + conformal q."""
        u = self.unc_result
        if u is None:
            return ToolResult(
                "No uncertainty report attached. Run "
                "`train.uncertainty_report(model, DATA, RUL)` and call "
                "`agent.attach_uncertainty(rep)`."
            )
        inside = u["coverage"] >= u["target_coverage"] - 0.05
        verdict = ("the intervals are calibrated" if inside else
                   "the intervals are too NARROW - do not trust a single point estimate")
        lines = [
            f"**Interval quality:** target {u['target_coverage']:.0%}, achieved "
            f"{u['coverage']:.0%} over {u['n']} test windows -> {verdict}.",
            f"**Width:** a {u['target_coverage']:.0%} interval averages "
            f"+/- {u['mean_width'] / 2.0:.1f} cycles (q = {u['q']:.1f}, "
            f"median sigma {np.median(u['pred_std']):.2f} cycles).",
            f"**Two errors, not one:** point RMSE {u['point_rmse']:.1f} cycles, "
            f"MC-mean RMSE {u['coverage_rmse_tradeoff']:.1f}. The gap is the cost of "
            "averaging over dropout masks.",
            "Practically: quote the maintenance decision as 'RUL = X +/- q.sigma', and "
            "treat the widest-sigma windows as the ones to inspect first.",
        ]
        return ToolResult("\n".join(lines), [], {})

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

    # ---------------- tool: audit / critique + repair --------------------
    def audit_design(self, thrust_kN: float | None = None, propellant: str | None = None,
                     pc_MPa: float | None = None, eps: float | None = None,
                     material: str | None = None, wall_mm: float | None = None,
                     n_channels: int | None = None, coolant_fraction: float | None = None,
                     inherit: bool | None = None, max_repairs: int = 4) -> ToolResult:
        """Critique one design against the physics, then repair it step by step.

        Every "fix" is a real parameter change that is *re-simulated* before it is
        suggested — so the advice is verified, not vibes. This is the honest
        version of v15's "check my theory and tell me what's wrong".
        """
        # Inheritance rule: "audit it" (no numbers at all) audits the engine we just
        # built; "audit a 250 kN engine at 8 MPa" is a *new* engine, so the fields the
        # user did not state fall back to the documented defaults, not to whatever was
        # designed three turns ago.
        if inherit is None:
            inherit = all(v is None for v in (thrust_kN, propellant, pc_MPa, eps,
                                              material, wall_mm, n_channels))
        last = ((self.last_design or {}).get("best_result") or {}) if inherit else {}
        spec = engine_mod.EngineSpec(
            propellant=propellant or last.get("propellant", "methalox"),
            thrust_kN=float(thrust_kN if thrust_kN is not None
                            else last.get("thrust_vac_kN", 250.0)),
            pc_MPa=float(pc_MPa if pc_MPa is not None else last.get("pc_MPa", 8.0)),
            eps=float(eps if eps is not None else last.get("eps", 25.0)),
            material=material or last.get("material", "GRCop-42"),
            wall_mm=float(wall_mm if wall_mm is not None else last.get("wall_mm", 0.8)),
            n_channels=int(n_channels if n_channels is not None
                           else last.get("n_channels", 120)),
            coolant_fraction=float(coolant_fraction if coolant_fraction is not None else 1.0),
        )
        res = engine_mod.simulate_engine(spec)

        def violations(r: dict) -> list[str]:
            return list(r["warnings"])

        def penalty(r: dict) -> float:
            """Severity of the violations, weighted so the wall dominates.

            A repair is only accepted when this *strictly falls* — which stops the
            search accepting a change that keeps every warning but nudges Isp up.
            """
            limit = engine_mod.MATERIALS[r["material"]]["t_limit"]
            p = 40.0 * max(0.0, r["t_wall_hot_K"] / limit - 1.0)
            p += 20.0 * max(0.0, r["coolant_dp_frac"] - 0.50)
            p += 5.0 * max(0.0, r["coolant_dT_K"] - 400.0) / 400.0
            # absolute wall temperature: a 2600 K "fix" is not a fix, even if the
            # material's limit is nominally higher.
            p += 8.0 * max(0.0, r["t_wall_hot_K"] - 1500.0) / 1000.0
            p -= 0.5 * (r["isp_vac_s"] - 300.0) / 100.0
            return p

        applied: list[str] = []
        trail = [(spec, res)]

        # candidate repairs: (label, mutation)
        def mutate(label: str):
            def apply(sp: engine_mod.EngineSpec):
                d = sp.to_dict()
                if label == "lower chamber pressure":
                    d["pc_MPa"] = sp.pc_MPa * 0.75
                elif label == "raise chamber pressure":
                    d["pc_MPa"] = sp.pc_MPa * 1.25
                elif label == "shorten the nozzle (lower ε)":
                    d["eps"] = max(6.0, sp.eps * 0.75)
                elif label == "lengthen the nozzle (higher ε)":
                    d["eps"] = sp.eps * 1.25
                elif label == "thin the liner":
                    d["wall_mm"] = max(0.4, sp.wall_mm * 0.7)
                elif label == "more cooling channels":
                    d["n_channels"] = int(min(400, (sp.n_channels or 120) * 1.5))
                elif label == "more coolant flow":
                    d["coolant_fraction"] = 1.0
                elif label == "faster coolant":
                    d["coolant_velocity_target"] = sp.coolant_velocity_target * 1.3
                elif label == "hotter-capable material":
                    d["material"] = "C-C-SiC" if sp.material != "C-C-SiC" else sp.material
                elif label == "switch to methalox (no coking limit)":
                    d["propellant"] = "methalox"
                return engine_mod.EngineSpec.from_dict(d)
            return apply

        candidates = [
            "lower chamber pressure", "raise chamber pressure",
            "shorten the nozzle (lower ε)", "lengthen the nozzle (higher ε)",
            "thin the liner", "more cooling channels", "more coolant flow",
            "faster coolant", "hotter-capable material",
            "switch to methalox (no coking limit)",
        ]

        used: set[str] = set()
        for _ in range(max_repairs):
            if not res["warnings"]:
                break
            base = penalty(res)
            best = None
            for label in candidates:
                if label in used:
                    continue
                trial = mutate(label)(spec)
                try:
                    r = engine_mod.simulate_engine(trial)
                except Exception:  # noqa: BLE001 - a repair may be unphysical
                    continue
                gain = base - penalty(r)
                if gain > 1e-3 and (best is None or gain > best[0]):
                    best = (gain, label, r, trial)
            if best is None:
                break
            _, label, res, spec = best
            used.add(label)
            applied.append(label)
            trail.append((spec, res))

        bullets = [
            f"**Verdict:** {'PASSES the constraint checks' if not res['warnings'] else 'does NOT close'} "
            f"after {len(applied)} repair step(s).",
            "",
            f"**Start point:** {engine_mod.PROPELLANTS[trail[0][0].propellant]['label']}, "
            f"{trail[0][0].thrust_kN:.0f} kN, pc {trail[0][0].pc_MPa:.1f} MPa, "
            f"ε {trail[0][0].eps:.0f}, {trail[0][0].material}, "
            f"wall {trail[0][0].wall_mm:.1f} mm, {trail[0][0].n_channels or 'auto'} channels",
            f"  → Isp {trail[0][1]['isp_vac_s']:.0f} s, hot wall "
            f"{trail[0][1]['t_wall_hot_K']:.0f} K, Δp "
            f"{trail[0][1]['coolant_dp_frac']:.0%}, ΔT {trail[0][1]['coolant_dT_K']:.0f} K",
            "",
        ]
        if trail[0][1]["warnings"]:
            bullets.append("**Problems found:**")
            bullets += [f"* {w}" for w in trail[0][1]["warnings"]]
            bullets.append("")
        if applied:
            bullets.append("**Repairs applied (each one re-simulated before acceptance):**")
            for i, (label, (sp, r)) in enumerate(zip(applied, trail[1:]), 1):
                bullets.append(
                    f"{i}. {label} → Isp {r['isp_vac_s']:.0f} s, wall "
                    f"{r['t_wall_hot_K']:.0f} K, Δp {r['coolant_dp_frac']:.0%}, "
                    f"ΔT {r['coolant_dT_K']:.0f} K"
                )
            bullets.append("")
        bullets += [
            f"**Final design:** pc {spec.pc_MPa:.1f} MPa, ε {spec.eps:.0f}, "
            f"{spec.material}, wall {spec.wall_mm:.2f} mm, "
            f"{res['n_channels']} channels, Isp {res['isp_vac_s']:.0f} s, "
            f"dry {res['mass_kg']:.0f} kg",
        ]
        if res["warnings"]:
            bullets += ["", "**Still open:** " + "; ".join(res["warnings"]) +
                        " — this needs a different architecture (film cooling, "
                        "higher pump pressure) rather than a parameter tweak."]
        return ToolResult("\n".join(bullets), [], {"final": res, "applied": applied})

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
            "* **Audit a design** — \"audit my 400 kN kerolox engine at 6 MPa\" → finds the "
            "violations and applies *verified* repairs.\n"
            "* **Chain a plan** — \"design a 250 kN methalox engine, then audit it\" → runs "
            "both steps and carries the design forward.\n"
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
        if any(k in t for k in ("audit", "critique", "what is wrong", "what's wrong",
                                "check my design", "fix my", "is my design",
                                "does my engine", "review my")):
            args = {}
            if thrust is not None:
                args["thrust_kN"] = thrust
            if (prop := _propellant(t)) is not None:
                args["propellant"] = prop
            if (pres := _find_pressure(t)) is not None:
                args["pc_MPa"] = pres
            if (eps := _find_eps(t)) is not None:
                args["eps"] = eps
            return "audit_design", args
        if any(k in t for k in ("how sure", "uncertain", "confidence", "conformal",
                                "coverage", "error bar", "interval")):
            return "uncertainty", {}
        if any(k in t for k in ("rul", "remaining useful", "cmapss", "turbofan", "engine health")):
            return "predict_rul", {}
        if any(k in t for k in ("compare", "versus", " vs ")) and any(
                k in t for k in ("propellant", "fuel", "kerolox", "methalox", "hydrolox")):
            return "compare_propellants", {"thrust_kN": thrust or 250.0}
        if any(k in t for k in ("vehicle", "rocket design", "launch vehicle", "full rocket",
                                "fins", "stage")):
            return "design_vehicle", {
                "thrust_kN": thrust or (self.last_design or {}).get("target_thrust_kN", 250.0),
                "propellant": _propellant(t) or "methalox",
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

    # ---------------- self-check -----------------------------------------
    _SANITY = {
        # propellant -> (min isp, max isp) in vacuum [s]
        "kerolox": (250.0, 350.0),
        "methalox": (280.0, 400.0),
        "hydrolox": (330.0, 480.0),
    }

    def self_check(self, tool: str, kwargs: dict, res: ToolResult) -> list[str]:
        """Flag numbers that cannot be right, *after* the tool has run.

        This is the cheap half of self-critique: the tools own the physics, so the
        agent only has to notice when a result contradicts a hard bound (Isp outside
        every propellant's band, a wall below the coolant inlet, a negative mass,
        a "stable" vehicle with a negative margin). Anything flagged is appended to
        the answer instead of being silently shipped.
        """
        notes: list[str] = []
        payload = res.data or {}
        r = payload.get("final") or payload.get("result") or payload
        if isinstance(r, dict) and "isp_vac_s" in r:
            prop = r.get("propellant", kwargs.get("propellant", ""))
            lo, hi = self._SANITY.get(prop, (200.0, 500.0))
            isp = float(r["isp_vac_s"])
            if not (lo <= isp <= hi):
                notes.append(f"Isp {isp:.0f} s is outside the {prop} band {lo:.0f}-{hi:.0f} s "
                             "— treat this as a model artefact, not a design")
            if float(r.get("t_wall_hot_K", 300)) < float(r.get("t_wall_cold_K", 0)):
                notes.append("hot wall colder than the coolant wall — impossible; "
                             "the cooling solve did not converge")
            if float(r.get("mass_kg", 1)) <= 0:
                notes.append("negative dry mass — mass correlation out of range")
        if isinstance(r, dict) and "static_margin_calibers" in r:
            if r["static_margin_calibers"] < 0 and r.get("stable"):
                notes.append("negative static margin reported as stable — inconsistent")
        if isinstance(r, dict) and r.get("mass_kg", 0) and r.get("mass_kg") < 0:
            notes.append("negative exotic mass is the *result*, not an error — but it "
                         "means the drive needs matter with negative energy density")
        return notes

    # ---------------- multi-step plans -----------------------------------
    @staticmethod
    def _split_plan(text: str) -> list[str]:
        """Split "do X, then Y and finally Z" into ordered steps."""
        import re as _re

        parts = _re.split(r"\s*(?:;|\bthen\b|\bafter that\b|\band finally\b|\bfinally\b|"
                          r"\band then\b|\n)\s*", text, flags=_re.I)
        steps = [p.strip(" ,.") for p in parts if p and len(p.strip(" ,.")) > 2]
        # "design a rocket and check its stability" is *one* request with a
        # conjunction, not two: only split on temporal markers, never bare "and".
        return steps if len(steps) > 1 else []

    def plan(self, text: str, use_llm: bool | None = None) -> dict:
        """Run a multi-step request step by step, carrying the design forward."""
        t0 = time.time()
        steps = self._split_plan(text)
        if not steps:
            return self.chat(text, use_llm=use_llm)

        outs, artifacts = [], []
        for i, step in enumerate(steps, 1):
            out = self.chat(step, use_llm=use_llm)
            outs.append((i, step, out))
            artifacts += out.get("artifacts", [])
        body = []
        for i, step, out in outs:
            body.append(f"**Step {i} — {step}**\n{out['reply'].strip()}")
            if out.get("tool"):
                body.append(f"_[{out['tool']}]_")
        reply = "\n\n".join(body)
        reply += (f"\n\n_Planned and executed {len(steps)} steps; each one called the "
                  "same verified tools as a single request would._")
        self.history += [{"role": "user", "content": text},
                         {"role": "assistant", "content": reply}]
        return {"reply": reply, "tool": "plan", "args": {"steps": steps},
                "artifacts": artifacts, "steps": [o[2] for o in outs],
                "seconds": time.time() - t0}

    # ---------------- public chat ---------------------------------------
    def chat(self, text: str, use_llm: bool | None = None) -> dict:
        """One conversational turn. Returns reply text, tool used and artifacts."""
        t0 = time.time()
        use_llm = (self.llm is not None) if use_llm is None else use_llm
        if self._split_plan(text):                  # "X, then Y, then Z"
            return self.plan(text, use_llm=use_llm)
        self.history.append({"role": "user", "content": text})

        if use_llm:
            out = self._chat_llm(text)
        else:
            tool, kwargs = self._route(text)
            try:
                res = self.tools[tool](**kwargs)
            except Exception as exc:  # noqa: BLE001 - keep the chat alive
                res = ToolResult(f"`{tool}` failed: {type(exc).__name__}: {exc}")
            notes = self.self_check(tool, kwargs, res)
            out = {
                "reply": res.text + ("\n\n" + "\n\n".join(f"> ⚠︎ self-check: {n}"
                                                             for n in notes) if notes else ""),
                "tool": tool,
                "args": kwargs,
                "artifacts": res.artifacts,
                "self_check": notes,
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
            {"name": "plan",
             "description": "Run a multi-step request as an ordered plan (split on "
                            "\"then\" / \"after that\").",
             "args": {"text": "the full request"}},
            {"name": "uncertainty",
             "description": "Report the calibrated prediction interval for the RUL model.",
             "args": {}},
            {"name": "audit_design",
             "description": "Critique a rocket engine design against the physics and "
                            "apply verified repairs.",
             "args": {"thrust_kN": "number", "propellant": "string", "pc_MPa": "number",
                      "eps": "number", "material": "string", "wall_mm": "number",
                      "n_channels": "number", "coolant_fraction": "number"}},
        ]


def _propellant(text: str) -> str | None:
    t = text.lower()
    if any(k in t for k in ("methane", "methalox", "ch4", "raptor")):
        return "methalox"
    if any(k in t for k in ("hydrogen", "hydrolox", "h2", "rl10")):
        return "hydrolox"
    if any(k in t for k in ("kerosene", "kerolox", "rp-1", "rp1", "merlin")):
        return "kerolox"
    return None      # "not stated" is different from "methalox"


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
