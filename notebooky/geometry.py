"""Parametric 3D geometry: thrust chamber, Rao bell nozzle, launch vehicle.

Everything is built from analytic profiles and revolved into triangle meshes, so
there are **no CAD kernel dependencies** — just numpy. Outputs `.stl` (binary,
slicer/printing/CAD friendly) and `.obj`, plus a matplotlib render.

Geometry chain
--------------
``EngineSpec`` -> chamber + converging cone + Rao parabolic bell
              -> hollow shell (liner thickness, optional regen-channel grooves)
              -> STL / OBJ + stats

For a whole vehicle: LV-Haack nose cone + cylindrical body + trapezoidal fins +
the engine above, with a Barrowman stability calculation (center of pressure,
static margin in calibers).

This is a *conceptual* mesh: watertight per part, printable at small scale, and
good enough for CFD-surface work — not a manufacturing drawing.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine import EngineSpec, mach_from_area_ratio, simulate_engine


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #
def nozzle_contour(spec: EngineSpec, n: int = 220) -> dict:
    """Gas-side wall profile: chamber -> converging cone -> Rao parabolic bell.

    Returns a dict with ``x`` (axial, m), ``r`` (radius, m) and the key stations.
    """
    res = simulate_engine(spec)
    rt = res["d_throat_m"] / 2.0
    rc = res["d_chamber_m"] / 2.0
    re = res["d_exit_m"] / 2.0
    l_cyl = res["l_chamber_m"]
    l_nozzle = res["l_nozzle_m"]

    tan_a = np.tan(np.radians(spec.half_angle_deg))
    l_conv = max((rc - rt) / tan_a, 1e-4)
    theta_n = np.radians(30.0)
    theta_e = np.radians(float(np.clip(22.5 - 6.0 * np.log10(max(spec.eps, 1.2)), 8.0, 25.0)))

    x = np.linspace(-l_cyl, l_conv + l_nozzle, n)
    r = np.empty_like(x)
    a_bell = (re - rt - np.tan(theta_n) * l_nozzle) / max(l_nozzle, 1e-9) ** 2
    for i, xi in enumerate(x):
        if xi <= 0.0:
            r[i] = rc
        elif xi <= l_conv:
            r[i] = rc - (rc - rt) * (xi / l_conv)
        else:
            t = xi - l_conv
            r[i] = rt + np.tan(theta_n) * t + a_bell * t * t
    r = np.maximum(r, 0.25 * rt)
    return {
        "x": x, "r": r, "rt": rt, "rc": rc, "re": re,
        "l_cyl": l_cyl, "l_conv": l_conv, "l_nozzle": l_nozzle,
        "x_throat": l_conv, "theta_n_deg": 30.0,
        "theta_e_deg": float(np.degrees(theta_e)),
        "sim": res,
    }


def lv_haack_profile(radius: float, length: float, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Von Karman / LD-Haack (LV-Haack) nose profile, blunt tip cut at r=0.02R."""
    x = np.linspace(0.0, length, n)
    theta = np.arccos(np.clip(1.0 - 2.0 * x / max(length, 1e-9), -1.0, 1.0))
    r = radius * np.sqrt(np.clip(theta - 0.5 * np.sin(2 * theta), 0.0, None) / np.pi)
    return x, np.maximum(r, 0.02 * radius)


# --------------------------------------------------------------------------- #
# mesh primitives
# --------------------------------------------------------------------------- #
def revolve(x: np.ndarray, r: np.ndarray, n_theta: int = 96,
            flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a profile around the x axis -> (vertices, triangles)."""
    ang = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t, sin_t = np.cos(ang), np.sin(ang)
    nx = len(x)
    verts = np.empty((nx, n_theta, 3), dtype=np.float64)
    verts[..., 0] = x[:, None]
    verts[..., 1] = r[:, None] * cos_t[None, :]
    verts[..., 2] = r[:, None] * sin_t[None, :]
    verts = verts.reshape(-1, 3)

    tris = []
    for i in range(nx - 1):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            a = i * n_theta + j
            b = i * n_theta + j2
            c = (i + 1) * n_theta + j
            d = (i + 1) * n_theta + j2
            tris.append((a, c, b) if flip else (a, b, c))
            tris.append((b, c, d) if flip else (b, c, d))
    return verts, np.asarray(tris, dtype=np.int64)


def shell_from_profiles(x_out: np.ndarray, r_out: np.ndarray,
                        x_in: np.ndarray, r_in: np.ndarray,
                        n_theta: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Closed shell between an inner and an outer surface of revolution."""
    assert len(x_out) == len(x_in) == len(r_out) == len(r_in)
    vo, to = revolve(x_out, r_out, n_theta, flip=False)     # outer
    vi, ti = revolve(x_in, r_in, n_theta, flip=True)        # inner (flipped normals)
    n_out = len(vo)
    verts = np.vstack([vo, vi])
    tris = np.vstack([to, ti + n_out])

    nx = len(x_out)
    ang = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t, sin_t = np.cos(ang), np.sin(ang)
    for ring, xr, rr_o, rr_i, base_off, sign in (
        (0, x_out[0], r_out[0], r_in[0], 0, 1),            # injector face
        (nx - 1, x_out[-1], r_out[-1], r_in[-1], (nx - 1) * n_theta, -1),  # exit lip
    ):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            o1 = base_off + j
            o2 = base_off + j2
            i1 = n_out + base_off + j
            i2 = n_out + base_off + j2
            if sign > 0:
                tris = np.vstack([tris, [[o1, i1, i2], [o1, i2, o2]]])
            else:
                tris = np.vstack([tris, [[o1, i2, i1], [o1, o2, i2]]])
    return verts, tris


def transform(verts: np.ndarray, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
              scale: float = 1.0, rot_y_deg: float = 0.0) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64) * scale
    if rot_y_deg:
        a = np.radians(rot_y_deg)
        c, s = np.cos(a), np.sin(a)
        v = v @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T
    return v + np.array([dx, dy, dz])


def merge(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    verts, tris, off = [], [], 0
    for v, t in meshes:
        verts.append(v)
        tris.append(np.asarray(t) + off)
        off += len(v)
    return np.vstack(verts), np.vstack(tris)


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def write_stl(path: str | Path, verts: np.ndarray, tris: np.ndarray,
              name: str = "notebooky") -> str:
    """Binary STL."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, np.where(norm == 0, 1, norm))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    header = f"{name}".encode()[:80].ljust(80, b" ")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(t)))
        for i in range(len(t)):
            fh.write(struct.pack("<12fH", *n[i], *tri[i].reshape(-1), 0))
    return str(path)


def write_obj(path: str | Path, verts: np.ndarray, tris: np.ndarray,
              name: str = "notebooky") -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"# {name} — generated by notebooky.geometry\n")
        for x, y, z in verts:
            fh.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in tris:
            fh.write(f"f {a + 1} {b + 1} {c + 1}\n")
    return str(path)


def mesh_stats(verts: np.ndarray, tris: np.ndarray) -> dict:
    """Vertex/face counts, bounding box, surface area and enclosed volume."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    tri = v[t]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    volume = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0
    return {
        "n_vertices": int(len(v)),
        "n_triangles": int(len(t)),
        "bbox_m": [round(float(d), 4) for d in (v.max(0) - v.min(0))],
        "surface_area_m2": round(float(area.sum()), 4),
        "volume_m3": round(float(abs(volume)), 6),
    }


# --------------------------------------------------------------------------- #
# engine mesh
# --------------------------------------------------------------------------- #
def engine_mesh(spec: EngineSpec, n_theta: int = 96, n_profile: int = 200,
                wall_mm: float | None = None) -> dict:
    """Hollow thrust chamber + bell nozzle as a closed shell."""
    prof = nozzle_contour(spec, n=n_profile)
    t = (wall_mm if wall_mm is not None else spec.wall_mm) / 1000.0

    x_out = prof["x"]
    r_out = prof["r"]
    # inner surface = gas side; outer = gas side + liner thickness
    r_in = np.maximum(r_out, 0.0)
    r_out2 = r_in + t
    # add a small flange at the injector end for a nicer printable part
    flange = 0.12 * prof["rc"]
    r_out2[:3] = prof["rc"] + t + flange

    verts, tris = shell_from_profiles(x_out, r_out2, x_out, r_in, n_theta=n_theta)
    return {
        "name": f"engine_{spec.propellant}_{int(spec.thrust_kN)}kN",
        "verts": verts,
        "tris": tris,
        "profile": prof,
        "stats": mesh_stats(verts, tris),
        "spec": spec,
    }


# --------------------------------------------------------------------------- #
# full launch vehicle
# --------------------------------------------------------------------------- #
@dataclass
class VehicleSpec:
    """A small launch vehicle built around one engine."""

    name: str = "notebooky-1"
    diameter_m: float = 1.6
    nose_length_m: float = 2.40
    body_length_m: float = 12.0
    n_fins: int = 4
    fin_root_m: float = 1.60
    fin_tip_m: float = 0.60
    fin_span_m: float = 1.40
    fin_sweep_m: float = 0.70
    fin_thickness_m: float = 0.04
    fin_axial_offset_m: float = 0.30      # fins start this far above the aft end
    engine: EngineSpec = field(default_factory=lambda: EngineSpec(
        propellant="methalox", thrust_kN=250, pc_MPa=10.0, eps=25, wall_mm=0.8))
    cg_fraction: float = 0.50             # CG position / total length (dry-ish)

    @property
    def radius(self) -> float:
        return self.diameter_m / 2.0

    @property
    def total_length(self) -> float:
        return self.nose_length_m + self.body_length_m


def _trapezoid_fin(veh: VehicleSpec) -> tuple[np.ndarray, np.ndarray]:
    """One fin: a swept trapezoid plate, extruded tangentially."""
    r = veh.radius
    x0 = veh.nose_length_m + veh.body_length_m - veh.fin_axial_offset_m - veh.fin_root_m
    cr, ct = veh.fin_root_m, veh.fin_tip_m
    span, sweep, th = veh.fin_span_m, veh.fin_sweep_m, veh.fin_thickness_m / 2.0
    # polygon in (x, r) plane: root LE, root TE, tip TE, tip LE
    poly = np.array([
        [x0, r],
        [x0 + cr, r],
        [x0 + sweep + ct, r + span],
        [x0 + sweep, r + span],
    ])
    # extrude along +z (tangential) by ±th
    verts = []
    for zs in (-th, th):
        for x, rr in poly:
            verts.append([x, rr, zs])
    verts = np.asarray(verts)
    tris = np.array([
        [0, 1, 2], [0, 2, 3],          # inner face
        [4, 6, 5], [4, 7, 6],          # outer face
        [0, 4, 5], [0, 5, 1],          # LE
        [1, 5, 6], [1, 6, 2],          # TE
        [2, 6, 7], [2, 7, 3],          # tip
        [3, 7, 4], [3, 4, 0],          # root
    ], dtype=np.int64)
    return verts, tris


def vehicle_mesh(veh: VehicleSpec, n_theta: int = 96) -> dict:
    """Nose + body + fins + engine, returned as named parts."""
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # nose (LV-Haack) — closed with a base disc
    xn, rn = lv_haack_profile(veh.radius, veh.nose_length_m, n=70)
    vn, tn = revolve(xn, rn, n_theta)
    # base cap
    ang = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    base = np.column_stack([np.full(n_theta, xn[-1]), rn[-1] * np.cos(ang), rn[-1] * np.sin(ang)])
    cap_c = np.array([[xn[-1], 0.0, 0.0]])
    off = len(vn)
    vn = np.vstack([vn, base, cap_c])
    ctris = []
    for j in range(n_theta):
        j2 = (j + 1) % n_theta
        ctris += [[off + j2, off + j, off + n_theta]]
    parts["nose"] = (vn, np.vstack([tn, np.asarray(ctris, dtype=np.int64)]))

    # body cylinder
    xb = np.array([veh.nose_length_m, veh.nose_length_m + veh.body_length_m])
    rb = np.array([veh.radius, veh.radius])
    vb, tb = revolve(xb, rb, n_theta)
    parts["body"] = (vb, tb)

    # fins
    fin_v, fin_t = _trapezoid_fin(veh)
    for k in range(veh.n_fins):
        ang = 2 * np.pi * k / veh.n_fins
        c, s = np.cos(ang), np.sin(ang)
        rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        parts[f"fin{k}"] = (fin_v @ rot.T, fin_t)

    # engine, hung under the aft end
    em = engine_mesh(veh.engine, n_theta=n_theta, n_profile=160)
    ax_len = em["stats"]["bbox_m"][0]
    # hang the engine so most of the bell protrudes below the aft skirt
    ev = em["verts"].copy()
    ev[:, 0] += (veh.total_length + 0.72 * ax_len) - em["verts"][:, 0].max()
    parts["engine"] = (ev, em["tris"])

    verts, tris = merge(*parts.values())
    part_stats = {k: mesh_stats(*v) for k, v in parts.items()}
    return {"parts": parts, "verts": verts, "tris": tris,
            "stats": mesh_stats(verts, tris), "part_stats": part_stats,
            "vehicle": veh, "engine": em}


# --------------------------------------------------------------------------- #
# Barrowman stability
# --------------------------------------------------------------------------- #
def barrowman(veh: VehicleSpec) -> dict:
    """Center of pressure via the Barrowman equations (subsonic, small AoA)."""
    d = veh.diameter_m
    x_nose_cp = 0.466 * veh.nose_length_m        # ogive/LV-Haack approximation
    cna_nose = 2.0

    r = veh.radius
    cr, ct = veh.fin_root_m, veh.fin_tip_m
    span, sweep = veh.fin_span_m, veh.fin_sweep_m
    x_fin_le = veh.nose_length_m + veh.body_length_m - veh.fin_axial_offset_m - cr
    # mid-chord sweep length (leading-edge sweep of the mid chord line)
    mid_chord_sweep = sweep + 0.5 * (ct - cr)
    l_m = float(np.hypot(mid_chord_sweep, span))
    cna_fins = (4.0 * veh.n_fins * (span / d) ** 2) / (
        1.0 + np.sqrt(1.0 + (2.0 * l_m / (cr + ct)) ** 2)
    )
    x_fin_cp = (
        x_fin_le
        + (mid_chord_sweep * (cr + 2 * ct)) / (3.0 * (cr + ct))
        + (1.0 / 6.0) * (cr + ct - (cr * ct) / (cr + ct))
    )
    cna_total = cna_nose + cna_fins
    x_cp = (cna_nose * x_nose_cp + cna_fins * x_fin_cp) / cna_total
    x_cg = veh.cg_fraction * veh.total_length
    margin_cal = (x_cp - x_cg) / d
    return {
        "cn_alpha_per_rad": round(float(cna_total), 3),
        "cp_m": round(float(x_cp), 3),
        "cg_m": round(float(x_cg), 3),
        "static_margin_calibers": round(float(margin_cal), 3),
        "stable": bool(margin_cal > 1.0),
        "note": "1-2 calibers is the usual sounding-rocket target; "
                "<1 caliber is marginal, <0 is unstable.",
    }


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
def render(parts: dict[str, tuple[np.ndarray, np.ndarray]],
           path: str | Path | None = None, title: str = "3D model",
           max_faces_per_part: int = 6000, elev: float = 18.0,
           azim: float = -60.0) -> str | None:
    """Matplotlib 3D render of the parts (no GPU, no pyvista)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except Exception:  # pragma: no cover
        return None

    fig = plt.figure(figsize=(10, 8), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    colors = ["#c9d6e3", "#a8bccd", "#8fa8bd", "#d9c5a0", "#b9c8a8", "#c8b6c8"]
    for i, (name, (v, t)) in enumerate(parts.items()):
        # NOTE: never stride over triangles to "decimate" a surface — it punches
        # holes in it. Pass a coarser mesh instead (export_* does exactly that).
        coll = Poly3DCollection(
            v[t], facecolors=colors[i % len(colors)], edgecolors="none",
            alpha=1.0, antialiased=False,
        )
        ax.add_collection3d(coll)
    allv = np.vstack([v for v, _ in parts.values()])
    lo, hi = allv.min(0), allv.max(0)
    ctr = (lo + hi) / 2
    span = float(np.max(hi - lo)) / 2
    ax.set_xlim(ctr[0] - span, ctr[0] + span)
    ax.set_ylim(ctr[1] - span, ctr[1] + span)
    ax.set_zlim(ctr[2] - span, ctr[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.grid(False)
    plt.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return str(path)
    return None


def plotly_figure(parts: dict[str, tuple[np.ndarray, np.ndarray]], title: str = "3D model"):
    """Optional interactive figure (needs plotly). Returns None if unavailable."""
    try:
        import plotly.graph_objects as go
    except Exception:
        return None
    traces = []
    for name, (v, t) in parts.items():
        traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=t[:, 0], j=t[:, 1], k=t[:, 2],
            name=name, opacity=0.95, flatshading=True, showscale=False,
        ))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title, template="plotly_dark",
        scene=dict(aspectmode="data", xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# --------------------------------------------------------------------------- #
# one-call export
# --------------------------------------------------------------------------- #
def export_engine(spec: EngineSpec, outdir: str | Path, n_theta: int = 96,
                  render_res: tuple[int, int] = (48, 84)) -> dict:
    """Write engine STL + OBJ and return paths, stats and the physics report."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    em = engine_mesh(spec, n_theta=n_theta)
    base = out / em["name"]
    stl = write_stl(f"{base}.stl", em["verts"], em["tris"], em["name"])
    obj = write_obj(f"{base}.obj", em["verts"], em["tris"], em["name"])
    view = engine_mesh(spec, n_theta=render_res[0], n_profile=render_res[1])
    png = render({"engine": (view["verts"], view["tris"])}, f"{base}.png",
                 title=f"{spec.propellant_label if 'propellant_label' in spec.to_dict() else spec.propellant}"
                       f" — {spec.thrust_kN:.0f} kN regeneratively cooled chamber",
                 elev=22, azim=-70)
    return {
        "name": em["name"], "stl": stl, "obj": obj, "png": png,
        "stats": em["stats"], "physics": em["profile"]["sim"],
        "spec": spec.to_dict(), "profile": em["profile"],
    }


def export_vehicle(veh: VehicleSpec, outdir: str | Path, n_theta: int = 96,
                   render_theta: int = 56) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    vm = vehicle_mesh(veh, n_theta=n_theta)
    base = out / veh.name.replace(" ", "_")
    stl = write_stl(f"{base}.stl", vm["verts"], vm["tris"], veh.name)
    obj = write_obj(f"{base}.obj", vm["verts"], vm["tris"], veh.name)
    view = vehicle_mesh(veh, n_theta=render_theta)
    png = render(view["parts"], f"{base}.png",
                 title=f"{veh.name} — launch vehicle", elev=12, azim=-72)
    return {
        "name": veh.name, "stl": stl, "obj": obj, "png": png,
        "stats": vm["stats"], "stability": barrowman(veh),
        "engine_physics": vm["engine"]["profile"]["sim"],
        "spec": veh,
    }


# --------------------------------------------------------------------------- #
# aerospike (plug) nozzle — Prandtl-Meyer contour, altitude compensating
# --------------------------------------------------------------------------- #
def prandtl_meyer(M: float, gamma: float = 1.14) -> float:
    """Prandtl-Meyer function ν(M) in radians."""
    M = max(M, 1.0)
    g = (gamma + 1.0) / (gamma - 1.0)
    return np.sqrt(g) * np.arctan(np.sqrt((M * M - 1.0) / g)) - np.arctan(np.sqrt(M * M - 1.0))


def aerospike_contour(spec: EngineSpec, n: int = 120) -> dict:
    """Approximate ideal plug contour for a toroidal aerospike.

    Method (documented approximation, not a full method of characteristics):

    * at each station the annulus area between the fixed cowl radius and the plug
      equals the isentropic area for the local Mach number;
    * the plug surface turns the flow by the local Prandtl-Meyer angle ν(M),
      so ``dx = -dr / tan(ν(M))``;
    * the plug is truncated where it reaches the axis (or where ε is met).

    This is the classic "ideal plug contour" construction used for conceptual
    studies; it ignores the throat arc, the base region and viscous effects.
    """
    res = simulate_engine(spec)
    rt = res["d_throat_m"] / 2.0
    at = np.pi * rt * rt
    gamma = 1.14 if spec.propellant == "kerolox" else (
        1.13 if spec.propellant == "methalox" else 1.20)

    # The cowl is a constant-radius lip at the *exit* radius; the plug tapers
    # from a thin annular throat down to the axis. So:
    #   exit annulus  π·r_cowl²        = ε·A_t          -> r_cowl
    #   throat annulus π(r_cowl²-r_p²) = A_t            -> r_plug(throat)
    r_cowl = float(np.sqrt(spec.eps * at / np.pi))
    r_plug_t = float(np.sqrt(max(r_cowl ** 2 - at / np.pi, 1e-6)))

    me = mach_from_area_ratio(spec.eps, gamma)
    nu_e = prandtl_meyer(me, gamma)

    # Truncated ideal contour: march from the throat to the tip. At each plug
    # radius the annulus area fixes the local Mach; the surface turns by
    #   theta(M) = nu(Me) - nu(M)
    # measured from the axis, so it is steep at the throat and parallel to the
    # axis at the exit. Real designs truncate the plug before theta -> 0 (a
    # perfectly sharp tip would be infinitely long), hence theta_min.
    r_stations = np.linspace(r_plug_t, 0.02 * r_plug_t, n)
    xs, rs = [0.0], [float(r_stations[0])]
    theta_min = np.radians(12.0)      # truncation: real plugs are cut short
    theta_max = np.radians(72.0)
    eps_at_cut = 1.0
    for r_local in r_stations[1:]:
        area = np.pi * max(r_cowl ** 2 - r_local ** 2, 1e-9)
        ar = max(area / at, 1.0)
        m_loc = mach_from_area_ratio(ar, gamma)
        theta_raw = nu_e - prandtl_meyer(m_loc, gamma)
        if theta_raw < theta_min:      # stop: this is where the plug is cut off
            break
        theta = float(np.clip(theta_raw, theta_min, theta_max))
        dr = float(r_local) - rs[-1]
        dx = -dr / np.tan(theta)
        xs.append(xs[-1] + dx)
        rs.append(float(r_local))
        eps_at_cut = ar

    xs, rs = np.asarray(xs), np.asarray(rs)
    return {
        "x": xs, "r": rs, "r_cowl": r_cowl, "r_plug_throat": r_plug_t,
        "length": float(xs[-1] - xs[0]), "exit_mach": float(me),
        "theta_exit_deg": float(np.degrees(nu_e)),
        "truncated": True,
        "eps_at_truncation": float(eps_at_cut),
        "base_radius": float(rs[-1]),
        "sim": res,
    }


def aerospike_mesh(spec: EngineSpec, n_theta: int = 96, n_profile: int = 120) -> dict:
    """Cowl + plug + annular chamber as named parts."""
    prof = aerospike_contour(spec, n=n_profile)
    xs, rs = prof["x"], prof["r"]
    r_cowl = prof["r_cowl"]
    res = prof["sim"]
    l_ch = max(res["l_chamber_m"], 0.15)
    t = spec.wall_mm / 1000.0

    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # plug: revolve the contour, close the base
    vp, tp = revolve(xs, rs, n_theta)
    ang = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    ring = np.column_stack([np.full(n_theta, xs[-1]),
                            rs[-1] * np.cos(ang), rs[-1] * np.sin(ang)])
    centre = np.array([[xs[-1], 0.0, 0.0]])
    off = len(vp)
    vp = np.vstack([vp, ring, centre])
    cap = [[off + j, off + (j + 1) % n_theta, off + n_theta] for j in range(n_theta)]
    parts["plug"] = (vp, np.vstack([tp, np.asarray(cap, dtype=np.int64)]))

    # cowl: constant-radius lip, ending just past the throat plane
    x_out = np.array([-l_ch, -0.02 * prof["length"], 0.05 * prof["length"]])
    r_out = np.array([r_cowl + 2 * t, r_cowl + 2 * t, r_cowl + 2 * t])
    x_in = x_out.copy()
    r_in = np.array([r_cowl, r_cowl, r_cowl])
    parts["cowl"] = shell_from_profiles(x_out, r_out, x_in, r_in, n_theta)

    verts, tris = merge(*parts.values())
    return {"name": f"aerospike_{spec.propellant}_{int(spec.thrust_kN)}kN",
            "parts": parts, "verts": verts, "tris": tris,
            "stats": mesh_stats(verts, tris), "profile": prof, "spec": spec}


def export_aerospike(spec: EngineSpec, outdir: str | Path, n_theta: int = 72) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    am = aerospike_mesh(spec, n_theta=n_theta)
    base = out / am["name"]
    stl = write_stl(f"{base}.stl", am["verts"], am["tris"], am["name"])
    obj = write_obj(f"{base}.obj", am["verts"], am["tris"], am["name"])
    view = aerospike_mesh(spec, n_theta=48, n_profile=80)
    png = render(view["parts"], f"{base}.png",
                 title=f"aerospike plug nozzle — {spec.thrust_kN:.0f} kN, ε {spec.eps:.0f} "
                       f"(plug truncated at ε≈{am['profile']['eps_at_truncation']:.0f})",
                 elev=10, azim=-100)
    return {"name": am["name"], "stl": stl, "obj": obj, "png": png,
            "stats": am["stats"], "profile": {k: v for k, v in am["profile"].items()
                                              if k != "sim"},
            "physics": am["profile"]["sim"], "spec": spec.to_dict()}
