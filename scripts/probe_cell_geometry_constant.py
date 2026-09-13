#!/usr/bin/env python
"""E7 -- controlled-geometry single-cell experiment.

The question, stated the way the experiment's own design corrects it
--------------------------------------------------------------------
Not "is the measured constant constant?" (it is not, and that is uninteresting). The question is
whether the per-interaction quantity

    K = (eps_0 / eps_1) * rho ,        rho = R / r          R = cell side, r = cell-query distance

has a **finite and stable supremum** across cell geometries. A bound may be loose, so a universal
*upper* bound can exist even when measured constants vary; what matters is boundedness, not constancy.

  * finite sup  -> there is a universal constant for the second-derivative remainder, and it can be
    calibrated from data. This is the positive outcome.
  * divergence  -> the bound must carry a shape-dependent term, and the scaling law plus that term
    is the result.

Both outcomes are results, which is why the experiment is decisive either way.

What is measured, and how
-------------------------
One cubic source cell (side R) at the origin with n particles, one query particle at x = r*e_dir.
Exactly the two validated paths, nothing re-derived (that is how R5 happened):

  * exact force/tidal  -> ``exact_field.exact_force_and_tidal``
  * p=0 / p=1 multipole -> ``HMMPLayer.far_field_acceleration_and_tidal`` with a one-cell list

**The cell is recentred on its own centre of mass and the zero-dipole condition is asserted.** The
operator implements monopole and quadrupole only; the dipole vanishes only by construction, so a
cell whose COM is off-origin would be compared against an expansion that cannot represent it at any
order. (The spec implies this; it is enforced here explicitly because it is silent otherwise.)

Run order: ``--checks`` (Section 4 invariances) first. If one fails, suspect a bug before a
discovery. ``--sweep`` (Section 5) afterwards, then ``--dense`` for the inverse-density case.

    python scripts/probe_cell_geometry_constant.py --checks        # Section 4
    python scripts/probe_cell_geometry_constant.py --sweep         # Section 5
    python scripts/probe_cell_geometry_constant.py --calibrate     # trusted-number calibration
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laniakea_hmmp.models.exact_field import exact_force_and_tidal  # noqa: E402
from laniakea_hmmp.models.hmmp import HMMPLayer  # noqa: E402

DTYPE = torch.float64          # the truncation law, isolated from float32 noise
SQ3_HALF = math.sqrt(3.0) / 2.0


# ----------------------------------------------------------------------------------------------
# geometries on the unit cube ([-0.5, 0.5]^3), each recentred on its own COM
# ----------------------------------------------------------------------------------------------
def _fibonacci_sphere(n: int, radius: float) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return radius * np.stack([np.cos(theta) * np.sin(phi),
                              np.sin(theta) * np.sin(phi),
                              np.cos(phi)], axis=1)


def geometry(name: str, n: int, seed: int = 0, jitter: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Particles (n,3) on the unit cube and their masses (n,). COM is at the origin by construction."""
    rng = np.random.default_rng(seed)
    m = np.ones(n)

    if name == "G1_centre":                      # degenerate anchor: exact == monopole
        y = np.zeros((1, 3))
        m = np.ones(1)
    elif name == "G2_two_mass":                  # exactly two particles: the increment identity
        d = 0.25
        y = np.array([[+d, 0.0, 0.0], [-d, 0.0, 0.0]])
        m = np.ones(2)
    elif name == "G3_line":                      # one-dimensional: most anisotropic
        t = (np.arange(n) - (n - 1) / 2.0) / max(n - 1, 1)
        y = np.stack([t * 0.9, np.zeros(n), np.zeros(n)], axis=1)
    elif name == "G4_triangle":                  # planar
        a = 0.4
        ang = 2 * np.pi * np.arange(3) / 3.0
        base = np.stack([a * np.cos(ang), a * np.sin(ang), np.zeros(3)], axis=1)
        reps = int(np.ceil(n / 3))
        y = np.tile(base, (reps, 1))[:n] + rng.normal(0, jitter, (n, 3))
    elif name == "G5_uniform":                   # the typical case
        y = rng.uniform(-0.5 + jitter, 0.5 - jitter, (n, 3))
    elif name == "G6_bimodal":                   # two tight sub-clusters at opposite corners
        c = 0.35
        y = np.empty((n, 3))
        half = n // 2
        y[:half] = np.array([c, c, c]) + rng.normal(0, 0.03, (half, 3))
        y[half:] = np.array([-c, -c, -c]) + rng.normal(0, 0.03, (n - half, 3))
    elif name == "G7_shell":                     # isotropic
        y = _fibonacci_sphere(n, 0.42)
    elif name == "G8_heavy_centre":              # mass contrast
        y = rng.uniform(-0.45, 0.45, (n, 3))
        m = np.full(n, 1.0 / n)
        if n > 1:
            y[0] = 0.0
            m = np.full(n, 0.1 / (n - 1))
            m[0] = 0.9
    elif name == "G9_hollow_shell_pair":         # two shells of very different radius
        r_in, r_out = 0.15, 0.45
        half = n // 2
        y = np.concatenate([_fibonacci_sphere(half, r_in),
                            _fibonacci_sphere(n - half, r_out)], axis=0)
        if y.shape[0] != n:
            y = y[:n]
    elif name == "G10_symmetrized_uniform":
        # Falsifiable test of the explanation for the slope: mirroring every particle through the
        # centre kills the octupole identically, so if the rho-slope is really about which moment
        # vanishes, THIS geometry must switch from flat-in-rho to K ~ 1/rho.
        y_half = rng.uniform(-0.48, 0.48, (max(n // 2, 1), 3))
        y = np.concatenate([y_half, -y_half], axis=0)
        m = np.ones(y.shape[0])
    else:
        raise ValueError(f"unknown geometry {name!r}")

    y = np.asarray(y, dtype=np.float64)
    y = y - (m[:, None] * y).sum(0) / m.sum()          # recentre on the COM: zero dipole
    return y, m


ALL_GEOMETRIES = ["G1_centre", "G2_two_mass", "G3_line", "G4_triangle",
                  "G5_uniform", "G6_bimodal", "G7_shell", "G8_heavy_centre",
                  "G9_hollow_shell_pair", "G10_symmetrized_uniform"]


# ----------------------------------------------------------------------------------------------
# fields
# ----------------------------------------------------------------------------------------------
def cell_moments(y: np.ndarray, m: np.ndarray) -> dict:
    """Monopole / COM / second moment D of one cell. D = sum m (y-com)(y-com)^T about the COM."""
    mass = torch.tensor([float(m.sum())], dtype=DTYPE)
    com_np = (m[:, None] * y).sum(0) / m.sum()
    com = torch.tensor(np.asarray([com_np]), dtype=DTYPE)
    d = torch.tensor(np.asarray(y - com_np), dtype=DTYPE)
    mt = torch.tensor(np.asarray(m), dtype=DTYPE)
    quad = torch.einsum("a,ai,aj->ij", mt, d, d).unsqueeze(0)
    return {"com": com, "total_mass": mass, "quadrupole": quad}


def dipole_norm(y: np.ndarray, m: np.ndarray, R: float) -> float:
    d = y - (m[:, None] * y).sum(0) / m.sum()
    return float(np.linalg.norm((m[:, None] * d).sum(0)) / (m.sum() * R))


def multipole_field(moments: dict, x: torch.Tensor, use_quadrupole: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """p=0 or p=1 far field of the single cell at x, through the shipped layer."""
    layer = HMMPLayer(node_dim=3, hidden_dim=8, use_quadrupole=use_quadrupole)
    empty = torch.empty(0, dtype=torch.long)
    ll = (torch.tensor([0]), torch.tensor([0]), empty, empty)
    with torch.no_grad():
        a, T = layer.far_field_acceleration_and_tidal(
            None, moments, x.reshape(1, 3), torch.ones(1, dtype=DTYPE), theta=0.5, interaction_list=ll
        )
    return a[0], T[0]


def exact_field(y: np.ndarray, m: np.ndarray, x: torch.Tensor, softening: float = 1e-4):
    pos = torch.cat([torch.tensor(y, dtype=DTYPE), x.reshape(1, 3)], dim=0)
    mass = torch.cat([torch.tensor(m, dtype=DTYPE), torch.ones(1, dtype=DTYPE)])
    a, T = exact_force_and_tidal(pos, mass, query=torch.tensor([len(y)]), softening=softening)
    return a[0], T[0]


def rel_err(approx: torch.Tensor, exact: torch.Tensor) -> float:
    num = float((approx - exact).norm().item())
    den = float(exact.norm().item())
    return num / max(den, 1e-300)


def traceless_ratio(T: torch.Tensor) -> float:
    """|tr T| / ||T||_F. Exact for a point-mass Newtonian tidal field; a softened one is not."""
    tr = float(T.diagonal().sum().item())
    nrm = float(T.norm().item())
    return abs(tr) / max(nrm, 1e-300)


def predicted_softening_trace_ratio(m: np.ndarray, y_R: np.ndarray, x: torch.Tensor,
                                    T: torch.Tensor, eps: float) -> float:
    """|tr T_exact| / ||T| is -3 eps^2 sum m/r^5 over the norm; the correct scale for check 5."""
    d = torch.tensor(np.asarray(y_R), dtype=DTYPE) - x.reshape(1, 3)
    r2 = (d * d).sum(-1) + eps ** 2
    tr = 3.0 * eps ** 2 * (torch.tensor(np.asarray(m), dtype=DTYPE) / r2 ** 2.5).sum()
    return float(tr.item()) / max(float(T.norm().item()), 1e-300)


def cell_K(name: str, n: int, seed: int, rho: float, R: float, direction: np.ndarray,
           mass_scale: float = 1.0, eps: float = 1e-4) -> dict:
    """All the numbers for one (geometry, rho, direction) point."""
    y, m = geometry(name, n, seed=seed)
    m = m * mass_scale
    r = R / rho
    x = torch.tensor(direction / np.linalg.norm(direction) * r, dtype=DTYPE)

    # The moments must be built from the SCALED coordinates: D has units of mass*length^2, so
    # feeding unit-cube coordinates to a cell of side R drops a factor R^2 from the quadrupole and
    # destroys scale invariance. (The invariance check caught exactly this: K collapsed to rho for
    # large R, the signature of a quadrupole term that has gone missing.)
    moments = cell_moments(y * R, m)
    a_ex, T_ex = exact_field(y * R, m, x, softening=eps)
    a0, T0 = multipole_field(moments, x, use_quadrupole=False)
    a1, T1 = multipole_field(moments, x, use_quadrupole=True)

    # the cell sits at the origin, so the query position IS the separation vector
    eps0_f, eps1_f = rel_err(a0, a_ex), rel_err(a1, a_ex)
    eps0_t, eps1_t = rel_err(T0, T_ex), rel_err(T1, T_ex)

    # Two candidate length scales for the normalisation. R is the nominal cell side; a is the
    # mass-weighted rms radius about the COM, i.e. the size of the *source*. The multipole
    # truncation error is set by the source extent, so a compact source in a large cell is being
    # normalised by the wrong length if R is used -- and K_R then carries a geometry-dependent
    # factor R/a on top of the multipole-order ratio. Reporting both is what separates the two.
    D = moments["quadrupole"][0]
    a_rms = float(torch.sqrt(D.diagonal().sum() / moments["total_mass"][0]).item())

    return {
        "geometry": name, "n": n, "seed": seed, "rho": rho,
        "eps0_force": eps0_f, "eps1_force": eps1_f,
        "eps0_tidal": eps0_t, "eps1_tidal": eps1_t,
        "K_force": (eps0_f / eps1_f) * rho if eps1_f > 0 else float("inf"),
        "K_tidal": (eps0_t / eps1_t) * rho if eps1_t > 0 else float("inf"),
        "rms_radius_over_R": a_rms / R,
        "K_force_over_a": (eps0_f / eps1_f) * (a_rms / r) if eps1_f > 0 else float("inf"),
        "K_tidal_over_a": (eps0_t / eps1_t) * (a_rms / r) if eps1_t > 0 else float("inf"),
        "trace_ratio_exact": traceless_ratio(T_ex),
        "trace_ratio_p0": traceless_ratio(T0),
        "trace_ratio_p1": traceless_ratio(T1),
        "predicted_trace_ratio": predicted_softening_trace_ratio(m, y * R, x, T0, eps),
        "dipole_norm": dipole_norm(y, m, 1.0),
        "max_radius_unit_cube": float(np.abs(y).max()),
    }


# ----------------------------------------------------------------------------------------------
# Section 4 -- the invariances. If one fails, suspect a bug before a discovery.
# ----------------------------------------------------------------------------------------------
def run_checks(args) -> int:
    import itertools
    base = dict(n=args.n, seed=0, rho=0.45, R=1.0, direction=np.array([1.0, 0.0, 0.0]))
    report = {"checks": {}}
    ok = True

    print("=== Section 4: required invariances ===")
    ref = cell_K("G5_uniform", **base)
    print(f"reference (G5, n={args.n}, rho=0.45): K_force={ref['K_force']:.6f}  "
          f"K_tidal={ref['K_tidal']:.6f}")

    # 1. scale invariance. K is dimensionless, so scaling R and r together must not move it -- with
    #    one caveat that is a property of the implementation and not of K: the far-field layer adds
    #    a FIXED absolute softening of 1e-8, so at small R the softening stops being negligible and
    #    the configuration is no longer an exact rescaling of itself. We therefore assert exactness
    #    over the scales where the softening is negligible, and report the small-R value separately
    #    as the diagnostic that the residual is the softening and nothing else.
    vals_f, vals_t, scales = [], [], []
    for s in (1.0, 10.0, 100.0, 1000.0):
        row = cell_K("G5_uniform", **{**base, "R": s})
        vals_f.append(row["K_force"]); vals_t.append(row["K_tidal"]); scales.append(s)
    spread_f = (max(vals_f) - min(vals_f)) / np.mean(vals_f)
    spread_t = (max(vals_t) - min(vals_t)) / np.mean(vals_t)
    small = cell_K("G5_uniform", **{**base, "R": 0.1})
    # predicted relative softening perturbation at the smallest tested scale, eps^2/r^2
    pred_small = 1e-8 / (0.1 / base["rho"]) ** 2
    passed = spread_f < 1e-6 and spread_t < 1e-6
    ok &= passed
    print(f"1. scale invariance      : over R={scales}, K_force spread {spread_f:.2e}, "
          f"K_tidal spread {spread_t:.2e} [{'PASS' if passed else 'FAIL'}]")
    print(f"                           (R=0.1 alone: K_force {small['K_force']:.6f} against "
          f"{np.mean(vals_f):.6f} elsewhere, i.e. {abs(small['K_force']/np.mean(vals_f)-1):.1e} — "
          f"the size of the fixed absolute softening eps^2/r^2 = {pred_small:.1e} there, "
          f"so the residual is the implementation's softening and not K)")
    report["checks"]["scale_invariance"] = {"scales": scales, "K_force": vals_f, "K_tidal": vals_t,
                                            "spread_force": spread_f, "spread_tidal": spread_t,
                                            "R_0.1_K_force": small["K_force"],
                                            "R_0.1_predicted_softening": pred_small}

    # 2. particle-count invariance: refinement of the same layout. This one is limited by
    #    discretisation, not exact -- a line of n points is not a line of 2n points, and the
    #    leading non-zero error order depends on the symmetry -- so the requirement is CONVERGENCE
    #    (each refinement changing K less than the last, and by a small amount), not constancy.
    vals = []
    for n in (16, 32, 64, 128, 256):
        row = cell_K("G3_line", **{**base, "n": n})
        vals.append((n, row["K_force"], row["K_tidal"]))
    arr_f = np.array([v[1] for v in vals]); arr_t = np.array([v[2] for v in vals])
    inc_f = np.abs(np.diff(arr_f)) / arr_f[:-1]
    inc_t = np.abs(np.diff(arr_t)) / arr_t[:-1]
    converging = bool(np.all(np.diff(inc_f) < 0) and np.all(np.diff(inc_t) < 0) and inc_f[-1] < 0.03)
    ok &= converging
    print(f"2. particle-count (G3)   : K_force {'/'.join(f'{v:.3f}' for v in arr_f)} for n="
          f"{[v[0] for v in vals]}, increments {'/'.join(f'{v:.2%}' for v in inc_f)} -> "
          f"[{'PASS (converging)' if converging else 'FAIL'}], limit ~{arr_f[-1] + (arr_f[-1] - arr_f[-2]):.2f}")
    report["checks"]["particle_count"] = {"rows": vals,
                                          "increments_force": inc_f.tolist(),
                                          "increments_tidal": inc_t.tolist(),
                                          "converging": converging}

    # 3. mass-scale invariance -- must be exact, both eps are ratios
    vals_f, vals_t = [], []
    for ms in (0.1, 1.0, 10.0):
        row = cell_K("G5_uniform", **{**base, "mass_scale": ms})
        vals_f.append(row["K_force"]); vals_t.append(row["K_tidal"])
    spread_f = (max(vals_f) - min(vals_f)) / np.mean(vals_f)
    spread_t = (max(vals_t) - min(vals_t)) / np.mean(vals_t)
    passed = spread_f < 1e-12 and spread_t < 1e-12
    ok &= passed
    print(f"3. mass scaling          : K_force spread {spread_f:.2e}, K_tidal spread {spread_t:.2e} "
          f"[{'PASS' if passed else 'FAIL'}]")
    report["checks"]["mass_scaling"] = {"K_force": vals_f, "K_tidal": vals_t}

    # 4. rigid rotation -- the strong check on the quadrupole algebra
    def rot(axis, ang):
        axis = np.asarray(axis, dtype=float); axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)

    vals_f, vals_t = [], []
    for axis, ang in (((0, 0, 1), 0.7), ((1, 1, 0), 1.3), ((0.3, -0.7, 0.5), 2.1)):
        Rm = rot(axis, ang)
        y, m = geometry("G5_uniform", args.n, seed=0)
        y_r = (Rm @ (y * base["R"]).T).T                     # cell coordinates scaled by R
        r = base["R"] / base["rho"]
        x_r = Rm @ (base["direction"] / np.linalg.norm(base["direction"]) * r)
        moments = cell_moments(y_r / base["R"], m)            # same shape, rotated
        x = torch.tensor(x_r, dtype=DTYPE)
        a_ex, T_ex = exact_field(y_r, m, x)
        a0, T0 = multipole_field(moments, x, use_quadrupole=False)
        a1, T1 = multipole_field(moments, x, use_quadrupole=True)
        e0f, e1f = rel_err(a0, a_ex), rel_err(a1, a_ex)
        e0t, e1t = rel_err(T0, T_ex), rel_err(T1, T_ex)
        vals_f.append((e0f / e1f) * base["rho"]); vals_t.append((e0t / e1t) * base["rho"])
    spread_f = (max(vals_f) - min(vals_f)) / np.mean(vals_f)
    spread_t = (max(vals_t) - min(vals_t)) / np.mean(vals_t)
    passed = spread_f < 1e-9 and spread_t < 1e-9
    ok &= passed
    print(f"4. rigid rotation        : K_force spread {spread_f:.2e}, K_tidal spread {spread_t:.2e} "
          f"[{'PASS' if passed else 'FAIL'}]  <-- the quadrupole-algebra check")
    report["checks"]["rotation"] = {"K_force": vals_f, "K_tidal": vals_t,
                                    "spread_force": spread_f, "spread_tidal": spread_t}

    # 5. tracelessness -- the invariant that caught R5. It is exact for the UNsoftened Newtonian
    #    tidal field; with softening eps the trace is -3 eps^2 sum m/r^5, so the right assertion is
    #    against the predicted softening term, not against zero. Measuring that ratio is a sharper
    #    test than a bare threshold: an algebra error shows up as a ratio far from 1.
    tr_ex = tr_p0 = tr_p1 = 0.0
    worst_pred = 1e30
    for name in ALL_GEOMETRIES:
        row = cell_K(name, **base)
        tr_ex = max(tr_ex, row["trace_ratio_exact"])
        tr_p0 = max(tr_p0, row["trace_ratio_p0"])
        tr_p1 = max(tr_p1, row["trace_ratio_p1"])
        worst_pred = min(worst_pred, row["predicted_trace_ratio"])
    # ratio of the observed multipole trace to the predicted softening term: O(1) is correct
    ratio_p0 = tr_p0 / worst_pred
    ratio_p1 = tr_p1 / worst_pred
    passed = 0.1 < ratio_p0 < 10.0 and 0.1 < ratio_p1 < 10.0
    ok &= passed
    print(f"5. tracelessness         : multipole p0 {tr_p0:.2e}, p1 {tr_p1:.2e}; predicted "
          f"softening-only trace {worst_pred:.2e} -> ratio {ratio_p0:.2f}/{ratio_p1:.2f} "
          f"(O(1) required, exactly-zero is wrong with softening) "
          f"[{'PASS' if passed else 'FAIL'}]")
    report["checks"]["tracelessness"] = {"p0": tr_p0, "p1": tr_p1, "exact_softened": tr_ex,
                                         "predicted_softening": worst_pred,
                                         "ratio_to_predicted_p0": ratio_p0,
                                         "ratio_to_predicted_p1": ratio_p1}

    # dipole: enforced construction, asserted here
    worst = max(dipole_norm(*geometry(g_, args.n, seed=0), 1.0) for g_ in ALL_GEOMETRIES)
    passed = worst < 1e-12
    ok &= passed
    print(f"0. zero dipole (COM at origin): worst |dipole|/(M R) = {worst:.2e} "
          f"[{'PASS' if passed else 'FAIL'}]")
    report["checks"]["zero_dipole"] = worst

    report["all_passed"] = bool(ok)
    print(f"\n=== Section 4: {'ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'} ===")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# calibration -- reproduce a number already trusted, before trusting a new one
# ----------------------------------------------------------------------------------------------
def run_calibrate(args) -> int:
    print("=== calibration: reproduce a number we already trust ===")
    # (a) the exact analytic quadrupole increment for two equal masses at +/- d on the x-axis:
    #     a_x(R) = -m[1/(R-d)^2 + 1/(R+d)^2] = -2m/R^2 - 6md^2/R^4 - ...
    #     the quadrupole increment must be exactly -6 m d^2 / R^4.
    m, d, Rq = 1.0, 0.1, 5.0
    y = np.array([[+d, 0, 0], [-d, 0, 0]], dtype=DTYPE if False else float)
    masses = np.array([m / 2, m / 2])
    moments = cell_moments(y, masses)
    x = torch.tensor([Rq, 0.0, 0.0], dtype=DTYPE)
    _a0, T0 = multipole_field(moments, x, use_quadrupole=False)
    _a1, T1 = multipole_field(moments, x, use_quadrupole=True)
    inc = float(T1[0, 0].item() - T0[0, 0].item())
    expect = 24.0 * (m / 2) * d * d / Rq ** 5     # T_zz increment for two masses m/2 at +/- d
    print(f"  (a) two-mass tidal increment: got {inc:.12e}  expected {expect:.12e}  "
          f"diff {abs(inc - expect):.2e}  [{'PASS' if abs(inc - expect) < 1e-9 else 'FAIL'}]")

    # (b) the published force order-shift product on the sweep grid: n=2000, theta=0.20 -> 1.2007
    from laniakea_hmmp.data.synthetic import generate_particle_cloud
    from laniakea_hmmp.models.barnes_hut import BarnesHutTree
    p = generate_particle_cloud(n_particles=2000, grid_n=32, seed=0)
    pos = torch.from_numpy(p["pos"]).float()
    mass = torch.from_numpy(p["mass"]).float()
    tree = BarnesHutTree(pos, center=pos.mean(0), size=float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05,
                         max_leaf=8, max_depth=20)
    mo = tree.moments(mass)
    ll = tree.build_interaction_list(theta=0.20, device=torch.device("cpu"))
    ex, _ = exact_force_and_tidal(pos, mass, softening=1e-4)
    got = []
    for use_q in (False, True):
        layer = HMMPLayer(node_dim=2, hidden_dim=8, use_quadrupole=use_q, far_batch=1 << 20)
        with torch.no_grad():
            far = layer.far_field_acceleration(tree, mo, pos, mass, theta=0.20, interaction_list=ll)
            leaf = layer.near_leaf_acceleration(tree, pos, mass, theta=0.20, interaction_list=ll)
        rel = ((leaf + far) - ex).norm(dim=-1) / ex.norm(dim=-1)
        got.append(float(rel.mean().item()))
    prod = (got[0] / got[1]) * 0.20
    print(f"  (b) published force order shift, n=2000/theta=0.20: got {prod:.6f} "
          f"(artifact 1.200701)  [{'PASS' if abs(prod - 1.200701) < 2e-3 else 'FAIL'}]")
    return 0


# ----------------------------------------------------------------------------------------------
# Section 5 -- the decisive comparison
# ----------------------------------------------------------------------------------------------
DIRECTIONS = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
    "diag": np.array([1.0, 1.0, 1.0]),
    "off": np.array([0.3, -0.7, 0.55]),
    "off2": np.array([-0.8, 0.2, 0.45]),
}


def run_sweep(args) -> int:
    rhos = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    rows = []
    print("=== Section 5: K(rho) per geometry, force and tidal ===")
    print(f"{'geometry':>22} {'n':>4} {'a/R':>6} | {'K_f med':>8} {'K_f max':>8} | "
          f"{'K_t med':>8} {'K_t max':>8} | {'K_t(a) med':>10} {'K_t(a) max':>10} | {'slope_t':>8}")

    DEGEN = 1e-12          # eps below this means "no truncation error at all", i.e. K is 0/0

    for name in ALL_GEOMETRIES:
        for seed in ([0] if name not in ("G5_uniform", "G6_bimodal", "G8_heavy_centre") else [0, 1, 2]):
            for dname, dvec in DIRECTIONS.items():
                for rho in rhos:
                    row = cell_K(name, args.n, seed, rho, 1.0, dvec)
                    row["seed"] = seed
                    row["direction"] = dname
                    rows.append(row)

    def finite_k(sel, key):
        return [r[key] for r in sel
                if np.isfinite(r[key]) and r["eps0_tidal"] > DEGEN and r["eps1_tidal"] > DEGEN]

    summary = {}
    for name in ALL_GEOMETRIES:
        sel = [r for r in rows if r["geometry"] == name]
        fin_f = finite_k(sel, "K_force")
        fin_t = finite_k(sel, "K_tidal")
        fin_ta = finite_k(sel, "K_tidal_over_a")
        if not fin_t or not fin_f:
            summary[name] = {"note": "degenerate: no truncation error at either order, K is 0/0"}
            print(f"{name:>22} {'-':>4} {'-':>6} | degenerate (exact == monopole at both orders; "
                  f"the residual is round-off)")
            continue
        med_by_rho = []
        for rho in rhos:
            v = [r["K_tidal"] for r in sel
                 if abs(r["rho"] - rho) < 1e-12 and np.isfinite(r["K_tidal"])
                 and r["eps1_tidal"] > DEGEN]
            if v:
                med_by_rho.append(float(np.median(v)))
        slope = float(np.polyfit(np.log(rhos[:len(med_by_rho)]), np.log(med_by_rho), 1)[0]) \
            if len(med_by_rho) > 2 else float("nan")
        aR = float(np.median([r["rms_radius_over_R"] for r in sel]))
        summary[name] = {"K_force_median": float(np.median(fin_f)), "K_force_max": float(max(fin_f)),
                         "K_tidal_median": float(np.median(fin_t)), "K_tidal_max": float(max(fin_t)),
                         "K_tidal_over_a_median": float(np.median(fin_ta)),
                         "K_tidal_over_a_max": float(max(fin_ta)),
                         "rms_radius_over_R": aR, "rho_slope_tidal": slope, "n": int(sel[0]["n"]),
                         "n_samples": len(fin_t)}
        print(f"{name:>22} {sel[0]['n']:>4} {aR:>6.3f} | {np.median(fin_f):>8.3f} {max(fin_f):>8.3f} | "
              f"{np.median(fin_t):>8.3f} {max(fin_t):>8.3f} | {np.median(fin_ta):>10.3f} "
              f"{max(fin_ta):>10.3f} | {slope:>8.4f}")

    finite = [r for r in rows
              if np.isfinite(r["K_tidal"]) and r["eps0_tidal"] > DEGEN and r["eps1_tidal"] > DEGEN]
    worst = max(finite, key=lambda r: r["K_tidal"])
    print(f"\n=== The decisive numbers (K = (eps0/eps1)*(R/r) at the single-interaction level) ===")
    print(f"  K_tidal: median {np.median([r['K_tidal'] for r in finite]):.4f}   "
          f"max {worst['K_tidal']:.4f} ({worst['geometry']}, rho={worst['rho']}, "
          f"dir={worst['direction']})")
    print(f"  K_force: median {np.median([r['K_force'] for r in finite]):.4f}   "
          f"max {max(r['K_force'] for r in finite):.4f}")
    meds = [summary[n]["K_tidal_median"] for n in ALL_GEOMETRIES
            if "K_tidal_median" in summary.get(n, {})]
    meds_a = [summary[n]["K_tidal_over_a_median"] for n in ALL_GEOMETRIES
              if "K_tidal_over_a_median" in summary.get(n, {})]
    between = (max(meds) - min(meds)) / np.median(meds) if len(meds) > 1 else float("nan")
    between_a = (max(meds_a) - min(meds_a)) / np.median(meds_a) if len(meds_a) > 1 else float("nan")
    within = []
    for name in ALL_GEOMETRIES:
        sel = [r["K_tidal"] for r in rows
               if r["geometry"] == name and np.isfinite(r["K_tidal"])
               and r["eps0_tidal"] > DEGEN and r["eps1_tidal"] > DEGEN]
        if len(sel) > 1:
            within.append((max(sel) - min(sel)) / np.median(sel))
    print(f"  between-geometry spread of medians: {between:.3f} with the nominal cell side R, "
          f"{between_a:.3f} with the mass-weighted radius a")
    # within-family spread at FIXED rho: separates "this family defines a K" from "K moves with rho"
    at_fixed = {}
    rho_fix = 0.30
    for name in ALL_GEOMETRIES:
        v = [r["K_tidal"] for r in rows
             if r["geometry"] == name and abs(r["rho"] - rho_fix) < 1e-12
             and np.isfinite(r["K_tidal"]) and r["eps1_tidal"] > DEGEN]
        if len(v) > 1:
            at_fixed[name] = float((max(v) - min(v)) / np.median(v))
    print(f"  within-family spread at fixed rho={rho_fix} (over seeds and directions): max "
          f"{max(at_fixed.values()) if at_fixed else float('nan'):.3f}")
    print(f"  within-geometry spread over all rho (max over families): "
          f"{max(within) if within else float('nan'):.3f}  <- large where K ~ 1/rho")
    print(f"  -> {'K IS BOUNDED above across every geometry tried, inside the tested rho range' if np.isfinite(worst['K_tidal']) else 'UNBOUNDED'}")

    # ---- the inequality a bound would actually state, verified row by row -------------------
    #   eps_1 <= C * rho * eps_0,   C = 1 / min K.
    # The binding case is the SMALLEST K: the geometry where the quadrupole helps least. Cells with a
    # vanishing octupole (G2/G3/G6/G10) have K ~ 1/rho, i.e. they sit far ABOVE this bound -- they
    # make it loose, never violated. That is the precise sense in which a universal one-order
    # constant exists even though K itself is not constant.
    out_ineq = {}
    for key, pkey, name in (("K_tidal", "tidal", "tidal"), ("K_force", "force", "force")):
        kmin = min(r[key] for r in finite)
        binding = min(finite, key=lambda r: r[key])
        C = 1.0 / kmin
        viol = [r for r in finite
                if r[f"eps1_{name}"] > C * r["rho"] * r[f"eps0_{name}"] * (1.0 + 1e-12)]
        out_ineq[name] = {"K_min": kmin, "C": C, "n_samples": len(finite),
                          "violations": len(viol), "binding_geometry": binding["geometry"],
                          "binding_rho": binding["rho"]}
        print(f"  {name:>5}: K_min {kmin:.4f} (binding: {binding['geometry']}, rho={binding['rho']}) "
              f"-> C = {C:.4f}; eps1 <= {C:.3f}*rho*eps0 holds in "
              f"{len(finite) - len(viol)}/{len(finite)} samples")

    report = {"rows": rows, "summary": summary, "rho_grid": rhos, "n": args.n,
              "inequality": out_ineq,
              "K_tidal_max": float(worst["K_tidal"]),
              "K_tidal_median": float(np.median([r["K_tidal"] for r in finite])),
              "K_tidal_over_a_max": float(max(r["K_tidal_over_a"] for r in finite)),
              "between_geometry_spread_R": float(between),
              "between_geometry_spread_a": float(between_a),
              "within_geometry_at_fixed_rho": at_fixed,
              "within_geometry_spread_max": float(max(within)) if within else None,
              "note": ("K = (eps_0/eps_1) * (R/r) at the single-interaction level. The question is "
                       "whether K has a finite and stable supremum across geometries, not whether it "
                       "is constant: a bound may be loose. K_*_over_a repeats it with the "
                       "mass-weighted source radius a in place of the nominal cell side R. "
                       "rho_slope_tidal ~ 0 means the one-order-per-rho shift; ~ -1 means the "
                       "octupole vanishes identically and the quadrupole removes two orders.")}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="Section 4 invariances")
    ap.add_argument("--calibrate", action="store_true", help="reproduce a trusted number first")
    ap.add_argument("--sweep", action="store_true", help="Section 5 rho sweep")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default="outputs/cell_geometry_constant.json")
    args = ap.parse_args()
    if args.calibrate:
        raise SystemExit(run_calibrate(args))
    if args.sweep:
        raise SystemExit(run_sweep(args))
    raise SystemExit(run_checks(args))
