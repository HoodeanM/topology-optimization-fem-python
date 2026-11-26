"""
2D Compliance-Minimization Topology Optimization (SIMP + Q4 FEM + Sensitivity Filter).

Implements a modular, sparse-matrix 2D plane-stress finite element solver and
Solid Isotropic Material with Penalization (SIMP) optimizer with Optimality
Criteria (OC) updates for classic structural benchmarks (MBB beam and cantilever).

References:
    - Sigmund, O. (2001). A 99 line topology optimization code written in Matlab.
      Structural and Multidisciplinary Optimization, 21(2), 120-127.
    - Andreassen, E., Clausen, A., Schevenels, M., Lazarov, B. S., & Sigmund, O. (2011).
      Efficient topology optimization in MATLAB using 88 lines of code.
      Structural and Multidisciplinary Optimization, 43(1), 1-16.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve


@dataclass
class TopOptConfig:
    """Configuration parameters for 2D SIMP topology optimization."""
    nelx: int = 80
    nely: int = 40
    volfrac: float = 0.40
    penal: float = 3.0
    rmin: float = 2.0
    ft: Literal["sensitivity", "density"] = "sensitivity"
    problem: Literal["mbb", "cantilever"] = "mbb"
    E0: float = 1.0
    Emin: float = 1e-9
    nu: float = 0.3
    max_iter: int = 120
    tol: float = 0.01


@dataclass
class TopOptResult:
    """Outputs returned by the SIMP topology optimization solver."""
    densities: np.ndarray
    compliance_history: list[float]
    change_history: list[float]
    volume_history: list[float]
    iterations: int


def element_stiffness_matrix(nu: float = 0.3) -> np.ndarray:
    """Compute the 8x8 unit-thickness plane-stress Q4 element stiffness matrix."""
    k = np.array([
        1 / 2 - nu / 6,
        1 / 8 + nu / 8,
        -1 / 4 - nu / 12,
        -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12,
        -1 / 8 - nu / 8,
        nu / 6,
        1 / 8 - 3 * nu / 8,
    ])
    KE = (1.0 / (1.0 - nu ** 2)) * np.array([
        [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
        [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
        [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
        [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
        [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
        [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
        [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
        [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]],
    ])
    return KE


def build_filter_matrix(nelx: int, nely: int, rmin: float) -> Tuple[csc_matrix, np.ndarray]:
    """Assemble the sparse linear-cone spatial filter matrix H and row sums Hs."""
    nfilter = int(nelx * nely * ((2 * (np.ceil(rmin) - 1) + 1) ** 2))
    iH = np.zeros(nfilter, dtype=np.int32)
    jH = np.zeros(nfilter, dtype=np.int32)
    sH = np.zeros(nfilter, dtype=np.float64)
    cc = 0
    for i in range(nelx):
        for j in range(nely):
            row = i * nely + j
            kk1 = int(np.maximum(i - (np.ceil(rmin) - 1), 0))
            kk2 = int(np.minimum(i + np.ceil(rmin), nelx))
            ll1 = int(np.maximum(j - (np.ceil(rmin) - 1), 0))
            ll2 = int(np.minimum(j + np.ceil(rmin), nely))
            for k in range(kk1, kk2):
                for l in range(ll1, ll2):
                    col = k * nely + l
                    fac = rmin - np.sqrt((i - k) ** 2 + (j - l) ** 2)
                    if fac > 0.0:
                        iH[cc] = row
                        jH[cc] = col
                        sH[cc] = fac
                        cc += 1
    H = coo_matrix((sH[:cc], (iH[:cc], jH[:cc])), shape=(nelx * nely, nelx * nely)).tocsc()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs


def setup_boundary_conditions(
    nelx: int, nely: int, problem: Literal["mbb", "cantilever"]
) -> Tuple[np.ndarray, np.ndarray]:
    """Define load vector f and free DOF indices for MBB or cantilever beam."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    f = np.zeros(ndof, dtype=np.float64)
    all_dofs = np.arange(ndof)

    if problem == "mbb":
        # Symmetry along left edge (x=0), roller at bottom-right corner, unit downward load at top-left
        fixed = np.union1d(
            np.arange(0, 2 * (nely + 1), 2),
            np.array([2 * (nelx + 1) * (nely + 1) - 1]),
        )
        f[1] = -1.0
    elif problem == "cantilever":
        # Clamped left edge, unit downward load at mid-height of right edge
        fixed = np.arange(0, 2 * (nely + 1))
        mid_node = nelx * (nely + 1) + (nely // 2)
        f[2 * mid_node + 1] = -1.0
    else:
        raise ValueError(f"Unsupported problem type: {problem}")

    free = np.setdiff1d(all_dofs, fixed)
    return f, free


def oc_update(
    x: np.ndarray,
    dc: np.ndarray,
    dv: np.ndarray,
    volfrac: float,
    H: csc_matrix,
    Hs: np.ndarray,
    ft: Literal["sensitivity", "density"],
) -> Tuple[np.ndarray, np.ndarray]:
    """Optimality Criteria (OC) density update with bisection for the volume constraint."""
    l1, l2, move = 0.0, 1e9, 0.2
    xnew = x.copy()
    xphys = x.copy()
    while (l2 - l1) / (l1 + l2 + 1e-12) > 1e-3:
        lmid = 0.5 * (l2 + l1)
        B_e = np.sqrt(np.maximum(-dc / (dv * lmid + 1e-15), 1e-15))
        xnew = np.maximum(
            0.0,
            np.maximum(
                x - move,
                np.minimum(1.0, np.minimum(x + move, x * B_e)),
            ),
        )
        if ft == "density":
            xphys = np.asarray(H @ xnew).ravel() / Hs
        else:
            xphys = xnew
        if xphys.mean() > volfrac:
            l1 = lmid
        else:
            l2 = lmid
    return xnew, xphys


def run_simp(cfg: TopOptConfig, verbose: bool = False) -> TopOptResult:
    """Solve the 2D minimum-compliance SIMP topology optimization problem."""
    nelx, nely = cfg.nelx, cfg.nely
    nelem = nelx * nely
    ndof = 2 * (nelx + 1) * (nely + 1)

    KE = element_stiffness_matrix(cfg.nu)
    edofMat = np.zeros((nelem, 8), dtype=np.int32)
    for elx in range(nelx):
        for ely in range(nely):
            el = ely + elx * nely
            n1 = (nely + 1) * elx + ely
            n2 = (nely + 1) * (elx + 1) + ely
            edofMat[el, :] = [
                2 * n1 + 2, 2 * n1 + 3,
                2 * n2 + 2, 2 * n2 + 3,
                2 * n2,     2 * n2 + 1,
                2 * n1,     2 * n1 + 1,
            ]

    iK = np.kron(edofMat, np.ones((8, 1), dtype=np.int32)).ravel()
    jK = np.kron(edofMat, np.ones((1, 8), dtype=np.int32)).ravel()

    H, Hs = build_filter_matrix(nelx, nely, cfg.rmin)
    f, free = setup_boundary_conditions(nelx, nely, cfg.problem)

    x = np.full(nelem, cfg.volfrac, dtype=np.float64)
    xphys = x.copy()
    u = np.zeros(ndof, dtype=np.float64)

    comp_hist: list[float] = []
    change_hist: list[float] = []
    vol_hist: list[float] = []

    it = 0
    change = 1.0
    while change > cfg.tol and it < cfg.max_iter:
        it += 1
        # 1. Assemble global stiffness matrix and solve K u = f
        E_elem = cfg.Emin + (xphys ** cfg.penal) * (cfg.E0 - cfg.Emin)
        sK = (KE.ravel()[:, None] * E_elem[None, :]).T.ravel()
        K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        u[free] = spsolve(K[free, :][:, free], f[free])

        # 2. Objective (compliance) and analytical adjoint sensitivity dc/dx
        ue = u[edofMat]
        ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
        compliance = float(np.sum(E_elem * ce))
        dc = -cfg.penal * (cfg.E0 - cfg.Emin) * (xphys ** (cfg.penal - 1.0)) * ce
        dv = np.ones(nelem, dtype=np.float64)

        # 3. Apply sensitivity or density filter
        if cfg.ft == "sensitivity":
            dc = np.asarray(H @ (x * dc)).ravel() / (Hs * np.maximum(1e-3, x))
        elif cfg.ft == "density":
            dc = np.asarray(H @ (dc / Hs)).ravel()
            dv = np.asarray(H @ (dv / Hs)).ravel()

        # 4. Optimality Criteria (OC) update
        xnew, xphys = oc_update(x, dc, dv, cfg.volfrac, H, Hs, cfg.ft)
        change = float(np.max(np.abs(xnew - x)))
        x = xnew

        comp_hist.append(compliance)
        change_hist.append(change)
        vol_hist.append(float(xphys.mean()))

        if verbose and (it == 1 or it % 10 == 0 or change <= cfg.tol):
            print(
                f"Iter {it:3d} | Compliance: {compliance:8.3f} | "
                f"Vol: {xphys.mean():.3f} | Max Δx: {change:.4f}"
            )

    return TopOptResult(
        densities=xphys.reshape((nelx, nely)).T,
        compliance_history=comp_hist,
        change_history=change_hist,
        volume_history=vol_hist,
        iterations=it,
    )


if __name__ == "__main__":
    cfg = TopOptConfig(nelx=90, nely=30, volfrac=0.40, penal=3.0, rmin=2.0, problem="mbb")
    res = run_simp(cfg, verbose=True)
    print(f"Converged in {res.iterations} iterations | Final compliance: {res.compliance_history[-1]:.3f}")
