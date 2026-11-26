# 2D Topology Optimization & Parametric Sensitivity Sandbox (Python / SciPy)

A clean, modular Python implementation of **2D compliance-minimization topology optimization** using the **Solid Isotropic Material with Penalization (SIMP)** method, **4-node bilinear quadrilateral (Q4) finite elements**, **analytical adjoint sensitivity analysis**, **spatial sensitivity/density filtering**, and an **Optimality Criteria (OC)** solver.

This repository serves as a reproducible computational mechanics sandbox exploring finite-element assembly, gradient-based structural optimization, and parametric sensitivity analysis over volume fraction and mesh-independent filter radii.

## Formulation

The minimum-compliance problem is solved over a discretized design domain of $N$ finite elements with design variables $\mathbf{x} \in [0, 1]^N$:

$$\min_{\mathbf{x}} \; c(\mathbf{x}) = \mathbf{U}^T \mathbf{K}(\mathbf{x}) \mathbf{U} = \sum_{e=1}^{N} E_e(x_e) \, \mathbf{u}_e^T \mathbf{k}_0 \mathbf{u}_e$$

subject to static equilibrium $\mathbf{K}(\mathbf{x})\mathbf{U} = \mathbf{F}$ and a volume constraint $\frac{V(\mathbf{x})}{V_0} \le V_f$, using the modified SIMP interpolation:

$$E_e(x_e) = E_{\min} + x_e^p (E_0 - E_{\min}), \quad p = 3.0$$

Analytical sensitivities $\frac{\partial c}{\partial x_e} = -p (E_0 - E_{\min}) x_e^{p-1} \mathbf{u}_e^T \mathbf{k}_0 \mathbf{u}_e$ are regularized via a linear-cone spatial filter to prevent checkerboarding and mesh dependency.

## Benchmark Results

### Half-MBB Beam & Cantilever Beam
![Optimized Topologies](results/mbb_topology.png)

### Parametric Volume-Fraction Trade-Off & Filter-Radius Convergence
![Sensitivity and Convergence Study](results/sensitivity_convergence.png)

## Quick Start

```python
from simp_topopt import TopOptConfig, run_simp

cfg = TopOptConfig(nelx=80, nely=40, volfrac=0.40, penal=3.0, rmin=2.0, problem="mbb")
res = run_simp(cfg, verbose=True)
print(f"Converged in {res.iterations} iterations | Final compliance: {res.compliance_history[-1]:.2f}")
```
from simp_topopt import TopOptConfig, run_simp

cfg = TopOptConfig(nelx=80, nely=40, volfrac=0.40, penal=3.0, rmin=2.0, problem="mbb")
res = run_simp(cfg, verbose=True)
print(f"Converged in {res.iterations} iterations | Final compliance: {res.compliance_history[-1]:.2f}")pip install -r requirements.txt
python simp_topopt.py
python sensitivity_study.py
```

## Repository Structure

* `simp_topopt.py` — Sparse Q4 FEM assembly (`scipy.sparse`), analytical sensitivity evaluation, sensitivity/density filtering, and OC optimizer.
* `sensitivity_study.py` — Parametric sweep over target volume fraction ($V_f$) and filter radius ($r_{\min}$) with automated figure generation.
* `results/` — Generated benchmark topologies and sensitivity/convergence plots.

## References

1. Sigmund, O. (2001). *A 99 line topology optimization code written in Matlab*. Structural and Multidisciplinary Optimization, 21(2), 120–127.
2. Andreassen, E., Clausen, A., Schevenels, M., Lazarov, B. S., & Sigmund, O. (2011). *Efficient topology optimization in MATLAB using 88 lines of code*. Structural and Multidisciplinary Optimization, 43(1), 1–16.
