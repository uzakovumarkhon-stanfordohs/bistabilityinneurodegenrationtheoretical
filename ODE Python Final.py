"""
ROS–Nrf2–NLRP3 bistability model
================================

Umarkhon Uzakov's reproducible numerical analysis of a three-variable nonlinear ODE model.

IMPORTANT SCIENTIFIC SCOPE
--------------------------
This script tests whether the specified mathematical model admits multiple
stable equilibria and hysteresis. It does NOT establish that the same
bistability has been experimentally observed in Parkinson's disease, ALS, or
any other disease.

The parameter values below are the values supplied for this model. Unless
independently supported by experimental measurements or published sources,
they should be described in a manuscript as assumed/exploratory parameters,
not as validated biological constants.

Model:
    dR/dt = kprod + alpha*I - beta*N*R - delta*R
    dN/dt = ks*R**n/(KN**n + R**n) - kd*N
    dI/dt = gamma*R**m/(KI**m + R**m) - mu*I

Equilibrium reduction:
    N*(R) = (ks/kd) * R**n/(KN**n + R**n)
    I*(R) = (gamma/mu) * R**m/(KI**m + R**m)
    kprod = G(R) = beta*N*(R)*R + delta*R - alpha*I*(R)

A fold bifurcation occurs where dG/dR = 0.

Outputs are written to ./ros_nrf2_nlrp3_results/
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# 1. MODEL PARAMETERS AND NUMERICAL SETTINGS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Parameters:
    n: float = 2.0
    m: float = 2.0
    KN: float = 2.165
    KI: float = 3.934
    ks: float = 0.625
    kd: float = 0.157
    gamma: float = 2.734
    mu: float = 0.251
    alpha: float = 0.695
    beta: float = 0.235
    delta: float = 0.375


P = Parameters()

KPROD_MIN = 0.02
KPROD_MAX = 0.16
N_K_VALUES = 500

# Broad positive search interval for the equilibrium reduction.
R_MIN = 1.0e-8
R_MAX = 1.0e3
N_ROOT_SCAN = 8000

# Sensitivity perturbation. This is a local robustness analysis, not a
# statistical confidence interval.
SENSITIVITY_FRACTION = 0.10

# Finite-rate sweep settings. Increase SWEEP_DURATION to make the ramp slower.
SWEEP_DURATION = 1200.0
N_SWEEP_OUTPUT = 2401
SOLVER_RTOL = 1.0e-8
SOLVER_ATOL = 1.0e-10

OUT = Path("ros_nrf2_nlrp3_results")
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 2. MODEL, EQUILIBRIA, AND ANALYTICAL JACOBIAN
# ---------------------------------------------------------------------------

def hill(x: float | np.ndarray, K: float, h: float):
    """Hill response for nonnegative x."""
    x = np.asarray(x)
    xh = np.power(np.maximum(x, 0.0), h)
    Kh = K ** h
    return xh / (Kh + xh)


def rhs(t, y, kprod, p: Parameters = P):
    """Right-hand side of the ROS, Nrf2, NLRP3 ODE system."""
    R, N, I = np.maximum(np.asarray(y, dtype=float), 0.0)

    dR = kprod + p.alpha * I - p.beta * N * R - p.delta * R
    dN = p.ks * hill(R, p.KN, p.n) - p.kd * N
    dI = p.gamma * hill(R, p.KI, p.m) - p.mu * I
    return np.array([dR, dN, dI], dtype=float)


def equilibrium_N(R, p: Parameters = P):
    return (p.ks / p.kd) * hill(R, p.KN, p.n)


def equilibrium_I(R, p: Parameters = P):
    return (p.gamma / p.mu) * hill(R, p.KI, p.m)


def equilibrium_kprod(R, p: Parameters = P):
    """Parameter value required for an equilibrium at ROS level R."""
    N = equilibrium_N(R, p)
    I = equilibrium_I(R, p)
    return p.beta * N * R + p.delta * R - p.alpha * I


def equilibrium_curve_derivative(R, p: Parameters = P):
    """Analytical derivative dG/dR for the equilibrium reduction."""
    R = float(R)

    def hill_derivative(x, K, h):
        if x <= 0:
            return 0.0
        Kh = K ** h
        return h * (K ** h) * (x ** (h - 1)) / ((Kh + x ** h) ** 2)

    N = equilibrium_N(R, p)
    I = equilibrium_I(R, p)
    dN = (p.ks / p.kd) * hill_derivative(R, p.KN, p.n)
    dI = (p.gamma / p.mu) * hill_derivative(R, p.KI, p.m)

    return p.beta * (N + R * dN) + p.delta - p.alpha * dI


def jacobian(y, p: Parameters = P):
    """Analytical Jacobian of the three-dimensional ODE system."""
    R, N, I = np.maximum(np.asarray(y, dtype=float), 0.0)

    def hill_derivative(x, K, h):
        if x <= 0:
            return 0.0
        return h * (K ** h) * (x ** (h - 1)) / ((K ** h + x ** h) ** 2)

    dNR = p.ks * hill_derivative(R, p.KN, p.n)
    dIR = p.gamma * hill_derivative(R, p.KI, p.m)

    return np.array([
        [-p.beta * N - p.delta, -p.beta * R, p.alpha],
        [dNR, -p.kd, 0.0],
        [dIR, 0.0, -p.mu],
    ], dtype=float)


def classify_stability(y, p: Parameters = P):
    """Return eigenvalues and local stability classification."""
    eig = np.linalg.eigvals(jacobian(y, p))
    max_real = float(np.max(np.real(eig)))
    if max_real < -1.0e-7:
        label = "stable"
    elif max_real > 1.0e-7:
        label = "unstable"
    else:
        label = "marginal_or_near_fold"
    return eig, max_real, label


# ---------------------------------------------------------------------------
# 3. NUMERICAL FOLD AND EQUILIBRIUM DETECTION
# ---------------------------------------------------------------------------

def equilibrium_curve_derivative_array(R, p: Parameters = P):
    """Vectorized analytical derivative dG/dR."""
    R = np.asarray(R, dtype=float)

    def hill_derivative_array(x, K, h):
        Kh = K ** h
        return h * Kh * np.power(x, h - 1) / np.square(Kh + np.power(x, h))

    N = (p.ks / p.kd) * hill(R, p.KN, p.n)
    dN = (p.ks / p.kd) * hill_derivative_array(R, p.KN, p.n)
    dI = (p.gamma / p.mu) * hill_derivative_array(R, p.KI, p.m)
    return p.beta * (N + R * dN) + p.delta - p.alpha * dI


def equilibrium_kprod_array(R, p: Parameters = P):
    """Vectorized equilibrium curve G(R)."""
    N = (p.ks / p.kd) * hill(R, p.KN, p.n)
    I = (p.gamma / p.mu) * hill(R, p.KI, p.m)
    return p.beta * N * R + p.delta * R - p.alpha * I


def _refine_sign_change_roots(grid, values, function):
    """Refine all sign-changing roots in a precomputed scan."""
    indices = np.flatnonzero(values[:-1] * values[1:] < 0)
    roots = []
    for i in indices:
        root = brentq(function, float(grid[i]), float(grid[i + 1]),
                      xtol=1.0e-13, rtol=1.0e-12)
        if not roots or all(abs(root - old) / max(root, old, 1e-12) > 1e-6
                            for old in roots):
            roots.append(float(root))
    return roots


def find_fold_points(p: Parameters = P):
    """
    Find positive roots of dG/dR=0 by logarithmic scanning and Brent
    refinement. The scan can miss tangential roots that do not change sign;
    this limitation is noted in the manuscript guidance.
    """
    grid = np.geomspace(R_MIN, R_MAX, N_ROOT_SCAN)
    deriv = equilibrium_curve_derivative_array(grid, p)
    roots = _refine_sign_change_roots(
        grid, deriv, lambda r: equilibrium_curve_derivative(r, p)
    )

    folds = []
    for r in roots:
        k = float(equilibrium_kprod(r, p))
        if KPROD_MIN <= k <= KPROD_MAX:
            folds.append({
                "R_fold": float(r),
                "N_fold": float(equilibrium_N(r, p)),
                "I_fold": float(equilibrium_I(r, p)),
                "kprod_fold": k,
            })
    return sorted(folds, key=lambda x: x["kprod_fold"])


def find_equilibria(kprod, p: Parameters = P):
    """Find all positive equilibria at a specified kprod."""
    grid = np.geomspace(R_MIN, R_MAX, N_ROOT_SCAN)
    values = equilibrium_kprod_array(grid, p) - kprod
    roots = _refine_sign_change_roots(
        grid, values, lambda r: equilibrium_kprod(r, p) - kprod
    )

    equilibria = []
    for R in sorted(roots):
        N = float(equilibrium_N(R, p))
        I = float(equilibrium_I(R, p))
        y = np.array([R, N, I])
        eig, max_real, stability = classify_stability(y, p)
        equilibria.append({
            "kprod": float(kprod),
            "R": float(R),
            "N": N,
            "I": I,
            "stability": stability,
            "max_real_eigenvalue": max_real,
            "eigenvalue_1_real": float(np.real(eig[0])),
            "eigenvalue_1_imag": float(np.imag(eig[0])),
            "eigenvalue_2_real": float(np.real(eig[1])),
            "eigenvalue_2_imag": float(np.imag(eig[1])),
            "eigenvalue_3_real": float(np.real(eig[2])),
            "eigenvalue_3_imag": float(np.imag(eig[2])),
        })
    return equilibria


# ---------------------------------------------------------------------------
# 4. BIFURCATION DIAGRAM AND EQUILIBRIUM DATA
# ---------------------------------------------------------------------------

def build_bifurcation_data():
    k_values = np.linspace(KPROD_MIN, KPROD_MAX, N_K_VALUES)
    rows = []
    for k in k_values:
        for eq in find_equilibria(k):
            rows.append(eq)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "equilibria_and_stability.csv", index=False)
    return df


def plot_bifurcation(df, folds):
    variables = [
        ("R", "Equilibrium ROS (R*)"),
        ("N", "Equilibrium Nrf2 (N*)"),
        ("I", "Equilibrium NLRP3 (I*)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, (column, ylabel) in zip(axes, variables):
        if not df.empty:
            for stability, marker, label in [
                ("stable", "-", "Stable"),
                ("unstable", "--", "Unstable"),
                ("marginal_or_near_fold", ":", "Marginal / near fold"),
            ]:
                subset = df[df["stability"] == stability]
                if not subset.empty:
                    ax.scatter(
                        subset["kprod"], subset[column],
                        s=8, alpha=0.75, label=label
                    )
        for fold in folds:
            ax.axvline(fold["kprod_fold"], linestyle=":", linewidth=1)
        ax.set_xlabel("ROS production parameter (kprod)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Equilibrium bifurcation structure of the ROS–Nrf2–NLRP3 model")
    fig.savefig(OUT / "bifurcation_diagrams.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. QUASI-STATIC HYSTERESIS BY STABLE-BRANCH CONTINUATION
# ---------------------------------------------------------------------------

def stable_equilibria(k):
    return [e for e in find_equilibria(k) if e["stability"] == "stable"]


def follow_stable_branch(k_values, initial_choice):
    """Track the nearest stable equilibrium as the parameter is stepped."""
    tracked = []
    previous = None

    for index, k in enumerate(k_values):
        candidates = stable_equilibria(k)
        if not candidates:
            tracked.append({"kprod": float(k), "R": np.nan,
                            "N": np.nan, "I": np.nan})
            continue

        if previous is None:
            chosen = candidates[0] if initial_choice == "low" else candidates[-1]
        else:
            chosen = min(
                candidates,
                key=lambda e: (e["R"] - previous["R"]) ** 2
                            + (e["N"] - previous["N"]) ** 2
                            + (e["I"] - previous["I"]) ** 2
            )

        previous = chosen
        tracked.append({
            "kprod": float(k),
            "R": chosen["R"],
            "N": chosen["N"],
            "I": chosen["I"],
        })
    return pd.DataFrame(tracked)


def make_quasistatic_hysteresis():
    up_k = np.linspace(KPROD_MIN, KPROD_MAX, N_K_VALUES)
    down_k = up_k[::-1]

    up = follow_stable_branch(up_k, "low")
    down = follow_stable_branch(down_k, "high")
    up["direction"] = "increasing_kprod"
    down["direction"] = "decreasing_kprod"

    result = pd.concat([up, down], ignore_index=True)
    result.to_csv(OUT / "quasistatic_hysteresis.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(up["kprod"], up["R"], label="Increasing kprod")
    ax.plot(down["kprod"], down["R"], label="Decreasing kprod")
    for fold in find_fold_points():
        ax.axvline(fold["kprod_fold"], linestyle=":", linewidth=1)
    ax.set_xlabel("ROS production parameter (kprod)")
    ax.set_ylabel("ROS (R)")
    ax.set_title("Quasi-static stable-branch tracking")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "quasistatic_hysteresis.png", dpi=300)
    plt.close(fig)
    return result


# ---------------------------------------------------------------------------
# 6. FINITE-RATE DYNAMIC PARAMETER SWEEP
# ---------------------------------------------------------------------------

def run_dynamic_sweep():
    """
    Integrate the original ODE while kprod ramps up and then down linearly.
    This is distinct from quasi-static branch tracking. The sweep duration
    controls the ramp rate and should be reported in the manuscript.
    """
    half_duration = SWEEP_DURATION / 2.0
    t_eval = np.linspace(0.0, SWEEP_DURATION, N_SWEEP_OUTPUT)

    def k_of_t(t):
        if t <= half_duration:
            return KPROD_MIN + (KPROD_MAX - KPROD_MIN) * (t / half_duration)
        return KPROD_MAX - (KPROD_MAX - KPROD_MIN) * (
            (t - half_duration) / half_duration
        )

    def dynamic_rhs(t, y):
        return rhs(t, y, k_of_t(t), P)

    # Begin near the low-ROS equilibrium at the lower parameter endpoint.
    start_eqs = find_equilibria(KPROD_MIN)
    if not start_eqs:
        raise RuntimeError("No equilibrium found at KPROD_MIN.")
    stable_starts = [e for e in start_eqs if e["stability"] == "stable"]
    start = stable_starts[0] if stable_starts else start_eqs[0]
    y0 = np.array([start["R"], start["N"], start["I"]], dtype=float)

    sol = solve_ivp(
        dynamic_rhs,
        (0.0, SWEEP_DURATION),
        y0,
        method="LSODA",
        t_eval=t_eval,
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
        max_step=SWEEP_DURATION / 500.0,
    )
    if not sol.success:
        raise RuntimeError(f"Dynamic sweep failed: {sol.message}")

    k_series = np.array([k_of_t(t) for t in sol.t])
    df = pd.DataFrame({
        "time": sol.t,
        "kprod": k_series,
        "R": sol.y[0],
        "N": sol.y[1],
        "I": sol.y[2],
        "direction": np.where(sol.t <= half_duration,
                              "increasing_kprod", "decreasing_kprod"),
    })
    df.to_csv(OUT / "dynamic_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for direction, subset in df.groupby("direction"):
        ax.plot(subset["kprod"], subset["R"], label=direction.replace("_", " "))
    ax.set_xlabel("ROS production parameter (kprod)")
    ax.set_ylabel("ROS (R)")
    ax.set_title(f"Finite-rate dynamic sweep (duration = {SWEEP_DURATION:g})")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "dynamic_hysteresis.png", dpi=300)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# 7. QUANTITATIVE LOCAL PARAMETER SENSITIVITY
# ---------------------------------------------------------------------------

def sensitivity_analysis():
    """
    Perturb each parameter by ±10%, locate folds again, and report the
    percentage change in each fold's kprod location. Fold matching is by
    sorted kprod order. Missing folds are explicitly recorded.
    """
    baseline = find_fold_points(P)
    parameter_names = list(asdict(P).keys())
    rows = []

    for name in parameter_names:
        base_value = getattr(P, name)
        for direction in (-1, 1):
            new_value = base_value * (1.0 + direction * SENSITIVITY_FRACTION)
            if new_value <= 0:
                continue
            perturbed = Parameters(**{
                **asdict(P),
                name: new_value
            })
            folds = find_fold_points(perturbed)

            for fold_index in range(max(len(baseline), len(folds))):
                base_fold = baseline[fold_index] if fold_index < len(baseline) else None
                new_fold = folds[fold_index] if fold_index < len(folds) else None

                if base_fold is None:
                    status = "new_fold_detected"
                    baseline_k = np.nan
                    perturbed_k = new_fold["kprod_fold"]
                    percent_change = np.nan
                elif new_fold is None:
                    status = "baseline_fold_disappeared"
                    baseline_k = base_fold["kprod_fold"]
                    perturbed_k = np.nan
                    percent_change = np.nan
                else:
                    status = "matched"
                    baseline_k = base_fold["kprod_fold"]
                    perturbed_k = new_fold["kprod_fold"]
                    percent_change = (
                        100.0 * (perturbed_k - baseline_k) / baseline_k
                    )

                rows.append({
                    "parameter": name,
                    "perturbation_percent": direction * 100.0 * SENSITIVITY_FRACTION,
                    "fold_order_by_kprod": fold_index + 1,
                    "status": status,
                    "baseline_kprod_fold": baseline_k,
                    "perturbed_kprod_fold": perturbed_k,
                    "percent_change_in_fold_kprod": percent_change,
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "parameter_sensitivity.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 8. BISTABILITY CHECK USING TWO INITIAL CONDITIONS
# ---------------------------------------------------------------------------

def bistability_initial_condition_test(folds):
    """Test convergence from low- and high-state initial conditions."""
    if len(folds) < 2:
        return {
            "test_performed": False,
            "reason": "Fewer than two fold points were detected in the scan range."
        }

    k_low = min(f["kprod_fold"] for f in folds)
    k_high = max(f["kprod_fold"] for f in folds)
    k_test = 0.5 * (k_low + k_high)

    eqs = find_equilibria(k_test)
    stable = [e for e in eqs if e["stability"] == "stable"]
    unstable = [e for e in eqs if e["stability"] == "unstable"]

    if len(stable) < 2:
        return {
            "test_performed": True,
            "kprod_test": k_test,
            "stable_equilibria_found": len(stable),
            "unstable_equilibria_found": len(unstable),
            "passes_two_stable_state_test": False,
            "reason": "Two stable equilibria were not found at the midpoint."
        }

    low = stable[0]
    high = stable[-1]
    initial_conditions = [
        ("low_initial_condition", np.array([max(0.01, low["R"] * 0.5),
                                             max(0.01, low["N"] * 0.5),
                                             max(0.01, low["I"] * 0.5)])),
        ("high_initial_condition", np.array([high["R"] * 1.5 + 0.1,
                                              high["N"] * 1.5 + 0.1,
                                              high["I"] * 1.5 + 0.1])),
    ]

    results = []
    for label, y0 in initial_conditions:
        sol = solve_ivp(
            lambda t, y: rhs(t, y, k_test, P),
            (0.0, 2000.0),
            y0,
            method="LSODA",
            rtol=SOLVER_RTOL,
            atol=SOLVER_ATOL,
        )
        if not sol.success:
            results.append({"initial_condition": label, "success": False,
                            "message": sol.message})
            continue

        final = sol.y[:, -1]
        distances = [
            np.linalg.norm(final - np.array([e["R"], e["N"], e["I"]]))
            for e in stable
        ]
        nearest = int(np.argmin(distances))
        results.append({
            "initial_condition": label,
            "success": True,
            "final_R": float(final[0]),
            "final_N": float(final[1]),
            "final_I": float(final[2]),
            "nearest_stable_equilibrium_R": stable[nearest]["R"],
            "distance_to_nearest_stable_equilibrium": float(distances[nearest]),
        })

    converged_to_distinct_states = (
        len(results) == 2
        and all(item.get("success", False) for item in results)
        and abs(results[0]["nearest_stable_equilibrium_R"]
                - results[1]["nearest_stable_equilibrium_R"]) > 1.0e-4
    )

    return {
        "test_performed": True,
        "kprod_test": k_test,
        "stable_equilibria_found": len(stable),
        "unstable_equilibria_found": len(unstable),
        "stable_equilibria_at_test_point": [
            {"R": e["R"], "N": e["N"], "I": e["I"],
             "max_real_eigenvalue": e["max_real_eigenvalue"]}
            for e in stable
        ],
        "initial_condition_tests": results,
        "passes_two_stable_state_test": bool(converged_to_distinct_states),
    }


# ---------------------------------------------------------------------------
# 9. NUMERICAL VALIDATION AND REPRODUCIBILITY SUMMARY
# ---------------------------------------------------------------------------

def validate_equilibrium_residuals(df):
    if df.empty:
        return {"number_of_equilibria": 0, "max_abs_residual": None}

    residuals = []
    for row in df.itertuples():
        residual = rhs(
            0.0,
            [row.R, row.N, row.I],
            row.kprod,
            P
        )
        residuals.append(float(np.max(np.abs(residual))))

    return {
        "number_of_equilibria": int(len(df)),
        "max_abs_equilibrium_residual": float(max(residuals)),
        "residual_tolerance_target": 1.0e-7,
        "residual_check_passed": bool(max(residuals) < 1.0e-7),
    }


def main():
    print("Running ROS–Nrf2–NLRP3 bistability analysis...")
    print(f"Results directory: {OUT.resolve()}")

    folds = find_fold_points(P)
    fold_df = pd.DataFrame(folds)
    fold_df.to_csv(OUT / "fold_points.csv", index=False)

    equilibrium_df = build_bifurcation_data()
    plot_bifurcation(equilibrium_df, folds)

    quasi_df = make_quasistatic_hysteresis()
    dynamic_df = run_dynamic_sweep()
    sensitivity_df = sensitivity_analysis()
    bistability_test = bistability_initial_condition_test(folds)
    residual_check = validate_equilibrium_residuals(equilibrium_df)

    summary = {
        "model": "Three-variable ROS–Nrf2–NLRP3 ODE model",
        "parameter_values": asdict(P),
        "kprod_range": [KPROD_MIN, KPROD_MAX],
        "number_of_detected_fold_points_in_range": len(folds),
        "fold_points_ordered_by_kprod": folds,
        "bistability_initial_condition_test": bistability_test,
        "equilibrium_residual_validation": residual_check,
        "sensitivity_perturbation_percent": 100 * SENSITIVITY_FRACTION,
        "dynamic_sweep_duration": SWEEP_DURATION,
        "scientific_scope": (
            "Numerical predictions of the specified mathematical model; "
            "not experimental confirmation of disease-specific bistability."
        ),
        "interpretation_warning": (
            "Parameter values require independent biological justification "
            "before they can be presented as measured or validated constants."
        ),
    }

    with open(OUT / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDetected fold points (ordered by kprod):")
    if folds:
        print(pd.DataFrame(folds).to_string(index=False))
    else:
        print("No fold points detected within the selected parameter range.")

    print("\nBistability initial-condition test:")
    print(json.dumps(bistability_test, indent=2))

    print("\nEquilibrium residual validation:")
    print(json.dumps(residual_check, indent=2))

    print("\nFiles created:")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name}")

    print("\nAnalysis complete.")
    print("Before submission, justify every parameter with a source or label it "
          "as an assumed/exploratory value.")


if __name__ == "__main__":
    main()
