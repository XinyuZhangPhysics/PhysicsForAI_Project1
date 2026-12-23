from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common_utils import (
    rel_fro,
    rel_vec_error,
    sha256_file,
    sym,
    vec_cosine,
    write_csv,
    write_json,
)


def canonical_mixed_directions(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    H = sym(H)
    hxx = H[:6, :6]
    huu = H[6:, 6:]
    hux = H[6:, :6]
    ex, vx = np.linalg.eigh(sym(hxx))
    eu, vu = np.linalg.eigh(sym(huu))
    if ex.min() <= 0 or eu.min() <= 0:
        raise RuntimeError("canonical mixed directions require positive diagonal stiffness blocks")
    ix = (vx * (ex ** -0.5)) @ vx.T
    iu = (vu * (eu ** -0.5)) @ vu.T
    W = iu @ hux @ ix
    U, S, Vh = np.linalg.svd(W, full_matrices=False)
    x = ix @ Vh.T[:, 0]
    u = iu @ U[:, 0]
    soft = np.concatenate([x, -u])
    hard = np.concatenate([x, +u])
    soft /= np.linalg.norm(soft)
    hard /= np.linalg.norm(hard)
    return soft, hard, float(S[0])


def blockdiag(H: np.ndarray) -> np.ndarray:
    out = np.array(H, copy=True)
    out[:6, 6:] = 0.0
    out[6:, :6] = 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, required=True, help="verified canonical 5033B N-Mix cache root")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.bank = args.bank.resolve()
    args.model = args.model.resolve()
    args.cache_root = args.cache_root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    os.environ["PROJECT1_OLMOE_MODEL"] = str(args.model)
    os.environ["PROJECT1_NMIX_BANK_JSONL"] = str(args.bank)
    os.environ["PROJECT1_NMIX_OUTPUT"] = str(args.output)
    os.environ["PROJECT1_NMIX_CACHE_ROOT"] = str(args.cache_root)
    import engine as e
    from deterministic_index import install as install_deterministic
    from fixed_membership import install as install_fixed

    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for the canonical trained evaluator")

    install_deterministic(e)
    native_suffix, native_aux = install_fixed(e)
    e.CACHE_ROOT = args.cache_root
    e.M = args.model

    head, norm = e.load_suffix()
    A = e.load_chunks("A")
    if not A:
        raise RuntimeError("empty source cache")

    def measure(z: np.ndarray, fixed: bool, hessian: bool = False):
        e.suffix = e.suffix_fixed_membership if fixed else native_suffix
        e.aux = e.aux_fixed_membership if fixed else native_aux
        return e.measure(A, np.asarray(z, dtype=np.float64), head, norm, hessian=hessian)

    zero = np.zeros(12, dtype=np.float64)
    loss0_fixed, g0_fixed, H0_fixed_raw, _ = measure(zero, True, hessian=True)
    H0_fixed = sym(H0_fixed_raw)
    loss0_native, g0_native, H0_native_raw, _ = measure(zero, False, hessian=True)
    H0_native = sym(H0_native_raw)

    canonical_h_path = Path(__file__).resolve().parent / "common/reference_hessian.tsv"
    if not canonical_h_path.exists():
        raise FileNotFoundError(canonical_h_path)
    H0_canonical = sym(np.loadtxt(canonical_h_path))

    local_equivalence = {
        "fixed_vs_native_H_relative_fro": rel_fro(H0_fixed, H0_native),
        "native_vs_canonical_H_relative_fro": rel_fro(H0_native, H0_canonical),
        "fixed_vs_native_g_relative": float(np.linalg.norm(g0_fixed - g0_native) / max(np.linalg.norm(g0_native), 1e-30)),
        "fixed_vs_native_loss_abs": float(abs(loss0_fixed - loss0_native)),
        "limit_H": 1e-5,
        "limit_g": 1e-5,
        "status": "PASS",
    }
    if local_equivalence["fixed_vs_native_H_relative_fro"] > local_equivalence["limit_H"]:
        local_equivalence["status"] = "FAIL"
    if local_equivalence["native_vs_canonical_H_relative_fro"] > local_equivalence["limit_H"]:
        local_equivalence["status"] = "FAIL"
    if local_equivalence["fixed_vs_native_g_relative"] > local_equivalence["limit_g"]:
        local_equivalence["status"] = "FAIL"
    write_json(args.output / "LOCAL_EQUIVALENCE_GATE.json", local_equivalence)
    if local_equivalence["status"] != "PASS":
        raise RuntimeError("fixed/native origin equivalence gate failed")

    eig = np.linalg.eigvalsh(H0_fixed)
    spectral = float(np.max(np.abs(eig)))
    gnorm = float(np.linalg.norm(g0_fixed))
    eta_spec = 0.10 / max(spectral, 1e-30)
    eta_drift = 0.005 / max(gnorm, 1e-30)
    eta = min(eta_spec, eta_drift)

    soft, hard, kappa0 = canonical_mixed_directions(H0_fixed)
    generic = np.asarray(e.D[0], dtype=np.float64)
    generic /= np.linalg.norm(generic)
    directions = {
        "canonical_soft": soft,
        "canonical_hard": hard,
        "generic_D0": generic,
    }
    amplitudes = [0.0025, 0.005]
    signs = [-1, 1]
    horizon = 6
    baseline_guard = 0.04
    separation_guard = 0.02

    freeze = {
        "status": "FROZEN_BEFORE_TRAJECTORIES",
        "routing_primary": "fixed checkpoint-origin top-8 membership; full 64-way softmax probabilities retained",
        "routing_secondary": "native top-8 one-step diagnostic only",
        "objective": "same configured local source objective as canonical N-Mix evaluator",
        "eta_rule": "min(0.10/max_abs_eigenvalue(H0),0.005/||g0||_2)",
        "eta": eta,
        "eta_spectral_candidate": eta_spec,
        "eta_drift_candidate": eta_drift,
        "H0_eigenvalue_min": float(eig.min()),
        "H0_eigenvalue_max": float(eig.max()),
        "H0_max_abs_eigenvalue": spectral,
        "g0_norm": gnorm,
        "eta_times_max_abs_eigenvalue": float(eta * spectral),
        "eta_times_g0_norm": float(eta * gnorm),
        "canonical_kappa_from_H0": kappa0,
        "directions": {k: v.tolist() for k, v in directions.items()},
        "amplitudes": amplitudes,
        "signs": signs,
        "horizon_updates": horizon,
        "baseline_chart_norm_max": baseline_guard,
        "perturbation_separation_norm_max": separation_guard,
        "scientific_error_metrics": "report-only; no post-hoc acceptance threshold",
        "canonical_H_sha256": sha256_file(canonical_h_path),
    }
    write_json(args.output / "KINETIC_PROTOCOL_FREEZE.json", freeze)
    freeze_sha = sha256_file(args.output / "KINETIC_PROTOCOL_FREEZE.json")

    arms = []
    for dname, d in directions.items():
        for amp in amplitudes:
            for sign in signs:
                arms.append(
                    {
                        "direction": dname,
                        "amplitude": amp,
                        "sign": sign,
                        "z": sign * amp * d.copy(),
                        "delta0": sign * amp * d.copy(),
                        "pred_relinearized": sign * amp * d.copy(),
                        "pred_frozen": sign * amp * d.copy(),
                        "pred_blockdiag": sign * amp * d.copy(),
                    }
                )

    z_base = zero.copy()
    H0 = H0_fixed.copy()
    J0 = np.eye(12) - eta * H0
    trajectory_rows = []
    baseline_rows = []
    previous_H = None
    trace = {}

    for step in range(horizon):
        if step == 0:
            loss_base, g_base, Hn = loss0_fixed, g0_fixed.copy(), H0_fixed.copy()
        else:
            loss_base, g_base, Hraw, _ = measure(z_base, True, hessian=True)
            Hn = sym(Hraw)
        trace[f'H_{step}'] = Hn.copy()
        trace[f'base_{step}'] = z_base.copy()
        trace[f'gradient_{step}'] = g_base.copy()
        Jn = np.eye(12) - eta * Hn
        Jbd = np.eye(12) - eta * blockdiag(Hn)
        native_route_baseline = e.routing(A, z_base)
        baseline_rows.append(
            {
                "step": step,
                "loss": float(loss_base),
                "gradient_norm": float(np.linalg.norm(g_base)),
                "z_norm": float(np.linalg.norm(z_base)),
                "H_min_eig": float(np.linalg.eigvalsh(Hn).min()),
                "H_max_eig": float(np.linalg.eigvalsh(Hn).max()),
                "H_relative_drift_from_H0": rel_fro(Hn, H0),
                "H_relative_drift_from_previous": None if previous_H is None else rel_fro(Hn, previous_H),
                "native_support_turnover_fraction_at_baseline": native_route_baseline["support_turnover_fraction"],
                "native_mean_support_symmetric_difference_at_baseline": native_route_baseline["mean_support_symmetric_difference"],
            }
        )
        if np.linalg.norm(z_base) > baseline_guard:
            raise RuntimeError(f"baseline local-domain guard exceeded at step {step}")

        z_base_next = z_base - eta * g_base
        for arm in arms:
            z_arm = arm["z"]
            loss_arm, g_arm, _, _ = measure(z_arm, True, hessian=False)
            z_arm_next = z_arm - eta * g_arm
            delta_exact = z_arm - z_base
            delta_exact_next = z_arm_next - z_base_next
            if np.linalg.norm(delta_exact) > separation_guard or np.linalg.norm(delta_exact_next) > separation_guard:
                raise RuntimeError(f"perturbation local-domain guard exceeded: {arm['direction']} {arm['amplitude']} {arm['sign']} step {step}")

            local_pred_next = Jn @ delta_exact
            arm["pred_relinearized"] = Jn @ arm["pred_relinearized"]
            arm["pred_frozen"] = J0 @ arm["pred_frozen"]
            arm["pred_blockdiag"] = Jbd @ arm["pred_blockdiag"]

            trajectory_rows.append(
                {
                    "step_from": step,
                    "step_to": step + 1,
                    "direction": arm["direction"],
                    "amplitude": arm["amplitude"],
                    "sign": arm["sign"],
                    "baseline_z_norm": float(np.linalg.norm(z_base)),
                    "delta_norm_from": float(np.linalg.norm(delta_exact)),
                    "delta_norm_to": float(np.linalg.norm(delta_exact_next)),
                    "local_one_step_error": rel_vec_error(local_pred_next, delta_exact_next),
                    "local_one_step_cosine": vec_cosine(local_pred_next, delta_exact_next),
                    "recursive_relinearized_error": rel_vec_error(arm["pred_relinearized"], delta_exact_next),
                    "recursive_relinearized_cosine": vec_cosine(arm["pred_relinearized"], delta_exact_next),
                    "recursive_frozen_J0_error": rel_vec_error(arm["pred_frozen"], delta_exact_next),
                    "recursive_frozen_J0_cosine": vec_cosine(arm["pred_frozen"], delta_exact_next),
                    "recursive_blockdiag_error": rel_vec_error(arm["pred_blockdiag"], delta_exact_next),
                    "recursive_blockdiag_cosine": vec_cosine(arm["pred_blockdiag"], delta_exact_next),
                    "arm_loss": float(loss_arm),
                }
            )
            label = f"{arm['direction']}_{arm['amplitude']}_{arm['sign']}"
            trace[f"{label}_{step}"] = z_arm.copy()
            trace[f"{label}_{step+1}"] = z_arm_next.copy()
            arm["z"] = z_arm_next

        previous_H = Hn.copy()
        z_base = z_base_next
        trace[f'base_{step+1}'] = z_base.copy()
        np.savez(args.output / 'FRESH_COORDINATE_TRACE.npz', eta=np.array(eta), **trace)
        print(f'Fresh kinetic trace: finished update {step+1} of {horizon}', flush=True)

    write_csv(args.output / "KINETIC_BASELINE.csv", baseline_rows)
    write_csv(args.output / "KINETIC_TRAJECTORIES.csv", trajectory_rows)

    sign_rows = []
    for step_to in range(1, horizon + 1):
        for dname in directions:
            for amp in amplitudes:
                plus = next(a for a in arms if a["direction"] == dname and a["amplitude"] == amp and a["sign"] == 1)
                minus = next(a for a in arms if a["direction"] == dname and a["amplitude"] == amp and a["sign"] == -1)
                # Final-arm states are used only at the final step; intermediate sign asymmetry is reconstructed from rows below.
                if step_to == horizon:
                    dp = plus["z"] - z_base
                    dm = minus["z"] - z_base
                    denom = max(float(np.linalg.norm(dp) + np.linalg.norm(dm)), 1e-30)
                    sign_rows.append(
                        {
                            "step": step_to,
                            "direction": dname,
                            "amplitude": amp,
                            "antisymmetry_error": float(np.linalg.norm(dp + dm) / denom),
                        }
                    )
    write_csv(args.output / "KINETIC_SIGN_SYMMETRY_FINAL.csv", sign_rows)

    # Native-routing one-step diagnostic with the same frozen eta/directions/amplitudes.
    native_rows = []
    z_base_native_next = zero - eta * g0_native
    J0_native = np.eye(12) - eta * H0_native
    for dname, d in directions.items():
        for amp in amplitudes:
            for sign in signs:
                z = sign * amp * d
                loss_arm, g_arm, _, _ = measure(z, False, hessian=False)
                z_next = z - eta * g_arm
                delta_next = z_next - z_base_native_next
                pred = J0_native @ z
                route = e.routing(A, z)
                native_rows.append(
                    {
                        "direction": dname,
                        "amplitude": amp,
                        "sign": sign,
                        "one_step_error": rel_vec_error(pred, delta_next),
                        "one_step_cosine": vec_cosine(pred, delta_next),
                        "support_turnover_fraction": route["support_turnover_fraction"],
                        "mean_support_symmetric_difference": route["mean_support_symmetric_difference"],
                        "baseline_margin_median": route["baseline_margin_median"],
                        "baseline_margin_p05": route["baseline_margin_p05"],
                        "arm_loss": float(loss_arm),
                    }
                )
    write_csv(args.output / "NATIVE_ONE_STEP.csv", native_rows)

    summary = {
        "status": "COMPLETE",
        "protocol_freeze_sha256": freeze_sha,
        "local_equivalence": local_equivalence,
        "eta": eta,
        "horizon": horizon,
        "fixed_membership": {
            "local_one_step_error_median": float(np.median([r["local_one_step_error"] for r in trajectory_rows])),
            "local_one_step_error_max": float(np.max([r["local_one_step_error"] for r in trajectory_rows])),
            "recursive_relinearized_error_final_median": float(np.median([r["recursive_relinearized_error"] for r in trajectory_rows if r["step_to"] == horizon])),
            "recursive_frozen_J0_error_final_median": float(np.median([r["recursive_frozen_J0_error"] for r in trajectory_rows if r["step_to"] == horizon])),
            "recursive_blockdiag_error_final_median": float(np.median([r["recursive_blockdiag_error"] for r in trajectory_rows if r["step_to"] == horizon])),
            "baseline_final_norm": float(np.linalg.norm(z_base)),
            "H_drift_final_relative": float(baseline_rows[-1]["H_relative_drift_from_H0"]),
        },
        "native_one_step": {
            "error_median": float(np.median([r["one_step_error"] for r in native_rows])),
            "error_max": float(np.max([r["one_step_error"] for r in native_rows])),
            "support_turnover_fraction_median": float(np.median([r["support_turnover_fraction"] for r in native_rows])),
            "support_turnover_fraction_max": float(np.max([r["support_turnover_fraction"] for r in native_rows])),
        },
        "scientific_metrics_are_report_only": True,
    }
    write_json(args.output / "KINETIC_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
