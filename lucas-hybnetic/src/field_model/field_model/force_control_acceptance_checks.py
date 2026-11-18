#!/usr/bin/env python3
"""
Acceptance checks for force_control_solver.py.
Run from workspace root:
  python3 src/field_model/field_model/force_control_acceptance_checks.py
"""
import sys, math
import numpy as np

sys.path.insert(0, 'src/field_model')
from field_model.field_models import calculate_total_field, calculate_magnetic_force
from field_model.force_control_solver import (
    MOMENT_MAG, calculate_force_field_aligned, objective_force_direction, solve_force_direction,
)

PASS = "PASS"
FAIL = "FAIL *** "
passed = []
failed = []


def record(tag, ok, detail=""):
    status = PASS if ok else FAIL
    print(f"  [{status}] {tag}" + (f": {detail}" if detail else ""))
    (passed if ok else failed).append(tag)
    return ok


P0 = np.array([0.0, 0.135, 0.18])
RNG = np.random.default_rng(42)


def force_raw(x, p_T):
    """Independent recomputation of the mode-0 force, for cross-checking."""
    coil_current = x[0]
    magnet_angles = x[1:5]
    B = calculate_total_field(magnet_angles, coil_current, p_T)
    Bn = np.linalg.norm(B)
    moment = MOMENT_MAG * (B / Bn) if Bn > 1e-6 else MOMENT_MAG * np.array([1.0, 0.0, 0.0])
    return calculate_magnetic_force(magnet_angles, coil_current, p_T, moment)


def objective_raw(x, p_T, d_hat, w_par=10.0, w_perp=5.0, w_sign=100.0):
    F = force_raw(x, p_T)
    F_par = np.dot(F, d_hat)
    F_perp = F - F_par * d_hat
    J = -w_par * F_par + w_perp * np.dot(F_perp, F_perp)
    if F_par < 0:
        J += w_sign * F_par ** 2
    return J


def main():
    # 1. Moment-magnitude parity with inverse_field_mapping.py's formula.
    device_diam = 0.01
    Vol = 4 / 3 * math.pi * (device_diam / 2) ** 3
    mu_0 = 4 * math.pi * 1e-7
    rem_magnetization = 1.42 / mu_0
    expected = Vol * rem_magnetization
    record("moment magnitude matches inverse_field_mapping.py formula",
           np.isclose(MOMENT_MAG, expected), f"{MOMENT_MAG} vs {expected}")

    # 2. Mode-0 force formula correctness.
    x_test = np.array([2.0, 0.3, -1.1, 0.9, 2.5])
    F_lib = calculate_force_field_aligned(x_test[1:5], x_test[0], P0)
    F_raw = force_raw(x_test, P0)
    record("mode-0 force matches independent recomputation",
           np.allclose(F_lib, F_raw), f"{F_lib} vs {F_raw}")

    # 3. Fallback branch: zero current + all-zero angles cancel the magnet field
    # only coincidentally, so instead directly probe the fallback by using a
    # position/candidate that yields |B|<=1e-6 is impractical to construct
    # physically — verify the fallback logic in isolation via monkeypatching.
    import field_model.force_control_solver as fcs
    zero_field = lambda *a, **k: np.zeros(3)
    orig = fcs.calculate_total_field
    fcs.calculate_total_field = zero_field
    try:
        F_fallback = fcs.calculate_force_field_aligned(x_test[1:5], x_test[0], P0)
        F_expected = calculate_magnetic_force(x_test[1:5], x_test[0], P0, MOMENT_MAG * np.array([1.0, 0.0, 0.0]))
        record("fallback branch uses nominal moment direction when |B|<=1e-6",
               np.allclose(F_fallback, F_expected))
    finally:
        fcs.calculate_total_field = orig

    # 4. Objective formula correctness (no sign penalty case).
    d_hat = np.array([0.0, 0.0, 1.0])
    J_lib = objective_force_direction(x_test, P0, d_hat)
    J_raw = objective_raw(x_test, P0, d_hat)
    record("objective formula matches independent recomputation",
           np.isclose(J_lib, J_raw), f"{J_lib} vs {J_raw}")

    # 5. Sign-penalty branch triggers when F_par < 0. Point d_hat directly
    # opposite the force this x_test produces, guaranteeing F_par = -|F| < 0.
    F_check = force_raw(x_test, P0)
    d_hat_neg = -F_check / np.linalg.norm(F_check)
    J_lib2 = objective_force_direction(x_test, P0, d_hat_neg)
    J_raw2 = objective_raw(x_test, P0, d_hat_neg)
    record("sign-penalty branch matches independent recomputation",
           np.isclose(J_lib2, J_raw2), f"{J_lib2} vs {J_raw2}")

    # 6. Multi-start solve beats an all-zero baseline substantially.
    d_hat_z = np.array([0.0, 0.0, 1.0])
    baseline_cost = objective_force_direction(np.zeros(5), P0, d_hat_z)
    sol = solve_force_direction(P0, d_hat_z, rng=RNG)
    record("multi-start solve beats all-zero baseline",
           sol.cost < 0.5 * baseline_cost, f"{sol.cost} vs baseline {baseline_cost}")

    # 7. Bounds respected.
    record("solved coil current respects I_max bound",
           abs(sol.coil_current) <= 10.0 + 1e-9, f"|I|={abs(sol.coil_current)}")

    # 8. Warm-starting doesn't meaningfully hurt vs cold-starting nearby.
    p_T2 = P0 + np.array([0.001, 0.0, 0.002])
    cold = solve_force_direction(p_T2, d_hat_z, rng=RNG)
    warm = solve_force_direction(p_T2, d_hat_z, prev_x=sol.x, rng=RNG)
    record("warm-started solve is not meaningfully worse than cold-started",
           warm.cost <= cold.cost * 1.05 + 1e-9, f"warm={warm.cost} cold={cold.cost}")

    # 9. Physical sanity: solved F_par > 0 for an achievable direction.
    record("solved force has positive projection onto the requested direction",
           sol.F_par > 0, f"F_par={sol.F_par}")

    # 10. Field-direction/magnitude-floor terms: with default (nonzero) field
    # weights, the solved field B should point along d_hat and clear the
    # B_min_field floor, not just the force. Regression check for the
    # coupling added on top of the pure-force solve.
    sol_field = solve_force_direction(P0, d_hat_z, rng=RNG)
    B_par = np.dot(sol_field.field, d_hat_z)
    record("solved field has positive projection onto the requested direction",
           B_par > 0, f"B_par={B_par}")
    # Soft penalty, not a hard constraint: SLSQP can leave a small residual
    # gap since the penalty's gradient vanishes as shortfall -> 0, so check
    # it gets close to the floor rather than exactly clearing it.
    record("solved field gets close to the default 5 mT floor",
           B_par >= 0.9 * 0.005, f"B_par={B_par}")

    # 11. Field weights are opt-in on the raw objective: zero-weight calls
    # (the default for objective_force_direction itself) must reproduce the
    # pre-existing force-only cost exactly, so old callers are unaffected.
    J_with_zero_field_weights = objective_force_direction(x_test, P0, d_hat)
    record("zero field weights reproduce the original force-only objective",
           np.isclose(J_with_zero_field_weights, J_raw), f"{J_with_zero_field_weights} vs {J_raw}")

    # 12. Magnitude floor saturates: once B_par comfortably clears
    # B_min_field, the shortfall penalty contributes exactly 0 (a one-sided
    # floor, not a "maximize forever" term), so it stops competing with force
    # tracking once satisfied.
    B_min_field = 0.005
    # Hand-picked via a separate maximize-B_par probe at P0/d_hat_z: achieves
    # B_par ~= 0.015 T, comfortably clearing the 0.005 T floor.
    x_clears_floor = np.array([10.0, 85.08973868, 116.6355351, -82.16668493, -56.91454162])
    B_check = calculate_total_field(x_clears_floor[1:5], x_clears_floor[0], P0)
    B_par_check = np.dot(B_check, d_hat_z)
    if B_par_check > B_min_field:
        J_floor_only = objective_force_direction(
            x_clears_floor, P0, d_hat_z, w_field_mag=5.0, B_min_field=B_min_field)
        J_no_field = objective_force_direction(x_clears_floor, P0, d_hat_z)
        record("magnitude floor contributes 0 once B_par clears B_min_field",
               np.isclose(J_floor_only, J_no_field), f"{J_floor_only} vs {J_no_field}")
    else:
        record("magnitude floor contributes 0 once B_par clears B_min_field",
               False, f"test setup invalid: B_par_check={B_par_check} <= B_min_field")

    print()
    print(f"{len(passed)} passed, {len(failed)} failed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
