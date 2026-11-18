import math
import numpy as np
from scipy import optimize
from field_model.multipole_model import field_from_index
#import pdb

def legendre_polynomial_derivatives(n, d, gamma):
    # From Equation 14 of Petruska paper
    Pn_deriv = 0

    for k in range(d, n+1):
        temp_inner_product = 1
        for j in range(1, n+1):
            temp_inner_product = temp_inner_product * (2*j+k-n-1)/j
        Pn_deriv = Pn_deriv + temp_inner_product * math.comb(n, k) * math.factorial(k) * gamma**(k-d)/math.factorial(k-d)

    return Pn_deriv

def calculate_field_coil(current, field_pos):
    # Multipole expansion model obtained by fitting to measured teslameter data
    # See Petruska et al. Model-Based Calibration for Magnetic Manipulation
    B_coeff = [3.218847e-05, -1.640646453361301e-06] # Model coefficients from least squares fit
    
    field_pos = np.array(field_pos).reshape(3,)
    # field_pos is in T-frame. The coil center is 311 mm in +z_T from the workspace center
    # (toward workspace). Express field_pos relative to coil center:
    P_b = field_pos.copy()
    P_b = P_b + np.array([0, 0, 0.25+0.061])

    r_mag = np.linalg.norm(P_b)
    if r_mag == 0:
        r_mag = r_mag + 1e-12
    z_hat = np.array([0, 0, 1]) # Electromagnet zenith direction (toward workspace in T-frame)
    r_hat = P_b/r_mag
    N = len(B_coeff) # Order of multipole expansion

    gamma = np.dot(z_hat, r_hat)
    B = np.zeros(3,)

    # Equation 8 in paper:
    for n in range(N):
        B_n = B_coeff[n]
        C1_n = -((n+1)+1) * B_n / r_mag**((n+1)+2)
        C2_n = B_n / r_mag**((n+1)+2)
        Pn = legendre_polynomial_derivatives((n+1), 0, gamma)
        Pn_deriv1 = legendre_polynomial_derivatives((n+1), 1, gamma)
        term1 = (C2_n * gamma * Pn_deriv1 - C1_n * Pn) * r_hat
        term2 = -C2_n * Pn_deriv1 * z_hat
        B = B + term1 + term2

    # Positive current produces +Z in the workspace frame (raw probe +Y).
    return B * current


def calculate_total_field_and_gradient(magnet_angles, field_position, coil_current):
    # All inputs and outputs are in the workspace/T-frame (rego_link frame).
    # Callers that need world-frame results must rotate using the rego_link→world transform.
    b = calculate_total_field(magnet_angles, coil_current, field_position)
    grad_b = calculate_gradient(magnet_angles, coil_current, field_position)
    return [b, grad_b]

def calculate_total_field(magnet_angles, coil_current, field_position):
    b = calculate_field_all_magnets(magnet_angles, field_position)
    b = b + calculate_field_coil(coil_current, field_position)
    return b

def calculate_gradient(magnet_angles, coil_current, field_position):
    delta = 0.00000001
    r = np.array(field_position).reshape(3,)
    r_mx = r - np.array([delta, 0, 0])
    r_px = r + np.array([delta, 0, 0])
    r_my = r - np.array([0, delta, 0])
    r_py = r + np.array([0, delta, 0])
    r_mz = r - np.array([0, 0, delta])
    r_pz = r + np.array([0, 0, delta])

    b_mx = calculate_total_field(magnet_angles, coil_current, r_mx)
    b_px = calculate_total_field(magnet_angles, coil_current, r_px)
    b_my = calculate_total_field(magnet_angles, coil_current, r_my)
    b_py = calculate_total_field(magnet_angles, coil_current, r_py)
    b_mz = calculate_total_field(magnet_angles, coil_current, r_mz)
    b_pz = calculate_total_field(magnet_angles, coil_current, r_pz)

    dbx_dx = (b_px[0]-b_mx[0])/(2*delta)
    dbx_dy = (b_py[0]-b_my[0])/(2*delta)
    dbx_dz = (b_pz[0]-b_mz[0])/(2*delta)
    dby_dy = (b_py[1]-b_my[1])/(2*delta)
    dby_dz = (b_pz[1]-b_mz[1])/(2*delta)
    grad_b = np.array([dbx_dx, dbx_dy, dbx_dz, dby_dy, dby_dz])

    return grad_b
    
# Magnet positions in T-frame [m].  Magnets 1&3 upper (+z_T), 2&4 lower (-z_T).
# Exported so other modules (e.g. rotating_field_solver) can import rather than duplicate.
MAGNET_POSITIONS = [
    [0.337,  0,  0.105],   # magnet 1 (solver index 0)
    [0.337,  0, -0.105],   # magnet 2 (solver index 1)
    [-0.337, 0,  0.105],   # magnet 3 (solver index 2)
    [-0.337, 0, -0.105],   # magnet 4 (solver index 3)
]


def calculate_field_single_magnet(pos_magnet, magnet_angle, field_pos):
    # Fitted multipole/phasor model (see multipole_model.py). pos_magnet must be
    # one of the 4 fixed MAGNET_POSITIONS entries -- the fitted coefficients are
    # not a function of an arbitrary magnet position, unlike the old dipole model.
    for i, p in enumerate(MAGNET_POSITIONS):
        if np.allclose(pos_magnet, p):
            return field_from_index(i, magnet_angle, field_pos)
    raise ValueError(
        f"pos_magnet={pos_magnet} does not match any entry in MAGNET_POSITIONS; "
        "the fitted multipole model is only valid at the four fixed magnet positions."
    )


def calculate_field_all_magnets(magnet_angles, field_pos):
    b = np.zeros(3,) # Magnetic field vector at field_pos due to all permanent magnets

    for i in range(len(magnet_angles)):
        b = b + field_from_index(i, magnet_angles[i], field_pos)
    return b

def calculate_magnetic_force(magnet_angles, coil_current, field_pos, magnetic_moment):
    gradient_vector = calculate_gradient(magnet_angles, coil_current, field_pos)
    mx = magnetic_moment[0]
    my = magnetic_moment[1]
    mz = magnetic_moment[2]
    M_G = np.array([[mx,  my, mz,  0,  0],
                    [0,   mx, 0,   my, mz],
                    [-mz, 0,  mx, -mz, my]])
    
    f = M_G @ np.array(gradient_vector).reshape((5, 1))
    f = f.reshape(3,)
    
    return f

def field_objective_fcn(magAngles_coilCurrent, field_pos, des_field): # First argument is x (optimization decision variable)
    magnet_angles = magAngles_coilCurrent[0:4]
    coil_current = magAngles_coilCurrent[4]
    field_diff = des_field - calculate_total_field(magnet_angles, coil_current, field_pos)
    current_power_term = coil_current**2
    total_cost = field_diff + current_power_term
    return np.linalg.norm(total_cost)

def find_magnetic_inputs_for_desired_field(field_pos, des_field, x0):
    # x0 is initial guess for magnet angles and coil current
    return optimize.minimize(field_objective_fcn, x0, args=(field_pos, des_field), tol=0.0001, method='Nelder-Mead').x

def calculate_field_jacobian(magnet_angles, coil_current, field_position):
    """
    magnet_angles: array-like (4,), radians
    coil_current: scalar, amperes
    field_position: array-like (3,), metres

    Returns columns [dB/dI, dB/dtheta_1, ..., dB/dtheta_4],
    in T/A and T/rad, respectively.
    """
    
    magnet_angles = np.array(magnet_angles, dtype=float)
    r = np.array(field_position, dtype=float)

    jacobian_B_x = np.zeros((3, 5))

    dI = 0.1
    # Angle inputs are radians throughout the field model.
    dtheta_rad = math.radians(0.5)

    # --- Current derivative (column 0) ---
    b_pos = calculate_total_field(magnet_angles, coil_current + dI, r)
    b_neg = calculate_total_field(magnet_angles, coil_current - dI, r)

    jacobian_B_x[:, 0] = (b_pos - b_neg) / (2 * dI)

    # --- Magnet angle derivatives (columns 1–4) ---
    for i in range(4):
        angles_pos = magnet_angles.copy()
        angles_neg = magnet_angles.copy()

        angles_pos[i] += dtheta_rad
        angles_neg[i] -= dtheta_rad

        b_pos = calculate_total_field(angles_pos, coil_current, r)
        b_neg = calculate_total_field(angles_neg, coil_current, r)

        jacobian_B_x[:, i + 1] = (b_pos - b_neg) / (2 * dtheta_rad)

    return jacobian_B_x

def calculate_next_angle_field(magnet_angles, coil_current, field_position, desired_field):
    """
    magnet_angles: (4,)
    coil_current: scalar
    field_position: (3,)
    desired_field: (3,)
    """

    magnet_angles = np.array(magnet_angles, dtype=float)
    r = np.array(field_position, dtype=float)
    desired_field = np.array(desired_field, dtype=float)

    # --- Current field & error ---
    current_field = calculate_total_field(magnet_angles, coil_current, r)
    e = desired_field - current_field  # (3,)

    # --- Combine into x = [I, angles...] ---
    x = np.concatenate(([coil_current], magnet_angles))  # (5,)

    # --- Jacobian ---
    JB = calculate_field_jacobian(magnet_angles, coil_current, r)  # (3x5)

    lambda_ = max(0.003, 0.1 * np.linalg.norm(e))

    # --- Damped least squares (task space step) ---
    A = JB @ JB.T + (lambda_**2) * np.eye(3)   # (3x3)
    Delta_x_task = JB.T @ np.linalg.solve(A, e)  # (5,)

    # --- DLS pseudo-inverse ---
    J_dls = JB.T @ np.linalg.solve(A, np.eye(3))  # (5x3)

    # --- Nullspace projector ---
    N = np.eye(5) - J_dls @ JB  # (5x5)

    # --- Secondary objective: minimize current ---
    gradH = np.zeros(5)
    gradH[0] = x[0]  # d/dI (0.5*I^2) = I

    k_null = 0.05
    Delta_x_null = -k_null * (N @ gradH)

    # --- Total step ---
    Delta_x = Delta_x_task + Delta_x_null

    gamma = 1.0
    x_new = x + gamma * Delta_x  # (5,)

    # --- Post-processing ---
    x_next = np.zeros(5)

    # Current limits
    Imin, Imax = -10, 10
    x_next[0] = np.clip(x_new[0], Imin, Imax)

    # Angles (no wrapping for now, same as your MATLAB active line)
    x_next[1:] = x_new[1:]

    # Return in original structure
    coil_current_next = x_next[0]
    magnet_angles_next = x_next[1:]

    return magnet_angles_next, coil_current_next
