import numpy as np
import os
from halogtf.util.calc_slopes import calc_balberg_zeta, calc_dlnmc_dlnvc, calc_dlnrhoc_dlnvc
from halogtf.util.calc_core import calc_core_r_rho_m_v2, calc_rmn_rho_m_v2
from halogtf.util.calc_kp import factors
from halogtf.parameters.constants import Constants as const
from halogtf.io._tables import _update_file

def write_time_evolution(state, last=False):
    """
    Append time evolution data to time_evolution.txt.

    tsc_c is r_c / sqrt(v2_c), converted to the same t_s units as time.
    K_L_c/K_S_c and K_L_m2/K_S_m2 are evaluated at the mass-averaged
    dispersions v2_c and v2_m2, not averages of local transport factors.

    Arguments
    ---------
    state : State
        The current simulation state.
    last : bool
        If True, append derived core-evolution slopes and zeta_balb.
    """
    filepath = os.path.join(
        state.config.io.base_dir,
        state.config.io.model_dir,
        "time_evolution.txt"
    )
    step    = state.step_count
    t       = state.t
    t_Gyr   = t * state.char.t_s * const.sec_to_Gyr
    
    r = state.r; rmid = state.rmid; rho = state.rho; v2 = state.v2; m = state.m

    r_c, rho_c, m_c, v2_c, tsc_c            = calc_core_r_rho_m_v2(r, rmid, rho, v2, m)
    r_m2, rho_m2, m_m2, v2_m2               = calc_rmn_rho_m_v2(r, rmid, rho, v2, m, 2.0)
    drfrac_max                              = np.max(np.diff(r[1:]) / np.sqrt(r[1:-1] * r[2:]))

    maxvel      = np.max(np.sqrt(state.v2))
    # Convert dispersion-crossing time from r_s/v_s to amplitude time t_s.
    tsc_c *= state.char.dynamical_time_factor
    what = state.char.w_char
    model_id = state.config.scatter.model_id
    order = state.config.scatter.smfp_order
    x_c = np.sqrt(v2_c) / what
    x_m2 = np.sqrt(v2_m2) / what
    kl_c, ks_c, _, _ = factors(v2_c, what, model_id, order)
    kl_m2, ks_m2, _, _ = factors(v2_m2, what, model_id, order)

    columns = [
        ("step", step),
        ("dt", state.dt),
        ("n", state.n),
        ("time", t),
        ("time_Gyr", t_Gyr),
        ("rho0", state.rho[0]),
        ("v_max", maxvel),
        ("kn_c", state.kn_c),  # Amplitude-reference mean, as before.
        ("kn_cond_c", state.kn_cond_c),  # Conductivity-effective core mean.
        ("r_c", r_c),
        ("rho_c", rho_c),
        ("m_c", m_c),
        ("v2_c", v2_c),
        ("x_c", x_c), ("K_L_c", kl_c), ("K_S_c", ks_c),
        ("r_m2", r_m2),
        ("rho_m2", rho_m2),
        ("m_m2", m_m2),
        ("v2_m2", v2_m2),
        ("x_m2", x_m2), ("K_L_m2", kl_m2), ("K_S_m2", ks_m2),
        ("drfrac_max", drfrac_max),
        ("tsc_c", tsc_c)
    ]

    # Build header
    header = "  ".join(f"{name:>12}" for name, _ in columns) + "\n"

    # Build row
    formatted_values = []
    for name, value in columns:
        if isinstance(value, int):
            formatted_values.append(f"{value:12d}")
        else:
            formatted_values.append(f"{value:12.6e}")

    new_line = "  ".join(formatted_values) + "\n"

    _update_file(filepath, header, new_line, step)

    if state.config.io.chatter and step == 0:
        print("Time evolution file initialized.")

    if last:
        finalize_time_evolution(state)

def finalize_time_evolution(state):
    """Add the derived slope columns after committing the base history."""
    io = state.config.io
    filepath = os.path.join(io.base_dir, io.model_dir, "time_evolution.txt")
    tevol_data = extract_time_evolution_data(filepath)

    dlnmc_dlnvc = calc_dlnmc_dlnvc(tevol_data['m_c'], tevol_data['v2_c'], 31)
    _append_column_to_time_evolution_file(filepath, "dlnmc_dlnvc", dlnmc_dlnvc)

    dlnrhoc_dlnvc = calc_dlnrhoc_dlnvc(tevol_data['rho_c'], tevol_data['v2_c'], 31)
    _append_column_to_time_evolution_file(filepath, "dlnrhocdlnvc", dlnrhoc_dlnvc)

    zeta_c = calc_balberg_zeta(tevol_data['m_c'], tevol_data['v2_c'], 31)
    _append_column_to_time_evolution_file(filepath, "zeta_balb", zeta_c)

    if state.config.io.chatter:
        print("Time evolution file finalized.")

def _append_column_to_time_evolution_file(filepath, colname, values):
    """
    Append a new column to an existing time evolution file.

    Arguments
    ---------
    filepath : str
        Path to the time evolution file.
    colname : str
        Name of the new column.
    values : ndarray, shape (N,)
        Values to append to each data row.
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    header = lines[0]
    data_lines = lines[1:]

    if len(data_lines) != values.shape[0]:
        raise ValueError("Number of values does not match number of data rows")

    # Add new column name to header
    new_header = header.rstrip("\n") + f"  {colname:>12}\n"

    # Add one new value to each data row
    new_lines = [new_header]

    for line, value in zip(data_lines, values):
        new_line = line.rstrip("\n") + f"  {value:12.6e}\n"
        new_lines.append(new_line)

    with open(filepath, "w") as f:
        f.writelines(new_lines)

def extract_time_evolution_data(filepath):
    """
    Extract time-evolution data from a halogtf time_evolution.txt file.

    Parameters
    ----------
    filepath : str
        Path to the time_evolution.txt file.

    Returns
    -------
    dict
        Dictionary mapping column names to numpy arrays,
        plus 'model_id'.
    """
    # Read header (first line)
    with open(filepath, 'r') as f:
        header = f.readline().strip().split()

    # Load data (skip header)
    data = np.loadtxt(filepath, skiprows=1)

    # Handle single-row case
    if data.ndim == 1:
        data = data[np.newaxis, :]

    # Build dictionary dynamically
    result = {col: data[:, i] for i, col in enumerate(header)}

    # Extract model_id from directory name
    model_dir = os.path.basename(os.path.dirname(filepath))
    model_id = int(model_dir.replace("Model", ""))

    result['model_id'] = model_id

    return result
