import numpy as np
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
from halogtf.util.calc_slopes import calc_s_dsdr, calc_dlogrho_dlogp
from halogtf.util.calc_runtime import calc_kappa_cell, calc_kappa_edge
from halogtf.util.calc_kp import factors
from halogtf.io._tables import _update_file

def _safe_div(num, den):
    return 0.0 if den == 0 else num / den

def write_profile_snapshot(state, initialize=False, ic_filename=None):
    """ 
    Write full radial profiles to disk.

    Arguments
    ---------
    state : State
        The current simulation state.
    initialize : bool
        If True, this is part of initializing the grid and should not increment the snapshot index.
    ic_filename : str, optional
        If provided, this is part of writing an initial condition file.
    """
    if ic_filename is None:
        io = state.config.io
        filename = os.path.join(io.base_dir, io.model_dir, f"profile_{state.snapshot_index}.dat")
    else:
        filename = ic_filename

    # If not initializing, remove any higher-index snapshot files
    if not initialize:
        snapshot_dir = os.path.join(io.base_dir, io.model_dir)

        for fname in os.listdir(snapshot_dir):
            if not fname.startswith("profile_") or not fname.endswith(".dat"):
                continue

            try:
                idx = int(fname[len("profile_"):-len(".dat")])
            except ValueError:
                continue  # ignore unexpected files

            if idx > state.snapshot_index:
                os.remove(os.path.join(snapshot_dir, fname))

    # kn/mfp remain amplitude-reference columns. The appended *_cond columns
    # describe conductivity; mfp_cond is an effective length in units of r_s,
    # not a literal collision mean free path.
    # On the fly computations
    s, dsdr = calc_s_dsdr(state.v2, state.rho, state.rmid)
    dlnrhodlnp = calc_dlogrho_dlogp(state.v2, state.rho)
    drltemp = np.empty_like(state.rho)
    drltemp[0] = np.nan
    drltemp[1:] = (state.r[2:] - state.r[1:-1]) / state.ltemp[1:]
    mfpltemp = state.mfp / state.ltemp
    mfp_cond_ltemp = state.mfp_cond / state.ltemp
    x = np.sqrt(state.v2) / state.char.w_char
    moments = np.array([factors(T, 
                                state.char.w_char, 
                                state.config.scatter.model_id, 
                                state.config.scatter.smfp_order)
                        for T in state.v2])
    # Transport factors at cell temperatures; not collision cross sections.
    k_l_factor, k_s_factor = moments[:, 0], moments[:, 1]
    scatter = state.config.scatter
    a = float(scatter.a); b = float(scatter.b); beta = float(scatter.beta); sigma_m_0 = float(state.char.sigma_m_0_char); alph = float(scatter.alph);
    k_lc, k_sc, k_totc = calc_kappa_cell(state.v2, state.rho, state.rmid, a, b, beta, sigma_m_0, alph, float(state.char.w_char), scatter.model_id, state.char.k_l_ref, state.char.k_s_ref, scatter.smfp_order,)
    krat_c = k_sc / k_lc
    k_le, k_se, k_tote = calc_kappa_edge(state.v2, state.rho, state.r, a, b, beta, sigma_m_0, alph, float(state.char.w_char), scatter.model_id, state.char.k_l_ref, state.char.k_s_ref, scatter.smfp_order,)
    krat_e = k_se / k_le

    with open(filename, "w") as f:
        header = (
            f"{'i':>6}  {'log_r':>12}  {'log_rmid':>12}  {'m':>12}  "
            f"{'rho':>12}  {'v2':>12}  {'kn':>12}  {'ltemp':>12}  {'mfp':>12}  {'drfrac':>12}  "
            f"{'drltemp':>12}  {'mfpltemp':>12}  "
            f"{'k_sc':>12}  {'k_lc':>12}  {'k_totc':>12}  "
            f"{'k_se':>12}  {'k_le':>12}  {'k_tote':>12}  "
            f"{'krat_c':>12}  {'krat_e':>12}  "
            f"{'dttcool':>12}  {'tdyntcool':>12}  {'s':>12}  {'dsdr':>12}  {'dlnrhodlnp':>12}  "
            f"{'kn_cond':>12}  {'mfp_cond':>12}  "
            f"{'x':>12}  {'K_L':>12}  {'K_S':>12}  {'mfp_cond_ltemp':>16}\n"
        )
        dt = state.dt ### for the timescales

        f.write(header)
        for i in range(len(state.r) - 1):
            f.write(
                f"{i:6d}  "
                f"{np.log10(state.r[i+1]):12.6e}  "
                f"{np.log10(state.rmid[i]):12.6e}  "
                f"{state.m[i+1]:12.6e}  "
                f"{state.rho[i]:12.6e}  "
                f"{state.v2[i]:12.6e}  "
                f"{state.kn[i]:12.6e}  "
                f"{state.ltemp[i]:12.6e}  "
                f"{state.mfp[i]:12.6e}  "
                f"{state.drfrac[i]:12.6e}  "
                f"{drltemp[i]:12.6e}  "
                f"{mfpltemp[i]:12.6e}  "
                f"{k_sc[i]:12.6e}  "
                f"{k_lc[i]:12.6e}  "
                f"{k_totc[i]:12.6e}  "
                f"{k_se[i]:12.6e}  "
                f"{k_le[i]:12.6e}  "
                f"{k_tote[i]:12.6e}  "
                f"{krat_c[i]:12.6e}  "
                f"{krat_e[i]:12.6e}  "
                f"{_safe_div(dt, state.t_cool[i]):12.6e}  "
                f"{_safe_div(state.t_dyn[i], state.t_cool[i]):12.6e}  "
                f"{s[i]:12.6e}  "
                f"{dsdr[i]:12.6e}  "
                f"{dlnrhodlnp[i]:12.6e}  "
                f"{state.kn_cond[i]:12.6e}  "
                f"{state.mfp_cond[i]:12.6e}  "
                f"{x[i]:12.6e}  {k_l_factor[i]:12.6e}  {k_s_factor[i]:12.6e}  "
                f"{mfp_cond_ltemp[i]:16.6e}\n"
            )
    
    if ic_filename is None:
        append_snapshot_conversion(state)

        if io.chatter:
            if (ic_filename is None) and (state.step_count == 0):
                print("Initial profiles written to disk.")

        if not initialize: # Do not increment if this is part of intializing the grid
            state.snapshot_index += 1

    else:
        print(f"Initial condition file written to {filename}.")

def append_snapshot_conversion(state):
    """
    Append conversion between snapshot_index and time

    Arguments
    ---------
    state : State
        The current simulation state.
    """
    filepath = os.path.join(
        state.config.io.base_dir, 
        state.config.io.model_dir, 
        f"snapshot_conversion.txt"
        )
    index = state.snapshot_index
    
    header = (f"{'index':>6}  {'time':>12}  {'step':>10}\n")

    new_line = (
        f"{index:6d}  "
        f"{state.t:12.6e}  "
        f"{state.step_count:10d}\n"
    )

    _update_file(filepath, header, new_line, index)

def extract_snapshot_indices(model_dir):
    """
    Extract snapshot indices and times from snapshot_conversion.txt.

    Parameters
    ----------
    model_dir : str
        Path to the model directory.

    Returns
    -------
    dict
        Dictionary mapping snapshot_conversion.txt column names to numpy arrays.
    """
    path = os.path.join(model_dir, "snapshot_conversion.txt")

    # Read file with column names from header
    data = np.genfromtxt(path, names=True, dtype=None, encoding=None)

    # Handle single-row case (genfromtxt returns 0-d structured array)
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)

    # Convert structured array to dictionary
    result = {}
    for name in data.dtype.names:
        col = data[name]

        # Optional: cast integer-like columns
        if np.issubdtype(col.dtype, np.integer):
            result[name] = col.astype(int)
        else:
            result[name] = col

    return result

def get_time_conversion(filepath, index):
    """
    Get conversion from index to time from snapshot_conversion.txt.

    Parameters
    ----------
    filepath : str
        Path to the profile_x.dat file.
    index : int
        Snapshot index at which to get time

    Returns
    -------
    float
        Time value.
    """
    # Find snapshot_conversion.txt in the same ModelXXXXX directory
    model_dir = os.path.dirname(filepath)

    data = extract_snapshot_indices(model_dir)

    # Lookup time
    idx = np.where(data['index'] == index)[0][0]
    t = data['time'][idx]

    return t

def extract_snapshot_data(filepath, add_time=True):
    """
    Extract header-named columns from a profile snapshot.

    Parameters
    ----------
    filepath : str
        Path to a profile_*.dat file (or an IC file with add_time=False).
    add_time : bool, optional
        If True, find the time from the snapshot conversion file.

    Returns
    -------
    dict
        Dictionary of numpy arrays with keys from snapshot header row
    """
    # Read first line
    with open(filepath, "r") as f:
        header = f.readline().strip().split()

    # Load data
    data = np.loadtxt(filepath, skiprows=1)

    # Handle single-row case
    if data.ndim == 1:
        data = data[np.newaxis, :]

    # Preserve infinities: they can represent vanishing gradients or rates.

    # Build dictionary dynamically
    result = {col: data[:, i] for i, col in enumerate(header)}

    # Extract timestep number from filepath and get time
    if add_time:
        basename = os.path.basename(filepath)
        step = int(basename.replace("profile_", "").replace(".dat", ""))
        result["time"] = get_time_conversion(filepath, step)

    return result

def load_snapshot_bundle(model_dir: Union[str, Path], snapshot: Optional[int] = None) -> Dict[str, Any]:
    """
    Load one snapshot and its matching index, time, and step count.

    Parameters
    ----------
    model_dir : str | Path
        Path to the model directory.
    snapshot : int or None
        Snapshot index to load. If None, loads the latest snapshot in snapshot_conversion.txt.

    Returns
    -------
    dict
        Includes everything from extract_snapshot_data(profile_<idx>.dat) plus:
          - 'snapshot_index'       : int  (the index that was loaded)
          - 'step_count'           : int  (the selected snapshot's step)
          - 'time'                 : float (the selected snapshot's time in t_s)
    """
    # Basic checks
    pdir = Path(model_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {pdir}")

    # Load the conversion table
    conv = extract_snapshot_indices(str(pdir))

    # Choose which snapshot to load
    if snapshot is None:
        # Latest snapshot is the last entry in the table
        snap_idx = int(conv["index"][-1])
    else:
        snap_idx = int(snapshot)  # ensure int
        # sanity: ensure it exists in the table
        if snap_idx not in set(conv["index"].tolist()):
            # not fatal strictly, but helpful to warn early
            raise ValueError(
                f"Snapshot index {snap_idx} not present in snapshot_conversion.txt "
                f"(available: {conv['index'].tolist()})"
            )
    # Find the row in conv corresponding to snap_idx
    row_idx = int(np.where(conv["index"] == snap_idx)[0][0])
    step_val = int(conv["step"][row_idx])
    t_val    = float(conv["time"][row_idx])

    # Resolve the profile file path and load its arrays
    profile_path = pdir / f"profile_{snap_idx}.dat"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {profile_path}")
    
    # Load arrays/time for the chosen snapshot
    snap_payload = extract_snapshot_data(str(profile_path))

    out: Dict[str, Any] = dict(snap_payload)
    out.update(
        {
            "snapshot_index": snap_idx,
            "step_count": step_val,
            "time": t_val
        }
    )
    return out
