import numpy as np
import os
from halogtf.util.calc_runtime import low_kn_boost
from halogtf.io._tables import _update_file

def write_log_entry(state, start_step):
    """ 
    Append a line to the simulation log file.
    Overwrites any lines with step_count >= current step_count.

    Arguments
    ---------
    state : State
        The current simulation state.
    start_step : int
        The starting value of the current simulation run
    """
    io = state.config.io; num = state.config.num
    filepath = os.path.join(io.base_dir, io.model_dir, f"logfile.txt"); chatter = io.chatter
    kn_threshold = num.kn_threshold; du_boost = num.du_boost; kn_width = num.kn_width
    step = state.step_count

    maxvel      = np.max(np.sqrt(state.v2))

    eps_du_eff = num.eps_du * low_kn_boost(state.kn_cond_c, kn_threshold, du_boost, kn_width)

    # Average each accepted step's limiter fraction, not the ratio of averages.
    # dr is the final HE correction, not total shell displacement. Iteration
    # counters count retries/additional solves; split/merge count operations.
    count = state.log_steps
    # Each entry is (header, value, minimum width). Edit widths here to
    # customize the logfile and console layout; text is never truncated.
    columns = [
        ('step', step, 10),
        ('time', state.t, 13),
        ('<dt>', state.dt_cum / count if count else None, 13),
        ('n', state.n, 6),
        ('rho0', state.rho[0], 13),
        ('v_max', maxvel, 13),
        ('kn_c', state.kn_c, 13),
        ('kn_cond_c', state.kn_cond_c, 13),
        ('eps_du_eff', eps_du_eff, 13),
        ('<du lim>', state.du_limit_cum / count if count else None, 13),
        ('<dr lim>', state.dr_max_cum / num.eps_dr / count if count else None, 13),
        ('<n_retry_du>', state.n_iter_du / count if count else None, 13),
        ('<n_iter_dr>', state.n_iter_dr / count if count else None, 13),
        ('n_split', state.n_split, 8),
        ('n_merge', state.n_merge, 8),
    ]
    values = [('N/A' if value is None else str(value)
               if isinstance(value, (int, np.integer)) else f'{value:.6e}')
              for _, value, _ in columns]
    widths = [max(width, len(name), len(value))
              for (name, _, width), value in zip(columns, values)]
    header = '  '.join(f'{name:>{width}}' for (name, _, _), width in zip(columns, widths)) + '\n'
    new_line = '  '.join(f'{value:>{width}}' for value, width in zip(values, widths)) + '\n'
    _update_file(filepath, header, new_line, step)

    state.n_iter_du = state.n_iter_dr = 0
    state.n_split = state.n_merge = state.log_steps = 0
    state.dt_cum = state.du_max_cum = state.dr_max_cum = 0.0
    state.du_limit_cum = 0.0

    if chatter:
        if step == 0:
            print("Log file initialized:")
        if step == start_step:
            print(header[:-1])
        print(new_line[:-1])
