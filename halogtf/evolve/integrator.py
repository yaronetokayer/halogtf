import numpy as np
from halogtf.io.checkpoint import write_checkpoint
from halogtf.io.write import finalize_time_evolution, write_profile_snapshot, write_log_entry, write_time_evolution
from halogtf.io.write import write_profile_snapshot, write_log_entry, write_time_evolution
from halogtf.evolve.transport import conduct_implicit_tcool_dulim
from halogtf.evolve.hydrostatic import revirialize, STATUS_SHELL_CROSSING #, compute_mass
from halogtf.evolve.split import check_drfrac_split, check_drfrac_merge, split_grid, merge_grid, STATUS_SPLITS, STATUS_MERGES
from halogtf.util.calc_runtime import low_kn_boost, calc_ltemp

def run_until_stop(state, start_step, **kwargs):
    """
    Repeatedly step forward until t >= t_halt or halting criterion met.
    """
    ##################
    ### Set locals ###
    ##################

    # User halting criteria
    steps       = kwargs.get('steps', None)
    time_limit  = kwargs.get('stoptime', None)
    rho0_limit  = kwargs.get('rho0', None)
    step_i      = state.step_count if steps is not None else None
    time_i      = state.t if time_limit is not None else None

    # Locals for speed + type hardening
    config = state.config
    io = config.io; num = config.num; grid = config.grid; stop = config.stop
    
    t_evol = bool(io.t_evol); profiles = bool(io.profiles); chatter = bool(io.chatter)
    t_halt = float(stop.t_halt); rho0_halt = float(stop.rho0_halt)
    drho_tevol = float(io.drho_tevol); drho_prof = float(io.drho_prof)
    nlog = int(io.nlog); nupdate = int(io.nupdate); ncheckpoint = io.ncheckpoint

    grid_splitting = bool(grid.grid_splitting); drfrac_max = float(grid.drfrac_max); drfrac_min = float(grid.drfrac_min)

    # For time-stepping
    safety = 0.99
    kn_threshold = num.kn_threshold
    du_boost = num.du_boost
    kn_width = num.kn_width

    # Preallocate working arrays for main loop
    # Found that preallocating for conduction tridiagonal solve does not save time
    a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1, work_n2, work_nint = allocate_work_arrays(state.n)

    #################
    ### Main loop ###
    #################

    while state.t < t_halt:

        ###########################
        ### 1. Prepare timestep ###
        ###########################

        #--- Increment counter
        state.step_count += 1
        step_count = state.step_count

        eps_du_eff = num.eps_du * low_kn_boost(state.kn_cond_c, kn_threshold, du_boost, kn_width)

        if step_count == 1:
            dt_prop = 1.0 # We have no maxdu yet

        else:         
            #--- du-limited dt using proportional control
            # A zero-gradient step has no conduction error to invert.
            fac = safety * eps_du_eff / state.du_max if state.du_max > 0.0 else 2.0
            dt_prop = fac * state.dt

        ########################
        ### 2. Adaptive grid ###
        ########################

        #--- Cell-splitting/merging
        if grid_splitting:
            # Check for splitting
            status = check_drfrac_split(state.r, work_nint, drfrac_max)
            if status == STATUS_SPLITS:
                state.n_split += 1  # Split operations since the last log entry.
                split_grid(state, work_nint)
                state.resize_state_arrays()
                a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1, work_n2, work_nint = allocate_work_arrays(state.n)

            # Check for merging
            status = check_drfrac_merge(state.r, work_nint, drfrac_min, drfrac_max)
            if status == STATUS_MERGES:
                state.n_merge += 1  # Merge operations, not net cell-count changes.
                merge_grid(state, work_nint)
                state.resize_state_arrays()
                a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1, work_n2, work_nint = allocate_work_arrays(state.n)

        ####################
        ### 3. Integrate ###
        ####################

        #--- Integrate time step
        integrate_time_step(state, config, dt_prop, eps_du_eff, step_count,
                            a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1, work_n2)

        if chatter and step_count % nupdate == 0:
            print(f"Completed step {step_count}", end='\r', flush=True)

        ######################################
        ### 4. Halting and Output Triggers ###
        ######################################
        rho0 = state.rho[0]
        invalid = not np.isfinite(rho0)

        # Triggering criteria
        density_stop = rho0 > rho0_halt and state.t > 50
        user_stop = (
            (steps is not None and step_count - step_i >= steps)
            or (time_limit is not None and state.t - time_i >= time_limit)
            or (rho0_limit is not None and rho0 >= rho0_limit)
        )
        final = invalid or density_stop or user_stop or state.t >= t_halt
        checkpoint_due = step_count % ncheckpoint == 0 and not invalid
        force_output = checkpoint_due or final

        profile_due = profiles and abs(rho0 - state.rho0_last_prof) / state.rho0_last_prof > drho_prof
        history_due = t_evol and abs(rho0 - state.rho0_last_tevol) / state.rho0_last_tevol > drho_tevol

        # Check output criteria
        if force_output or profile_due:
            write_profile_snapshot(state)
            state.rho0_last_prof = float(rho0)

        if force_output or profile_due or history_due:
            write_time_evolution(state)

        if force_output or history_due:
            state.rho0_last_tevol = float(rho0)

        if final or step_count % nlog == 0:
            write_log_entry(state, start_step)

        if checkpoint_due:
            write_checkpoint(state)

        # Check halting criteria
        if final:
            finalize_time_evolution(state)
            if chatter:
                if invalid:
                    print("Simulation halted: central density is nonfinite")
                elif density_stop:
                    print("Simulation halted: central density exceeds halting value")
                elif user_stop:
                    print("Simulation halted: user stopping condition reached")
            break

        ##############
        ### 6. Log ###
        ##############

        if step_count % nlog == 0:
            write_log_entry(state, start_step)

    if state.t >= t_halt:
        if chatter:
            print("Simulation halted: max time exceeded")

def integrate_time_step(state, config,                                          # State arrays
                        dt_prop, eps_du_eff, step_count,                        # Instantaneous variables
                        a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, # Memory allocations (N-1,)
                        work_n1, work_n2                                        # Memory allocations (N,)
                        ):
    """
    Advance state by one time step.
    Applies conduction, revirialization, updates time, and checks stability diagnostics.

    Arguments
    ---------
    state : State
        The current simulation state.
    config : Config
        Configuration object for simulation.
    eps_du_eff : float
        Effective du criterion for adaptive time-stepping, which may be relaxed in low-kn regime.
    dt_prop : float
        Proposed dt from the previous accepted conduction error.
    step_count : int
        Step count
    a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc : ndarray (N-1,)
        Memory allocation for working arrays
    work_n1, work_n2 : ndarray (N,)
        Memory allocation for working arrays
    """

    # Store state attributes for fast access in loop and to pass into njit functions
    num = config.num; scatter = config.scatter; char = state.char

    a = float(scatter.a); b = float(scatter.b); beta = float(scatter.beta)
    smfp_order = scatter.smfp_order
    sigma_m_0 = float(char.sigma_m_0_char); w_char = float(char.w_char)
    k_l_ref = float(char.k_l_ref); k_s_ref = float(char.k_s_ref)
    alph = float(scatter.alph); model_id = scatter.model_id
    eps_dr = float(num.eps_dr)
    max_iter_du = num.max_iter_du; max_iter_dr = num.max_iter_dr

    # Pointers to state arrays for easy access
    r       = np.asarray(state.r,       dtype=np.float64)
    m       = np.asarray(state.m,       dtype=np.float64)
    v2      = np.asarray(state.v2,      dtype=np.float64)
    rho     = np.asarray(state.rho,     dtype=np.float64)
    t_cool  = np.asarray(state.t_cool,  dtype=np.float64)

    # Compute total enclosed mass including baryons, perturbers, etc.
    # May need to move elsewhere depending on how m is updated
    # Current version just returns m as is
    # m_tot = compute_mass(m)

    ### Step 1: Energy transport ###
    # implicit: work_n1 used to store dv2, x_alloc used for rho_int
    du_max, dt_prop, iter_du = conduct_implicit_tcool_dulim(v2, rho, r, m, work_n1, t_cool, x_alloc, dt_prop, a, b, beta, sigma_m_0, w_char, smfp_order, alph, model_id, eps_du_eff, max_iter_du, k_l_ref, k_s_ref)
    
    if iter_du == -1:
        raise RuntimeError(f"Step {step_count}: Max iterations exceeded in implicit conduction step.")
        
    np.multiply(rho, v2, out=work_n2) # work_n2 is used for p, needed for revir and to set v2 later
    
    ### Step 2: Reestablish hydrostatic equilibrium ###
    iter_dr = 0
    while True:
        # work_n1 used to store old shell volumes; work_n2 is p
        status, dr_max = revirialize(r, rho, work_n2, m, 
                                    a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1) # Modifies r, rho, p in place

        # Shell crossing is reported by a status code.
        if status == STATUS_SHELL_CROSSING:
            raise RuntimeError(f"Step {step_count}: Shell crossing in revirialization step")
        
        # Check dr criterion
        """
        With new step to ensure equilibrium in initialization, no longer a need to accept larger dr in first time step.
        If needed, can reintroduce with 'and (step_count != 1):' in the if statement below.
        """
        if dr_max > eps_dr:
            if iter_dr >= max_iter_dr:
                raise RuntimeWarning("Max iterations exceeded for dr in revirialization step")
            iter_dr += 1
            continue # Go to top of loop, repeat revirialize with new values

        # Break out of loop
        break

    ### Step 3: Update state variables ###

    # r, rho, and pressure were modified in place.
    # Still need to update v2 based on the new p and rho
    np.divide(work_n2, rho, out=state.v2)

    ### Derived quantities ###

    # rmid
    np.add(r[1:], r[:-1], out=state.rmid)
    state.rmid *= 0.5

    # Keep amplitude-reference and conductivity-effective diagnostics distinct.
    # The low-Kn boost uses the conductivity-effective core kn_cond_c.
    state._update_transport_diagnostics()

    # drfrac
    state.drfrac[0] = np.nan
    np.divide(r[2:], r[1:-1], out=work_n1[1:])
    np.subtract(work_n1[1:], 1.0, out=state.drfrac[1:])
    np.sqrt(work_n1[1:], out=work_n1[1:])
    np.divide(state.drfrac[1:], work_n1[1:], out=state.drfrac[1:])

    # ltemp
    calc_ltemp(state.ltemp, state.v2, state.rmid)

    # Diagnostics
    state.n_iter_du += iter_du
    state.n_iter_dr += iter_dr
    state.dt_cum += float(dt_prop)
    state.dr_max_cum += float(dr_max)
    state.du_max_cum += float(du_max)
    state.du_limit_cum += float(du_max) / eps_du_eff
    state.log_steps += 1

    state.du_max    = float(du_max)
    state.dt        = float(dt_prop)
    state.t         += float(dt_prop)

    ### Time scales ###
    np.sqrt(rho, out=state.t_dyn)
    np.reciprocal(state.t_dyn, out=state.t_dyn)
    # Convert r_s/v_s dynamical time to the amplitude-based time unit t_s.
    state.t_dyn *= char.dynamical_time_factor
    
    # init = config.init; cored = (init.profile == 'abg') and (float(init.gamma) < 1.0)

def allocate_work_arrays(n):
    n_int = n - 1

    a_alloc   = np.empty(n_int, dtype=np.float64)
    b_alloc   = np.empty(n_int, dtype=np.float64)
    c_alloc   = np.empty(n_int, dtype=np.float64)
    y_alloc   = np.empty(n_int, dtype=np.float64)
    x_alloc   = np.empty(n_int, dtype=np.float64)
    gam_alloc = np.empty(n_int, dtype=np.float64)

    work_n1   = np.empty(n, dtype=np.float64)
    work_n2   = np.empty(n, dtype=np.float64)
    work_nint = np.zeros(n, dtype=np.int64)

    return a_alloc, b_alloc, c_alloc, y_alloc, x_alloc, gam_alloc, work_n1, work_n2, work_nint
