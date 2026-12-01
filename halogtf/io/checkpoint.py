"""Save and resume a HaloGTF simulation at the end of an accepted timestep.

Each model directory has one rolling ``checkpoint.npz``. It contains the
full-precision shell state used to advance the solver, plus the text outputs
needed to make the model directory agree with that state when a run resumes.

For example, suppose step 10 wrote a checkpoint and the run continued to
step 12. ``State.from_checkpoint(model_dir)`` loads step 10 in memory and
leaves the files at step 12 available for inspection. The first resumed
``run()`` restores the outputs through step 10 and starts integrating step 11.
Only one process should write to a model directory at a time.
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np

from halogtf.config import Config
from halogtf.parameters.char_params import CharParams


# r and m live on the n+1 shell edges. rho, v2 and the diagnostics live in
# the n cells. Saving m directly preserves small differences between adjacent
# enclosed masses that can round to zero in a text profile.
ARRAYS = ("r", "m", "rho", "v2", "t_cool", "drfrac", "t_dyn")
SCALARS = (
    # dt, du_max and kn_cond_c enter the next adaptive timestep proposal.
    "t", "dt", "du_max", "kn_c", "kn_cond_c", "step_count", "snapshot_index",
    # rho0_last_* are the innermost-cell densities used by the two output
    # triggers. The remaining counters and sums cover the current log interval.
    "rho0_last_prof", "rho0_last_tevol", "log_steps", "dt_cum",
    "dr_max_cum", "du_max_cum", "du_limit_cum", "n_iter_du",
    "n_iter_dr", "n_split", "n_merge",
)
TABLES = ("time_evolution.txt", "snapshot_conversion.txt", "logfile.txt")


@contextmanager
def _atomic_binary_writer(path):
    """Yield a temporary binary file and replace path when the write succeeds.

    Using the destination directory keeps the rename on one filesystem.
    Flush, sync and close the temporary file before publishing it. If writing
    raises an exception, the previously published file is still available.
    """
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_checkpoint(state):
    """Replace this model's checkpoint with the last accepted simulation state.

    Parameters
    ----------
    state : State
        The integrator calls this after writing the checkpoint step's profile,
        time-evolution row and any scheduled log entry. At that point the
        density triggers and log counters describe the start of the next step.

    Notes
    -----
    The archive includes the three text tables as they stood at this step and
    the single profile written here. Earlier radial profiles stay on disk.
    """
    io = state.config.io
    directory = Path(io.base_dir) / io.model_dir
    # Check the evolved quantities. A diagnostic such as t_cool can legitimately
    # be infinite in a shell with zero conductive energy change.
    if not all(np.isfinite(getattr(state, k)).all() for k in ("r", "m", "rho", "v2", "t", "dt", "du_max")):
        raise ValueError("Error writing checkpoint: Nonfinite physical state. Keeping the previous checkpoint.")
    # If this step wrote profile_82.dat, snapshot_index is already 83. Archive
    # file 82 and save the counter as 83 so the next profile uses that number.
    profile = f"profile_{state.snapshot_index - 1}.dat"
    payload = {key: getattr(state, key) for key in (*ARRAYS, *SCALARS)}
    sections = ("init", "grid", "io", "num", "stop", "scatter", "cosmo")
    config = {name: vars(getattr(state.config, name)) for name in sections}
    # format_version identifies the file layout. checkpoint_id identifies this
    # particular save, so a loaded State can detect a later replacement.
    payload.update(format_version=1, checkpoint_id=uuid4().hex,
                   config=json.dumps(config), char=json.dumps(vars(state.char)))
    # Store text as bytes to preserve headers, rounding and row order. These
    # copies also recover rows lost during a later interrupted table rewrite.
    for name in (*TABLES, profile):
        payload[name] = np.frombuffer((directory / name).read_bytes(), dtype=np.uint8)
    with _atomic_binary_writer(directory / "checkpoint.npz") as f:
        np.savez_compressed(f, **payload)


def read_checkpoint(cls, model_dir):
    """Load the saved model in memory for inspection or further integration.

    Parameters
    ----------
    cls : type
        The State class supplied by ``State.from_checkpoint()``.
    model_dir : str or Path
        Model directory containing ``checkpoint.npz``, for example Model20031.

    Returns
    -------
    State
        An instance of cls with the saved clock, adaptive grid and timestep
        controls. Reading leaves all output files untouched.
    """
    directory = Path(model_dir).resolve()
    with np.load(directory / "checkpoint.npz", allow_pickle=False) as data:
        if data["format_version"].item() != 1:
            raise ValueError("Unsupported HaloGTF checkpoint version")
        config = Config.from_dict(json.loads(data["config"].item()))
        if directory.name != config.io.model_dir:
            raise ValueError("Checkpoint model number does not match its directory")
        # A model directory can be copied to another machine. Future output
        # belongs beside the checkpoint that the caller actually opened.
        config.io.base_dir = str(directory.parent)
        # Allocate a State without invoking fresh-run initialization. The saved
        # shells already completed hydrostatic relaxation for this timestep.
        state = cls.__new__(cls)
        state.config = config
        state.char = CharParams()
        vars(state.char).update(json.loads(data["char"].item()))

        for name in ("r", "m", "rho", "v2"):
            setattr(state, name, data[name])
        state.n = state.rho.size
        if (state.r.shape != (state.n + 1,) or state.m.shape != state.r.shape
                or state.v2.shape != (state.n,) or state.rho.ndim != 1):
            raise ValueError("Inconsistent checkpoint grid dimensions")
        # Allocate derived arrays on the restored grid first. This helper fills
        # t_cool with infinity and recalculates drfrac and t_dyn, so install
        # their checkpoint values after it returns.
        state.resize_state_arrays()
        for name in ("t_cool", "drfrac", "t_dyn"):
            values = data[name]
            if values.shape != (state.n,):
                raise ValueError(f"Invalid {name} dimensions in checkpoint")
            setattr(state, name, values)
        # NumPy loads each scalar as a zero-dimensional array. item() restores
        # the Python float or integer expected by the integrator and writers.
        for key in SCALARS:
            setattr(state, key, data[key].item())
        state._checkpoint_to_replay = data["checkpoint_id"].item()
    return state


def restore_checkpoint_outputs(state):
    """Prepare the original output directory for the first resumed ``run()``.

    Parameters
    ----------
    state : State
        State returned by ``read_checkpoint()``, still pointing to the same save.

    Notes
    -----
    Tables are trimmed or recovered to their saved contents. The profile
    written at the checkpoint is also recovered if needed. Earlier profiles
    are preserved. Higher indices belong to the discarded part of the
    previous run.
    """
    io = state.config.io
    directory = Path(io.base_dir) / io.model_dir
    last_index = state.snapshot_index - 1
    profile = f"profile_{last_index}.dat"
    with np.load(directory / "checkpoint.npz", allow_pickle=False) as data:
        if data["checkpoint_id"].item() != state._checkpoint_to_replay:
            raise RuntimeError("A newer checkpoint exists. Reload it before resuming.")
        # Read every output we need before editing the first file. A missing
        # or unreadable archive member therefore fails before any rewind.
        saved = {name: data[name].tobytes() for name in (*TABLES, profile)}
    for name, committed in saved.items():
        path = directory / name
        if path.exists():
            with path.open("r+b") as f:
                # The usual case is an intact prefix followed by newer rows.
                # Drop just the suffix. An exact match needs no write at all.
                if f.read(len(committed)) == committed:
                    if f.read(1):
                        f.truncate(len(committed))
                    continue
        # A terminated table rewrite or final slope calculation can alter the
        # on-disk layout. Recover the original bytes from the committed checkpoint.
        with _atomic_binary_writer(path) as f:
            f.write(committed)
    for path in directory.glob("profile_*.dat"):
        index = path.stem[len("profile_"):]
        if index.isascii() and index.isdecimal() and int(index) > last_index:
            path.unlink()
    # Clear the marker only after all files agree. A second run() on this live
    # object then continues forward without rewinding the directory again.
    state._checkpoint_to_replay = None
