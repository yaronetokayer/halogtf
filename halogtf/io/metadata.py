import os
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union

def _coerce_scalar(s: str) -> Union[bool, int, float, str]:
    """
    Convert a string token into bool/int/float if possible; otherwise return original string.
    """
    t = s.strip()
    if t == "":
        return ""  # allow blank values if they ever appear
    # Booleans
    if t == "True":
        return True
    if t == "False":
        return False
    # Int
    try:
        # Ensure ints like "004" are preserved as int 4 (expected)
        i = int(t)
        return i
    except ValueError:
        pass
    # Float (incl. scientific notation)
    try:
        f = float(t)
        return f
    except ValueError:
        pass
    # String fallback (e.g., paths)
    return t

def make_dir(state):
    """
    Create the model directory if it doesn't exist.

    Arguments
    ---------
    state : State
        The current simulation state.
    """
    model_dir = state.config.io.model_dir
    base_dir = state.config.io.base_dir

    full_path = os.path.join(base_dir, model_dir)
    
    if not os.path.exists(full_path):
        os.makedirs(full_path)
        if state.config.io.chatter:
            print(f"Created directory: {full_path}")
    else:
        if not state.config.io.overwrite:
            raise FileExistsError(f"Model directory exists and overwrite=False: {full_path}")
        if state.config.io.chatter:
            print(f"Directory already exists: {full_path}")

def write_metadata(state):
    """
    Write model metadata to disk for reference.

    Arguments
    ---------
    state : State
        The current simulation state.
    """
    io = state.config.io
    filename = os.path.join(io.base_dir, io.model_dir, f"model_metadata.txt")

    def dump_attrs(obj, indent=0):
        lines = []
        for key in sorted(vars(obj)):
            val = getattr(obj, key)
            if hasattr(val, '__dict__'):  # it's a nested config object
                lines.append(" " * indent + f"{key}:")
                lines.extend(dump_attrs(val, indent + 4))
            else:
                lines.append(" " * indent + f"{key}: {val}")
        return lines

    with open(filename, "w") as f:
        f.write(f"Model {io.model_no:05d} Metadata\n")
        f.write("=" * 40 + "\n\n")
        lines = dump_attrs(state.config)
        f.write("\n".join(lines) + "\n")

    if state.config.io.chatter:
        print(f"Model information written to model_metadata.txt")

def write_char_params(state):
    """
    Write characteristic parameters to a file.

    Arguments
    ---------
    state : State
        The current simulation state.
    """
    char        = state.char
    io          = state.config.io
    filename    = os.path.join(io.base_dir, io.model_dir, f"char_params.txt")

    # Get items from char's attributes
    items = list(char.__dict__.items())

    # Extract names and values, converting None to NaN and ensuring floats
    names = [key for key, value in items]
    values = [
        np.nan if value is None else float(value)
        for key, value in items
    ]

    # Set column width for formatting
    col_width = 18
    # Create header string with right-aligned names
    header = "".join(f"{name:>{col_width}}" for name in names)
    # Format string for scientific notation
    fmt = f"%{col_width}.8e"

    # Save the values to file with header
    np.savetxt(
        filename,
        [values],
        header=header,
        fmt=fmt,
        delimiter='',
        comments=""
    )

    # Print message if chatter is enabled
    if state.config.io.chatter:
        print(f"Characteristic parameters written to char_params.txt")

def import_metadata(model_dir: Union[Path, str]) -> Dict[str, Dict[str, Any]]:
    """
    Read `<model_dir>/model_metadata.txt` and return a dict-of-dicts.

    Expected file structure (YAML-like):
        <header line>
        ========================================
        section_name:
            key: value
            key: value
        other_section:
            key: value
            ...

    Returns
    -------
    dict
        e.g. {
          "_init": {...},
          "grid": {...},
          "io": {...},
          "num": {...},
          "scatter": {...},
          "stop": {...},
        }

    Raises
    ------
    FileNotFoundError
        If model_dir or model_metadata.txt is missing.
    ValueError
        If the file is malformed (e.g., a key-value outside a section).
    """
    pdir = Path(model_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {pdir}")

    meta_path = pdir / "model_metadata.txt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")
    
    # Parse
    out: Dict[str, Dict[str, Any]] = {}
    current_section: Optional[str] = None

    with meta_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")

            # Skip blank lines and separators
            if not line.strip():
                continue
            if set(line.strip()) == {"="}:  # e.g., "====="
                continue

            # Skip the header line like "Model 00004 Metadata"
            if line.startswith("Model ") and line.endswith(" Metadata"):
                continue

            # Section header? (e.g., "grid:" / "_init:")
            stripped = line.strip()
            if stripped.endswith(":") and (":" not in stripped[:-1]):
                # New section
                current_section = stripped[:-1]  # drop trailing colon
                out[current_section] = {}
                continue

            # Expect key-value inside a section, like "    _rmin: 200"
            if current_section is None:
                # If someone placed a key: value outside any section
                raise ValueError(
                    f"Malformed metadata: found key-value outside a section near line: {line!r}"
                )

            # Must contain a colon to split key and value
            if ":" not in line:
                # Allow odd lines to be ignored? Safer to error out:
                raise ValueError(
                    f"Malformed metadata: expected 'key: value' in section '{current_section}', got: {line!r}"
                )

            # Split on the first colon only, to allow paths with colons (rare) later
            key_part, value_part = line.split(":", 1)
            key = key_part.strip()
            value = _coerce_scalar(value_part)

            out[current_section][key] = value

    return out