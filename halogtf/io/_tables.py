import os

def _update_file(filepath, header, new_line, index):
    """
    Helper function to update a file.
    If the file doesn't exist, it initializes it.
    If the file does exist, it appends the new_line, erasing all lines with
    a first column >= index.

    Arguments
    ---------
    filepath : str
        Path to the file.
    header : str
        Header row.
    new_line : str
        Row to be appended.
    index : int
        Index to compare to determine where to place new_line
    """

    lines = []

    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            lines = f.readlines()

        if lines and lines[0].strip() == header.strip():
            lines = [lines[0]] + [line for line in lines[1:] if int(line.split()[0]) < index]
        elif lines and lines[0].split()[:len(header.split())] == header.split():
            # A completed history has appended slope columns. Drop only those
            # derived columns when continuing, preserving earlier base rows.
            ncols = len(header.split())
            lines = [header] + [
                '  '.join(line.split()[:ncols]) + '\n'
                for line in lines[1:] if int(line.split()[0]) < index
            ]
        elif index == 0 or not lines:
            lines = [header]
        else:
            raise ValueError(f"Cannot append incompatible output schema to {filepath}")
    else:
        lines = [header]

    lines.append(new_line)

    with open(filepath, "w") as f:
        f.writelines(lines)