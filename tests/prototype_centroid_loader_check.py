"""Check of the centroid-file reader with a centroid lattice (file_io.centroids.load_centroids and the
process-wide value in common.centroid_lattice): what must be read, read exactly; what must refuse, refuses by
name.  Host only, no device."""
import os
import sys
import tempfile
import numpy as np
import common.centroid_lattice as cl
from file_io.centroids import load_centroids

BOX = (6, 6, 6)
tmp = tempfile.mkdtemp(prefix="centroid_loader_check_", dir=os.environ.get("LORRAX_CHECK_TMP") or None)


def write(name, rows, lattice=None, decimals=12):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as f:
        if lattice is not None:
            f.write("# centroid lattice: %d %d %d\n" % tuple(lattice))
        den = np.asarray(lattice if lattice is not None else BOX, float)
        for r in np.asarray(rows):
            f.write(" ".join(f"{v:.{decimals}f}" for v in r / den) + "\n")
    return path


def fresh():
    cl._LATTICE = None
    cl._BOX_TABLE = None


def refuses(gate, fn):
    try:
        fn()
    except ValueError as err:
        text = str(err)
        assert gate in text, f"wrong refusal: {text}"
        for part in ("got:", "want:", "why:", "fix:"):
            assert part in text, f"refusal lacks {part!r}: {text}"
        return
    raise AssertionError(f"no refusal ({gate})")


rng = np.random.default_rng(7)
box_rows = np.column_stack([rng.integers(0, n, 11) for n in BOX])

# 1. a box table alone: rows are the box cells
fresh()
_, idx, n = load_centroids(write("box.txt", box_rows), BOX)
assert n == 11 and np.array_equal(idx, box_rows)

# 2. a lattice table: rows are the lattice rows, for a coarse and a very fine lattice, 12 decimals
for lattice in ((9, 9, 9), (483840,) * 3, (2 ** 21 - 1,) * 3):
    fresh()
    rows = np.column_stack([rng.integers(0, m, 13) for m in lattice])
    rows[0], rows[1] = 0, np.asarray(lattice) - 1
    _, idx, _ = load_centroids(write("lat.txt", rows, lattice), BOX)
    assert np.array_equal(idx, rows), lattice
    assert cl.centroid_lattice(BOX) == tuple(lattice) and cl.off_fft_grid(BOX)

# 3. lattice table, then a box table: read on the lattice when the lattice is a multiple of the box ...
fresh()
load_centroids(write("lat12.txt", np.column_stack([rng.integers(0, 12, 5)] * 3), (12, 12, 12)), BOX)
_, idx, _ = load_centroids(write("box.txt", box_rows), BOX)
assert np.array_equal(idx, 2 * box_rows)
# ... and refused when it is not (the box points are not lattice points)
fresh()
load_centroids(write("lat9.txt", np.column_stack([rng.integers(0, 9, 5)] * 3), (9, 9, 9)), BOX)
refuses("GATE centroid_lattice_single", lambda: load_centroids(write("box.txt", box_rows), BOX))

# 4. box table, then a lattice table: the earlier rows would be re-read on the lattice
fresh()
load_centroids(write("box.txt", box_rows), BOX)
refuses("GATE centroid_lattice_single",
        lambda: load_centroids(write("lat9.txt", np.column_stack([rng.integers(0, 9, 5)] * 3), (9, 9, 9)), BOX))
# the same box declared as the lattice is not a second lattice
fresh()
load_centroids(write("box.txt", box_rows), BOX)
_, idx, _ = load_centroids(write("lat6.txt", box_rows, BOX), BOX)
assert np.array_equal(idx, box_rows)

# 5. two different lattices
fresh()
load_centroids(write("lat9.txt", np.column_stack([rng.integers(0, 9, 5)] * 3), (9, 9, 9)), BOX)
refuses("GATE centroid_lattice_single",
        lambda: load_centroids(write("lat12.txt", np.column_stack([rng.integers(0, 12, 5)] * 3), (12, 12, 12)), BOX))

# 6. a table that declares a lattice its coordinates are not on (a box table with a pasted header)
fresh()
path = write("bad.txt", box_rows, None)
with open(path, "r", encoding="utf-8") as f:
    body = f.read()
with open(path, "w", encoding="utf-8") as f:
    f.write("# centroid lattice: 7 7 7\n" + body)
refuses("GATE centroid_lattice_rows", lambda: load_centroids(path, BOX))
# six decimals on a fine lattice: 0.24 of a step away, also refused (the selector writes 12)
fresh()
rows = np.column_stack([rng.integers(1, 483840, 9) for _ in range(3)])
refuses("GATE centroid_lattice_rows",
        lambda: load_centroids(write("short.txt", rows, (483840,) * 3, decimals=6), BOX))

# 6b. header spellings: read, or refused by name; never a silent fall back to the box
rows9 = np.column_stack([rng.integers(0, 9, 5) for _ in range(3)])
for head in ("# Centroid Lattice: 9 9 9\n", "\n# centroid lattice: 9 9 9\n", "# centroid lattice: 9 × 9 × 9\n",
             "# selected by hand\n# centroid lattice: (9, 9, 9)\n", "# centroid lattice:\t9x9x9\n"):
    fresh()
    path = os.path.join(tmp, "head.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(" ".join(f"{v:.12f}" for v in r / 9.0) for r in rows9) + "\n")
    _, idx, _ = load_centroids(path, BOX)
    assert np.array_equal(idx, rows9) and cl.centroid_lattice(BOX) == (9, 9, 9), head
for head in ("# centroid lattice: 9 9\n", "# centroid lattice 9 9 9\n", "# centroid lattice: nine\n"):
    fresh()
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "0.0 0.0 0.0\n")
    refuses("GATE centroid_lattice_header", lambda: load_centroids(path, BOX))
# the FFT box named as the lattice declares nothing (a later run on another box is not held to it)
fresh()
load_centroids(write("lat6.txt", box_rows, BOX), BOX)
assert cl.declared_lattice() is None
# a six-decimal box table under a fine lattice that is a multiple of the box: exact rows through the cells
fresh()
fine = (1935360,) * 3
load_centroids(write("fine.txt", np.column_stack([rng.integers(0, fine[0], 5) for _ in range(3)]), fine), BOX)
_, idx, _ = load_centroids(write("box6.txt", box_rows, None, decimals=6), BOX)
assert np.array_equal(idx, box_rows * (fine[0] // BOX[0]))
# the extent cap keeps the cell count below 2^63
fresh()
try:
    cl.set_centroid_lattice((2 ** 21,) * 3)
except ValueError:
    pass
else:
    raise AssertionError("an extent of 2^21 was accepted")

# 7. the int32 range of the phase residue
cl.check_residue_range((60, 60, 60), (483840,) * 3, "check")
cl.check_residue_range((2000, 60, 60), (2 ** 21,) * 3, "check")
refuses("GATE centroid_lattice_int32", lambda: cl.check_residue_range((2048, 60, 60), (2 ** 21,) * 3, "check"))

# 8. the consumers that are not ported refuse by name
fresh()
cl.refuse_unless_fft_box(BOX, "check")
cl.set_centroid_lattice((9, 9, 9))
refuses("GATE centroid_lattice_unported", lambda: cl.refuse_unless_fft_box(BOX, "check"))
fresh()
for name in os.listdir(tmp):
    os.remove(os.path.join(tmp, name))
os.rmdir(tmp)
print("CENTROID_LOADER PASS")
