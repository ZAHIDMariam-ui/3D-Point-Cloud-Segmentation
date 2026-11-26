"""
3D point cloud segmentation: one sphere + several planes (RANSAC).

Pipeline that I follow to solve the problem:
  1. estimate noise / point spacing from the data itself (no absolute units)
  2. extract planes with RANSAC on a subsampled working copy
  3. look for the sphere in the points the planes did not explain
  4. grow the sphere and the planes over the full cloud with region growing
  5. give every remaining point to the nearest model and save a coloured PLY
"""

import sys
import math
import colorsys
import numpy as np

rng = np.random.default_rng(0)          # fixed seed to get reproducible results

# Parameters. Everything is relative to the scene, so no units are needed.
MAX_WORK_POINTS = 60000      # RANSAC runs on at most this many points
MIN_PLANE_FRACTION = 0.04    # a plane must hold at least 4 % of the working points
MAX_PLANES = 20              # upper limit of planes in the first pass
EXTRA_PLANE_FRACTION = 0.01  # minimum size of the small planes (2nd pass)
MAX_EXTRA_PLANES = 3         # how many small planes the 2nd pass may add
FRINGE_TOL = 6.0             # tolerance (x sigma) for borders / warped corners
CLEANUP_REACH = 12           # leftovers join a model only within N voxels
FRINGE_ROUNDS = 6            # how many voxels the fringe may grow
PLANE_MERGE_ANGLE = 20.0     # merge planes if angle is smaller than this
MERGE_RES = 3.0              # and if their union is still flat (in sigmas)
SPHERE_MIN_R = 0.02          # smallest radius, fraction of scene diagonal
SPHERE_MAX_R = 0.35          # largest radius, fraction of longest scene side
NORMAL_TOL_DEG = 35.0        # max angle between point normal and the model
COS_N = math.cos(math.radians(NORMAL_TOL_DEG))   # same angle, as a cosine
LABEL_TOL = 2.5              # final labelling tolerance = LABEL_TOL * sigma
CONFIDENCE = 0.99            # RANSAC success probability


# 1. File input / output

# (PCD type letter, byte size) converted to numpy dtype code
_PCD_DTYPES = {
    ("F", 4): "f4", ("F", 8): "f8",
    ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4", ("U", 8): "u8",
    ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4", ("I", 8): "i8",
}


def read_pcd(path):
    """Read an ASCII or binary PCD file, return an (N, 3) float64 array.
    A PCD file = a text header (describes the file) + the data (the dots)."""
    # The header is plain text and ends with the DATA line
    header = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Invalid PCD file: DATA line not found.")
            parts = line.decode("ascii", "ignore").strip().split()
            if not parts or parts[0].startswith("#"):    # skip empty / comment lines
                continue
            header[parts[0].upper()] = parts[1:]         # e.g. "FIELDS" -> [x, y, z]
            if parts[0].upper() == "DATA":               # header is over
                break
        body = f.read()                                  # everything after = the dots

    # We need the x, y and z fields, other fields (color, ...) are ignored
    fields = header.get("FIELDS")
    if not fields or not all(c in fields for c in "xyz"):
        raise ValueError("PCD file must contain x, y and z fields.")

    # How each field is stored (default: one 4-byte float per field)
    n_fields = len(fields)
    sizes = [int(s) for s in header.get("SIZE", ["4"] * n_fields)]
    types = header.get("TYPE", ["F"] * n_fields)
    counts = [int(c) for c in header.get("COUNT", ["1"] * n_fields)]
    data_type = header["DATA"][0].lower()

    if data_type == "ascii":
        # Numbers written as text: split everything and reshape into a table
        total = sum(counts)
        values = np.array(body.decode("ascii", "ignore").split(),
                          dtype=np.float64)
        if values.size % total:
            raise ValueError("Corrupted ASCII PCD data.")
        table = values.reshape(-1, total)
        # column where each field starts (a field can span several columns)
        first_col = np.concatenate(([0], np.cumsum(counts)[:-1]))
        cols = [int(first_col[fields.index(c)]) for c in "xyz"]
        points = table[:, cols]                          # keep only x, y, z

    elif data_type == "binary":
        # Numbers stored as raw bytes: describe one record (one dot) with a
        # structured dtype, then read all the records at once
        dtype_list = []
        for i, name in enumerate(fields):
            code = _PCD_DTYPES[(types[i], sizes[i])]
            entry = (f"{name}_{i}", "<" + code)
            dtype_list.append(entry if counts[i] == 1
                              else entry + (counts[i],))
        dtype = np.dtype(dtype_list)
        n = len(body) // dtype.itemsize                  # number of dots
        table = np.frombuffer(body, dtype=dtype, count=n)
        points = np.column_stack([
            table[f"{c}_{fields.index(c)}"].reshape(n, -1)[:, 0]
            for c in "xyz"
        ]).astype(np.float64)
    else:
        raise ValueError(f"Unsupported PCD DATA type: {data_type}")

    points = points[np.all(np.isfinite(points), axis=1)]     # drop NaN / inf
    if len(points) < 10:
        raise ValueError("The point cloud contains too few valid points.")
    return points


def write_ply(path, points, colors):
    """Save the points and their RGB colours as an ASCII PLY file
    (a simple format that 3D viewers like MeshLab or CloudCompare can open)."""
    # The header tells the viewer what each column of the file means
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "w") as f:
        f.write(header)
        # one line per dot: x y z r g b
        np.savetxt(f, np.hstack([points, colors.astype(np.float64)]),
                   fmt="%.6f %.6f %.6f %d %d %d")


def distinct_color(i):
    """Colour for plane number i. Stepping the hue by the golden ratio keeps
    neighbouring indices far apart on the colour wheel, so two planes never
    get two similar colours."""
    r, g, b = colorsys.hsv_to_rgb((i * 0.61803398875) % 1.0, 0.85, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


# 2. Automatic scale estimation

def estimate_noise_and_spacing(points, n_queries=300, k=20, max_ref=20000):
    """
    Estimate the sensor noise and the typical point spacing.
    For a few random points we take their k nearest neighbours:
      - noise   = std. deviation across the local best-fit plane
                  (square root of the smallest covariance eigenvalue)
      - spacing = distance to the closest neighbour
    The medians over all queries are returned.

    Why: the program has no hand-typed distances. It measures how blurry
    (noise) and how dense (spacing) the scan is, and adapts to it.
    """
    # Pool of dots to search neighbours in (at most max_ref, for speed)
    ref = points if len(points) <= max_ref else points[rng.choice(len(points), max_ref, replace=False)]
    # 300 random dots to check. They come from the pool, so each one is
    # inside the pool (needed for the spacing trick below).
    queries = ref[rng.choice(len(ref), min(n_queries, len(ref)),
                             replace=False)]
    k = min(k, len(ref))

    noise, spacing = [], []
    for q in queries:
        # distance (squared) from this dot to every dot of the pool
        d2 = np.einsum("ij,ij->i", ref - q, ref - q)
        # indices of the k closest dots = its neighbours
        nn = np.argpartition(d2, k - 1)[:k]
        nb = ref[nn]
        # The neighbours form a thin pancake of dots on the surface.
        # The covariance matrix says how spread out they are in each
        # direction; the smallest spread is the thickness of the pancake.
        cov = np.cov((nb - nb.mean(axis=0)).T)
        noise.append(math.sqrt(max(np.linalg.eigvalsh(cov)[0], 0.0)))
        # sorted distances: [0] is the dot itself (0), [1] is the closest other dot
        spacing.append(math.sqrt(np.sort(d2[nn])[1]))
    # median, not mean: a few strange dots (corners, edges) can't spoil it
    return float(np.median(noise)), float(np.median(spacing))


# 3. Voxel grid utilities

class VoxelSpace:
    """
    Maps points to integer voxel keys. A 3D cell (x, y, z) is flattened to
    x + y*span + z*span^2, so a neighbouring voxel is just key + offset.

    Idea: cut space into small cubes (voxels) and give each cube ONE number.
    Then "who is next to me?" is just an addition, no searching needed.
    """

    def __init__(self, origin, extent, cell):
        self.origin = origin      # corner of the scene where the grid starts
        self.cell = cell          # side length of one cube
        self.span = int(extent / cell) + 5       # cubes per side (+5 = safety margin)
        s = self.span
        # key offsets of the 27 voxels of a 3x3x3 block (incl. the centre)
        # e.g. the cube next to me in x is key+1, in y is key+span, in z is key+span^2
        self.offsets = np.array([dx + dy * s + dz * s * s
                                 for dx in (-1, 0, 1)
                                 for dy in (-1, 0, 1)
                                 for dz in (-1, 0, 1)], dtype=np.int64)

    def keys(self, points):
        """Return the cube number of every point."""
        # which cube is the point in? (divide by the cube size, round down)
        # +1 keeps the numbers positive even for the neighbour before the first cube
        c = np.floor((points - self.origin) / self.cell).astype(np.int64) + 1
        s = self.span
        return c[:, 0] + c[:, 1] * s + c[:, 2] * s * s


def label_regions(points, space):
    """
    Connected components of a point set (voxels touching by face, edge or
    corner are connected). Returns the region label of every point and the
    number of points in each region.

    Idea: split the points into separate "islands" regions. Two points are on the
    same island if you can walk from one to the other through touching cubes.
    """
    keys = space.keys(points)
    # uniq    : the list of cubes that actually contain dots (empty cubes are ignored)
    # inverse : for each dot, which entry of uniq its cube is (to go back from cubes to dots)
    # counts  : how many dots are in each of those cubes
    uniq, inverse, counts = np.unique(keys, return_inverse=True,
                                      return_counts=True)
    inverse = inverse.ravel()
    # cube key to position in uniq 
    lookup = {int(k): i for i, k in enumerate(uniq)}
    # the 26 neighbours (offset 0 would be the cube itself, so it is removed)
    offsets = [int(o) for o in space.offsets if o != 0]

    # spread one colour (label) from cube to touching cube.
    # Every group painted with the same colour is one island.
    labels = np.full(len(uniq), -1, dtype=np.int64)      # -1 = not painted yet
    sizes, current = [], 0
    for start in range(len(uniq)):
        if labels[start] != -1:                          # already painted, skip
            continue
        labels[start] = current                          # new island starts here
        stack, size = [start], 0                         # to-do list of cubes to check
        while stack:
            i = stack.pop()
            size += counts[i]                            # count the dots of this cube
            key = int(uniq[i])
            for o in offsets:
                j = lookup.get(key + o)                  # neighbour cube (None if empty)
                if j is not None and labels[j] == -1:
                    labels[j] = current                  # paint it with the same colour
                    stack.append(j)                      # and check its neighbours later
        sizes.append(size)                               # island finished
        current += 1
    # labels belong to cubes; give every dot the label of its cube
    return labels[inverse], np.array(sizes)


def largest_region(points, mask, space):
    """Keep only the biggest connected group of the points selected by mask.
    Used to throw away scattered dots far from the main piece of a shape."""
    idx = np.flatnonzero(mask)                           # list of selected dots
    if idx.size == 0:
        return mask
    labels, sizes = label_regions(points[idx], space)    # split them into islands
    keep = np.zeros(len(points), dtype=bool)
    # keep only the dots of the biggest island
    keep[idx[labels == int(np.argmax(sizes))]] = True
    return keep


def near_region(points, region_points, space):
    """True for points inside, or right next to, the voxels of region_points.
    Used to pick starting dots that are close to a shape found by RANSAC."""
    # cubes occupied by the region
    k = np.unique(space.keys(region_points))
    # make the zone one layer fatter: add the 26 neighbour cubes of each cube
    dilated = np.unique((k[:, None] + space.offsets[None, :]).ravel())
    # a dot is "near" if its cube is in the fatter zone
    return np.isin(space.keys(points), dilated)


def grow_region(keys, seed, candidates, space, max_rounds=300):
    """
    Region growing on the voxel grid. Starting from `seed`, every round adds
    the candidate points that sit in a voxel next to the current region,
    until nothing more can be added. It fills holes and reaches the whole
    connected surface, not just the part RANSAC voted for.

    Idea: like paint spreading on a wall. It can only spread through
    "candidates" (dots allowed to join), so it can't jump to another surface.
    """
    member = seed & candidates                           # current region
    frontier = np.unique(keys[member])                   # cubes whose neighbours we check
    for _ in range(max_rounds):
        if frontier.size == 0:
            break
        # zone reached in this round: frontier cubes + their 26 neighbours
        dilated = np.unique((frontier[:, None] + space.offsets[None, :]).ravel())
        # new dots: allowed to join, not already inside, and in the reached zone
        new = candidates & ~member & np.isin(keys, dilated)
        if not new.any():                                # nothing new, finished
            break
        member |= new
        frontier = np.unique(keys[new])                  # next round starts from the new cubes only
    return member


def reach_mask(keys, member, space, rounds):
    """Points whose voxel is at most `rounds` voxels away from the members.
    Used as a distance limit: far away dots can't join a shape."""
    frontier = np.unique(keys[member])
    for _ in range(rounds):
        # each round makes the zone one cube layer fatter
        frontier = np.unique(
            (frontier[:, None] + space.offsets[None, :]).ravel())
    return np.isin(keys, frontier)


class LocalSampler:
    """Quick neighbour lookup (3x3x3 voxels), used to draw RANSAC samples
    from points that are close to each other.
"""

    def __init__(self, points, cell):
        self.space = VoxelSpace(points.min(axis=0),
                                float(np.ptp(points, axis=0).max()), cell)
        keys = self.space.keys(points)
        # sort the points by voxel so each voxel is one contiguous slice
        self.order = np.argsort(keys, kind="stable")
        uniq, starts = np.unique(keys[self.order], return_index=True)
        ends = np.append(starts[1:], len(self.order))
        # table: cube key to (start, end) of its dots inside self.order
        self.table = {int(k): (int(s), int(e))
                      for k, s, e in zip(uniq, starts, ends)}
        self.keys = keys

    def neighbours(self, index):
        """Indices of all points in the voxels around point `index`
        (its own cube + the 26 cubes around it; the point itself is included)."""
        chunks = []
        base = int(self.keys[index])                     # cube of this point
        for o in self.space.offsets:
            span = self.table.get(base + int(o))         # neighbour cube (None if empty)
            if span is not None:
                chunks.append(self.order[span[0]:span[1]])
        return np.concatenate(chunks)


# 4. Surface normals

def estimate_normals(points, cell):
    """
    Find the direction each surface faces (the normal), for every point.
    Space is cut into small cubes. For each cube, the points inside it and
    in the 26 cubes around it are looked at together. They form a thin flat
    patch, and the direction in which the patch is thinnest is the normal.
    Returns (normals, valid_mask). valid_mask is False where the patch had
    too few points to trust the normal.
    """
    # Move the scene to start at (0, 0, 0): keeps the numbers small and exact
    shifted = points - points.min(axis=0)
    space = VoxelSpace(np.zeros(3), float(np.ptp(points, axis=0).max()), cell)
    keys = space.keys(shifted)
    # uniq: occupied cubes, inv: which cube each dot is in, m: number of cubes
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    m = len(uniq)

    # Step 1: collect numbers per cube. They can simply be ADDED across
    # cubes later, which is why no per-dot neighbour search is needed.
    cnt = np.bincount(inv, minlength=m).astype(np.float64)     # dots per cube
    sums = np.column_stack([np.bincount(inv, shifted[:, a], m)  # sum of x, y, z per cube
                            for a in range(3)])
    outer = np.zeros((m, 3, 3))                                 # sums of x*x, x*y, ... per cube
    for a in range(3):
        for b in range(a, 3):
            outer[:, a, b] = outer[:, b, a] = np.bincount(
                inv, shifted[:, a] * shifted[:, b], m)

    # Step 2: add up the 27 cubes around each cube (missing ones count as empty)
    nk = uniq[:, None] + space.offsets[None, :]               # (m, 27) neighbour keys
    pos = np.clip(np.searchsorted(uniq, nk), 0, m - 1)        # where each key would be in uniq
    ok = uniq[pos] == nk                                      # does that cube really exist?
    c_n = (cnt[pos] * ok).sum(axis=1)                         # dots in the 3x3x3 block
    s_n = (sums[pos] * ok[..., None]).sum(axis=1)
    o_n = (outer[pos] * ok[..., None, None]).sum(axis=1)

    # Step 3: how are the dots of the block spread? (covariance matrix)
    good = c_n >= 8                                  # enough points for a normal
    c_safe = np.maximum(c_n, 1.0)                    # avoid dividing by zero
    mean = s_n / c_safe[:, None]                     # average position of the block
    cov = o_n / c_safe[:, None, None] - mean[:, :, None] * mean[:, None, :]
    cov[~good] = np.eye(3)                           # dummy, masked out later
    # Step 4: the direction with the smallest spread is the thin direction
    # of the pancake = the normal
    vecs = np.linalg.eigh(cov)[1][:, :, 0]           # smallest eigenvector
    # give every dot the normal (and the "reliable" flag) of its cube
    return vecs[inv], good[inv]


def estimate_normals_multiscale(points, cell):
    """
    Compute the surface direction (normal) of every point.
    First try with small cubes. Where a cube has too few points, try again
    with cubes 3 times bigger, which collect more points.
    If a point still has no reliable normal, it is marked NaN ("unknown"):
    the plane and sphere checks then ignore its direction and only look at
    its distance.
    """
    # Fine scale: normal computed with the normal cube size.
    # Coarse scale: normal computed with cubes 3x bigger, which collect more dots.
    n_fine, ok_fine = estimate_normals(points, cell)
    n_coarse, ok_coarse = estimate_normals(points, 3.0 * cell)
    # use the fine normal where it is reliable, otherwise the coarse one
    normals = np.where(ok_fine[:, None], n_fine, n_coarse)
    # neither scale worked: (NaN)
    normals[~(ok_fine | ok_coarse)] = np.nan
    return normals


def normal_agrees(dots):
    """
    True if the point faces the same way as the shape (within 35 degrees).
    Unknown directions (NaN) also give True, so those points are not
    rejected. That's why it's written as "not (<=)" instead of ">".

    `dots` = dot product between the point's normal and the shape's normal
    (1 = same direction, 0 = perpendicular). The sign is ignored (abs),
    because "up" and "down" are the same surface.
    """
    return ~(np.abs(dots) <= COS_N)


# 5. RANSAC: planes

def iteration_number(confidence, sample_size, inliers, n):
    """How many RANSAC iterations are needed to hit an all-inlier sample
    with the given confidence.
    Idea: the more points already fit the best shape, the more likely a
    random sample is good, so fewer tries are needed."""
    if inliers == 0:
        return float("inf")
    # chance that ALL points of one random sample are inliers
    probability = (inliers / float(n)) ** sample_size
    if probability >= 1.0:
        return 1
    bottom = math.log(1.0 - probability)
    if bottom == 0:
        return float("inf")
    return math.ceil(math.log(1.0 - confidence) / bottom)


def plane_from_three_points(p1, p2, p3):
    """Plane (a, b, c, d) with unit normal through 3 points, or None if the
    points are collinear. (a, b, c) is the normal, d is the position."""
    # gives the arrow that sticks out of that sheet (the normal)
    normal = np.cross(p2 - p1, p3 - p1)
    length = np.linalg.norm(normal)
    if length < 1e-12:                                   # 3 dots in a line: no plane
        return None
    normal /= length                                     # make the arrow length 1
    return np.append(normal, -normal @ p1)


def refit_plane(points):
    """Least-squares plane through many points (SVD).
    More accurate than 3 lucky points: uses all of them.
    The thin direction of the dots is the normal."""
    centre = points.mean(axis=0)
    normal = np.linalg.svd(points - centre, full_matrices=False)[2][2]
    return np.append(normal, -normal @ centre)


def plane_distances(points, plane):
    """Distance of every point to the plane."""
    return np.abs(points @ plane[:3] + plane[3])


def plane_mask(points, normals, plane, sigma):
    """Inliers: close to the plane AND with a normal parallel to its normal."""
    return ((plane_distances(points, plane) < sigma)
            & normal_agrees(normals @ plane[:3]))


def ransac_plane(points, normals, sigma, max_iterations=3000):
    """
    Find the single best plane. Every second sample is LOCAL (a random point
    plus 2 of its neighbours), which finds small or sparse planes far more
    often than random triples. A candidate whose normal disagrees with the
    normal of its own seed point is dropped before being scored.
    """
    n = len(points)
    if n < 3:
        return None
    extent = float(np.ptp(points, axis=0).max())
    # three neighbour lookups with different cube sizes (small, medium, big)
    samplers = [LocalSampler(points, f * extent) for f in (0.08, 0.16, 0.32)]

    best, best_count = None, 0
    iteration, limit = 0, max_iterations
    while iteration < limit:
        iteration += 1
        if iteration % 2:                                    # local sample
            seed = int(rng.integers(n))                      # random dot
            near = samplers[(iteration // 2) % 3].neighbours(seed)
            near = near[near != seed]                        # and 2 of its neighbours
            if len(near) < 2:
                continue
            idx = np.concatenate(([seed], rng.choice(near, 2, replace=False)))
        else:                                                # global sample
            idx = rng.choice(n, 3, replace=False)            # 3 random dots anywhere
        plane = plane_from_three_points(*points[idx])        # sheet through the 3 dots
        if plane is None:
            continue
        # quick rejection: if the first dot's normal does not match the sheet,
        # the guess is bad, so skip the expensive counting
        if not normal_agrees(normals[idx[0]] @ plane[:3]):
            continue
        # count the dots that fit this sheet
        count = np.count_nonzero(plane_mask(points, normals, plane, sigma))
        if count > best_count:                               # best guess so far
            best, best_count = plane, count
            # shrink the iteration limit now that we know the inlier ratio
            needed = iteration_number(CONFIDENCE, 3, count, n)
            if np.isfinite(needed):
                limit = min(limit, max(iteration, needed))
    return best


def plane_is_solid(points, ratio=0.12):
    """Reject thin slivers (like object edges). A real planar patch has
    extent in BOTH in-plane directions, so the two largest singular values
    must be comparable."""
    if len(points) < 10:
        return False
    if len(points) > 3000:                               # subsample for speed
        points = points[rng.choice(len(points), 3000, replace=False)]
    # sv[0] = spread in the widest direction, sv[1] = in the second widest
    sv = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return sv[1] >= ratio * sv[0]


def extract_planes(points, normals, sigma, min_inliers, space):
    """
    Sequential RANSAC: find the largest plane, refine it, keep its biggest
    connected patch, remove those points and repeat.
    Returns a list of (plane, indices into `points`).
    """
    remaining_idx = np.arange(len(points))               # dots not explained yet
    found, failures = [], 0

    # stop when too few dots remain, enough planes were found, or 5 failures
    while (len(remaining_idx) >= min_inliers and len(found) < MAX_PLANES
           and failures < 5):
        rem = points[remaining_idx]
        rem_n = normals[remaining_idx]
        plane = ransac_plane(rem, rem_n, sigma)          # best guess among the rest
        if plane is None:
            break

        # refit on all inliers a few times so the plane settles
        for _ in range(3):
            mask = plane_mask(rem, rem_n, plane, sigma)
            if np.count_nonzero(mask) < 3:
                break
            plane = refit_plane(rem[mask])
        mask = plane_mask(rem, rem_n, plane, sigma)
        mask = largest_region(rem, mask, space)       # drop scattered points

        if np.count_nonzero(mask) < min_inliers:      # too small to be a real plane
            failures += 1
            continue

        # final refit on the clean patch, then keep its biggest piece again
        plane = refit_plane(rem[mask])
        mask = largest_region(rem, plane_mask(rem, rem_n, plane, sigma), space)

        if plane_is_solid(rem[mask]):                 # a wide patch, not a thin strip
            found.append((plane, remaining_idx[mask]))
            failures = 0
        remaining_idx = remaining_idx[~mask]          # slivers are discarded

    return merge_planes(found, points, sigma)


def union_is_flat(pts, sigma):
    """Fit one plane to pts and check that they all lie close to it.
    Returns (is_flat, plane).
    Used to test: are two planes really the same wall cut in two?"""
    if len(pts) > 6000:                               # subsample for speed
        pts = pts[rng.choice(len(pts), 6000, replace=False)]
    plane = refit_plane(pts)                          # one plane through everything
    res = plane_distances(pts, plane)                 # how far is each dot from it
    # flat if 75 % of the dots are within 3 sigma and 90 % within 4.5 sigma
    # (percentiles, so a few bad dots can't ruin the test)
    flat = (np.percentile(res, 75) < MERGE_RES * sigma
            and np.percentile(res, 90) < 1.5 * MERGE_RES * sigma)
    return flat, plane


def merge_planes(planes, points, sigma):
    """
    Merge planes with a similar orientation when their union is still a
    single flat surface, so a wall split in two pieces does not end up with
    two colours. Repeats until no pair can be merged.
    """
    cos_t = math.cos(math.radians(PLANE_MERGE_ANGLE))
    planes = list(planes)
    changed = True
    while changed:
        changed = False
        for a in range(len(planes)):
            for b in range(a + 1, len(planes)):          # every pair of planes
                (pa, ia), (pb, ib) = planes[a], planes[b]
                # arrows more than 20 degrees apart: different walls, skip
                if abs(pa[:3] @ pb[:3]) < cos_t:
                    continue
                idx = np.concatenate([ia, ib])           # dots of both planes together
                flat, plane = union_is_flat(points[idx], sigma)
                if flat:                                 # same wall: merge b into a
                    planes[a] = (plane, idx)
                    del planes[b]
                    changed = True
                    break
            if changed:                                  # list changed: start over
                break
    return planes


def merge_members(points, planes, members, sigma):
    """Same merge as above, but on the planes already grown over the full
    cloud (modifies `planes` and `members` in place).
    `members[i]` = True/False list: which dots belong to plane i."""
    cos_t = math.cos(math.radians(PLANE_MERGE_ANGLE))
    changed = True
    while changed and len(planes) > 1:
        changed = False
        for a in range(len(planes)):
            for b in range(a + 1, len(planes)):
                if abs(planes[a][0][:3] @ planes[b][0][:3]) < cos_t:
                    continue
                union = members[a] | members[b]          # dots of both planes
                flat, plane = union_is_flat(points[union], sigma)
                if flat:
                    planes[a] = (plane, planes[a][1])
                    members[a] = union
                    del planes[b], members[b]
                    changed = True
                    break
            if changed:
                break


# 6. RANSAC: sphere

def fit_sphere_four_points(points):
    """Exact sphere through 4 points, or None if they are degenerate.
    Subtracting the sphere equation of p0 from the other three gives a
    linear system for the centre. (4 points define exactly one sphere.)"""
    p0 = points[0]
    A = 2.0 * (points[1:] - p0)
    b = np.sum(points[1:] ** 2, axis=1) - np.sum(p0 ** 2)
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[-1] < 1e-6 * sv[0]:                    # coplanar points: no sphere
        return None
    try:
        center = np.linalg.solve(A, b)           # solve for the centre
    except np.linalg.LinAlgError:
        return None
    radius = np.linalg.norm(p0 - center)         # radius = distance centre to a point
    if not np.isfinite(radius) or radius <= 0:
        return None
    return center, radius


def fit_sphere_least_squares(points):
    """Best-fit sphere through many points: a fast algebraic fit followed by
    a few Gauss-Newton steps on the true point-to-surface distance."""
    shift = points.mean(axis=0)              # centre the data for stability
    p = points - shift
    # first guess: a fast formula (linear least squares)
    A = np.column_stack([2.0 * p, np.ones(len(p))])
    b = np.sum(p ** 2, axis=1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0] #the solution that makes the equations fit as well as possible
    center = sol[:3]
    r2 = sol[3] + center @ center
    if not np.isfinite(r2) or r2 <= 0:
        return None
    radius = math.sqrt(r2)

    # The algebraic fit is biased towards small radius on a partial cap,
    # so polish it with the geometric error.
    # Each step moves the centre / radius a little to reduce the real
    # distance between the dots and the sphere surface.
    c, r = center.copy(), radius
    for _ in range(15):
        diff = p - c
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-12) #distance from the center to every point
        jac = np.column_stack([-diff / dist[:, None], -np.ones(len(p))]) #how changing the center and radius affects the distance between the points and the sphere
        step = np.linalg.lstsq(jac, -(dist - r), rcond=None)[0]
        c, r = c + step[:3], r + step[3] #we updatw
        if np.linalg.norm(step) < 1e-9 * max(r, 1e-9):   # step is tiny: done
            break
    if np.all(np.isfinite(c)) and np.isfinite(r) and r > 0:
        center, radius = c, r
    return center + shift, radius                # undo the centring


def sphere_distances(points, center, radius):
    """Distance of every point to the sphere surface."""
    return np.abs(np.linalg.norm(points - center, axis=1) - radius)


def sphere_mask(points, normals, center, radius, sigma):
    """Inliers: on the surface AND with the normal pointing along the radius."""
    diff = points - center
    r = np.maximum(np.linalg.norm(diff, axis=1), 1e-12)   # distance to the centre
    # direction centre to a point = what the normal should look like on a sphere
    radial = np.einsum("ij,ij->i", normals, diff) / r
    return (np.abs(r - radius) < sigma) & normal_agrees(radial)


def refine_sphere(points, normals, sphere, sigma, r_min, r_max, iterations=6):
    """Refit the sphere on its inliers until the inlier set stops changing."""
    center, radius = sphere
    mask = sphere_mask(points, normals, center, radius, sigma)
    for _ in range(iterations):
        if np.count_nonzero(mask) < 4:                   # too few dots to fit
            break
        model = fit_sphere_least_squares(points[mask])   # refit on the inliers
        if model is None or not (r_min <= model[1] <= r_max):
            break
        center, radius = model
        new_mask = sphere_mask(points, normals, center, radius, sigma)
        if np.array_equal(new_mask, mask):               # nothing changed: stable
            break
        mask = new_mask
    return (center, radius), mask


def is_curved(points, sigma):
    """
    A real sphere patch bulges away from its best-fit plane. A huge, almost
    flat "sphere" fitted onto a wall does not (its depth range is about
    sigma), so it is rejected here.
    """
    if len(points) < 10:
        return False
    if len(points) > 3000:                               # subsample for speed
        points = points[rng.choice(len(points), 3000, replace=False)]
    plane = refit_plane(points)     #Find the flat plane that best represents the points
    signed = points @ plane[:3] + plane[3]               # height above / below the plane
    lo, hi = np.percentile(signed, [2, 98])              # ignore the 2 % extremes
    return (hi - lo) > 4.0 * sigma                       # far enough away from the plane, so considered curved


def ransac_sphere(points, normals, sigma, cell_sizes, max_iterations=5000,
                  r_min=None, r_max=None):
    """
    Returns ((center, radius), inlier_mask), or (None, None) if nothing is
    found. Each sample is 1 random point plus 3 of its neighbours: a sphere
    covers only a small part of the cloud, so 4 purely random points would
    almost never land on it.
    """
    n = len(points)
    if n < 4:
        return None, None
    diagonal = np.linalg.norm(np.ptp(points, axis=0)) #diagonal size of the entire point cloud
    # allowed radius range (relative to the scene size)
    if r_min is None:
        r_min = SPHERE_MIN_R * diagonal
    if r_max is None:
        r_max = SPHERE_MAX_R * float(np.ptp(points, axis=0).max())

    samplers = [LocalSampler(points, c) for c in cell_sizes]
    best, best_count = None, 0
    iteration, limit = 0, max_iterations

    while iteration < limit:
        iteration += 1
        sampler = samplers[iteration % len(samplers)]    # rotate the cube sizes
        seed = int(rng.integers(n))                      # random dot
        near = sampler.neighbours(seed)
        near = near[near != seed]                        # and 3 of its neighbours
        if len(near) < 3:
            continue
        sample = points[np.concatenate(([seed],
                                        rng.choice(near, 3, replace=False)))]
        model = fit_sphere_four_points(sample)           # sphere through the 4 dots
        if model is None or not (r_min <= model[1] <= r_max):
            continue                                     # bad or wrong-size sphere

        # count the dots that fit this sphere
        count = np.count_nonzero(sphere_mask(points, normals, *model, sigma))
        if count > 0.5 * best_count:           # promising: optimise locally
            model, mask = refine_sphere(points, normals, model, sigma,
                                        r_min, r_max)
            count = np.count_nonzero(mask)
        if count > best_count:
            mask = sphere_mask(points, normals, *model, sigma)
            if not is_curved(points[mask], sigma):
                continue                        # flat patch, not a sphere
            best, best_count = model, count
            # shrink the iteration limit (never below 1500 for spheres)
            needed = iteration_number(CONFIDENCE, 4, count, n)
            if np.isfinite(needed):
                limit = min(limit, max(iteration, needed, 1500))

    if best is None:
        return None, None
    best, mask = refine_sphere(points, normals, best, sigma, r_min, r_max)
    return best, mask


def find_sphere_in_leftover(work, normals, left_idx, sigma, spacing, space,
                            diagonal, max_regions=4):
    """
    Run the sphere RANSAC inside the biggest connected regions of the points
    that no plane explains, and keep the sphere with the most inliers.
    Returns (sphere, indices into `work`) or (None, None).
    """
    if len(left_idx) < 50:
        return None, None
    # split the leftover dots into separate islands
    labels, sizes = label_regions(work[left_idx], space)
    longest = float(np.ptp(work, axis=0).max())

    best, best_idx, best_count = None, None, 0
    # try the 4 biggest islands
    for region in np.argsort(-sizes)[:max_regions]:
        if sizes[region] < max(50, 0.005 * len(work)):   # too small to hold a ball
            continue
        ids = left_idx[labels == region]
        pts, nrm = work[ids], normals[ids]
        ext = float(np.ptp(pts, axis=0).max())
        cells = [max(f * ext, 3.0 * spacing) for f in (0.1, 0.2, 0.4)]
        model, mask = ransac_sphere(
            pts, nrm, sigma, cells, max_iterations=3000,
            r_min=SPHERE_MIN_R * diagonal,
            r_max=min(SPHERE_MAX_R * longest, 2.0 * ext))
        if model is None:
            continue
        mask = largest_region(pts, mask, space)          # keep the connected part
        if np.count_nonzero(mask) >= 4:
            refined = fit_sphere_least_squares(pts[mask])    # final best-fit
            if refined is not None:
                model = refined
        mask = largest_region(
            pts, sphere_mask(pts, nrm, *model, sigma), space)
        if np.count_nonzero(mask) > best_count:          # best island so far
            best, best_idx = model, ids[mask]
            best_count = int(np.count_nonzero(mask))
    return best, best_idx


# 7. Main pipeline

def grow_sphere(points, normals, keys, space, seed, sphere, sigma,
                plane_dist, r_lo, r_hi, rounds=10):
    """
    The function takes an initial sphere and a group of starting points. 
    It then searches for more points around the sphere and adds the points that likely belong to it. 
    After each round, it updates the sphere to make the fit more accurate.
    """
    band = 4.0 * sigma                                   # wide tolerance band
    members = seed
    for _ in range(rounds):
        sd = sphere_distances(points, *sphere)
        # candidates: near the current sphere, closer to it than to any plane,
        # and not lying ON a plane
        cand = ((sphere_mask(points, normals, *sphere, band)
                 | (sd < 1.2 * sigma)) & (sd <= plane_dist)
                & (plane_dist > 0.75 * sigma))    # points lying ON a plane stay out
        grown = grow_region(keys, members, cand, space)      # spread the paint
        if np.count_nonzero(grown) < 50:
            break
        ref = points[grown]
        if len(ref) > 20000:                             # subsample for speed
            ref = ref[rng.choice(len(ref), 20000, replace=False)]
        model = fit_sphere_least_squares(ref)            # refit on everything collected
        if model is None or not (r_lo <= model[1] <= r_hi):
            members = grown
            break
        # did the sphere move more than a tiny amount?
        moved = (np.linalg.norm(model[0] - sphere[0]) > 0.1 * sigma
                 or abs(model[1] - sphere[1]) > 0.1 * sigma)
        members, sphere = grown, model
        if not moved:                             # converged
            break
    return sphere, members


def segment(points):
    """Segment the cloud and return an (N, 3) uint8 colour array.
    This is the main function: it runs all the steps in order."""
    n_full = len(points)
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))   # size of the scene

    # Working copy: RANSAC on a subsample keeps the runtime reasonable
    if n_full > MAX_WORK_POINTS:
        work = points[rng.choice(n_full, MAX_WORK_POINTS, replace=False)]
    else:
        work = points
    n = len(work)

    # Scale parameters derived from the data
    noise, spacing = estimate_noise_and_spacing(work)
    # sigma = how close a dot must be to a shape to count as "on" it
    sigma = float(np.clip(4.0 * noise, 0.003 * diagonal, 0.02 * diagonal))
    # cell = size of the voxel cubes
    cell = max(0.012 * diagonal, 4.0 * spacing)
    space = VoxelSpace(points.min(axis=0),
                       float(np.ptp(points, axis=0).max()), cell)
    min_inliers = max(100, int(MIN_PLANE_FRACTION * n))        # minimum plane size
    normals = estimate_normals_multiscale(work, 4.0 * spacing)
    print(f"Points: {n_full} (working set: {n}) | sigma = {sigma:.4g} | "
          f"cell = {cell:.4g} | min plane size = {min_inliers}")

    colors = np.full((n_full, 3), 128, dtype=np.uint8)      # grey = unlabelled
    labelled = np.zeros(n_full, dtype=bool)                 # which dots already have a shape

    # --- 1) Planes first (position AND normal must agree) --------------------
    planes = extract_planes(work, normals, sigma, min_inliers, space)
    planes.sort(key=lambda p: -len(p[1]))                   # biggest plane first

    # dots that no plane explains
    leftover = np.ones(n, dtype=bool)
    for _, idx in planes:
        leftover[idx] = False
    left_idx = np.flatnonzero(leftover)

    #  2) Sphere: look among the points no plane explains 
    sphere, sphere_idx = find_sphere_in_leftover(
        work, normals, left_idx, sigma, spacing, space, diagonal)
    if sphere is None:                       # fallback: search the whole cloud
        print("Sphere not found in leftover points, searching everywhere...")
        found, mask = ransac_sphere(
            work, normals, sigma,
            [0.04 * diagonal, 0.08 * diagonal, 0.16 * diagonal])
        if found is not None:
            sphere, sphere_idx = found, np.flatnonzero(mask)

    #  2b) Second pass: small planes still hiding in the leftover 
    taken = np.zeros(n, dtype=bool)                         # dots used by planes / sphere
    for _, idx in planes:
        taken[idx] = True
    if sphere is not None:
        taken[sphere_idx] = True
    extra_idx = np.flatnonzero(~taken)                      # what is still unexplained
    extra_min = max(100, int(EXTRA_PLANE_FRACTION * n))     # smaller size limit (1 %)
    if len(extra_idx) >= extra_min:
        extras = extract_planes(work[extra_idx], normals[extra_idx], sigma,
                                extra_min, space)
        extras.sort(key=lambda p: -len(p[1]))
        # indices are relative to extra_idx: convert them back to `work` indices
        extras = [(p, extra_idx[i]) for p, i in extras[:MAX_EXTRA_PLANES]]
        planes = merge_planes(planes + extras, work, sigma)
        planes.sort(key=lambda p: -len(p[1]))

    # Normals and voxel keys of the FULL cloud, needed for region growing
    normals_full = estimate_normals_multiscale(points, 4.0 * spacing)
    keys_full = space.keys(points)

    tol = LABEL_TOL * sigma                                 # final tolerance

    #  3) Grow the sphere, then each plane, over the full cloud 
    sphere_members = np.zeros(n_full, dtype=bool)
    if sphere is not None:
        r_lo = SPHERE_MIN_R * diagonal
        r_hi = SPHERE_MAX_R * float(np.ptp(points, axis=0).max())
        # distance of every dot to its nearest plane
        plane_dist = (np.min([plane_distances(points, p) for p, _ in planes],
                             axis=0) if planes else np.full(n_full, np.inf))
        # starting dots: close to the sphere, not on a plane,
        # and next to the dots RANSAC found
        seed = ((sphere_distances(points, *sphere) < tol)
                & (plane_dist > 0.75 * sigma)
                & near_region(points, work[sphere_idx], space))
        sphere, sphere_members = grow_sphere(
            points, normals_full, keys_full, space, seed, sphere, sigma,
            plane_dist, r_lo, r_hi)
        labelled |= sphere_members
    else:
        print("Warning: no sphere found.")

    members = []                                            # True/False list per plane
    for i, (plane, idx) in enumerate(planes):
        # starting dots: close to the plane, next to its RANSAC dots, still free
        seed = ((plane_distances(points, plane) < tol)
                & near_region(points, work[idx], space) & ~labelled)
        full_mask = seed
        for _ in range(2):                  # grow, refit on everything, regrow
            cand = (plane_distances(points, plane) < tol) & ~labelled
            full_mask = grow_region(keys_full, seed, cand, space)
            if np.count_nonzero(full_mask) < 10:
                break
            plane = refit_plane(points[full_mask])
            planes[i] = (plane, idx)
            seed = full_mask
        members.append(full_mask)
        labelled |= full_mask

    merge_members(points, planes, members, sigma)    # one wall = one color

    #  4) Leftovers: give each remaining point to the NEAREST model 
    # First if it is within tolerance (even across a small gap), then as a
    # wider "fringe" connected to the model (warped corners, object borders).
    models = ([sphere_members] if sphere is not None else []) + members
    dist_list = ([sphere_distances(points, *sphere)] if sphere is not None
                 else []) + [plane_distances(points, p) for p, _ in planes]
    if models:
        dists = np.stack(dist_list)                         # distance to every shape
        best = np.argmin(dists, axis=0)                     # nearest shape of each dot
        best_d = dists[best, np.arange(n_full)]             # distance to that shape

        # (a) close enough and not too far away from the shape: join it
        close = ~labelled & (best_d < tol)
        for k in range(len(models)):
            reach = reach_mask(keys_full, models[k], space, CLEANUP_REACH)
            take = close & (best == k) & reach & ~labelled
            models[k] |= take
            labelled |= take

        # (b) fringe: wider tolerance, but only dots connected to the shape
        for k in range(len(models)):
            cand = ~labelled & (best == k) & (best_d < FRINGE_TOL * sigma)
            added = grow_region(keys_full, models[k], cand | models[k], space,
                                max_rounds=FRINGE_ROUNDS) & ~models[k]
            models[k] |= added
            labelled |= added

    #  5) Colors and report 
    if sphere is not None:
        colors[sphere_members] = (255, 255, 0)               # sphere = yellow
        print(f"Sphere: center = {np.round(sphere[0], 3)}, "
              f"radius = {sphere[1]:.4g}, points = {int(sphere_members.sum())}")
    for i, full_mask in enumerate(members):
        colors[full_mask] = distinct_color(i)                # each plane its own colour
        print(f"Plane {i + 1}: normal = {np.round(planes[i][0][:3], 3)}, "
              f"points = {int(full_mask.sum())}")
    print(f"Planes found: {len(planes)} | unclassified points: "
          f"{int((~labelled).sum())}")
    return colors


def main():
    """Entry point: python main.py <input.pcd> <output.ply>"""
    if len(sys.argv) != 3:
        print("Usage: python main.py <input_file.pcd> <output_file.ply>")
        return 1
    try:
        points = read_pcd(sys.argv[1])            # 1. load the dots
        colors = segment(points)                  # 2. find the shapes, colour the dots
        write_ply(sys.argv[2], points, colors)    # 3. save the result
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}")
        return 1
    print("Result saved to", sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())