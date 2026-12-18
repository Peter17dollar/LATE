"""
LATE core: reading structures and extracting local atomic environments.

Code written by Eliot Janssens and made more efficient using Claude ai

No GUI code lives here, so it can also be used from a script or notebook:

    import late_core as late
    structure = late.read_xyz("test.xyz")
    analysis = late.find_sites(structure, "Ba", radius=5.0)
    for site in analysis.sites:
        env = late.extract_environment(structure, site.index, radius=5.0)
        late.save_xyz(env, f"Ba_site{site.number}.xyz")
"""

import csv
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og"
).split()
ATOMIC_NUMBER = {symbol: z for z, symbol in enumerate(ELEMENTS, start=1)}

# Atoms exactly on the cutoff sphere must not be lost to rounding in the file.
CUTOFF_EPS = 1e-4
# Two distances closer than this (in Angstrom) count as equal when comparing sites.
SITE_TOLERANCE = 0.01
# Angles are compared for roughly this many nearest neighbours (distances for all).
ANGLE_NEIGHBOURS = 40

# How sure we are that no neighbours are missing around an atom.
COMPLETE = "complete"    # sphere lies inside the region filled by every element
LIKELY = "likely"        # sphere lies inside the crystal, but near its ragged edge
TRUNCATED = "truncated"  # sphere sticks out of the crystal


@dataclass
class Structure:
    symbols: np.ndarray                 # (n,) element symbols
    coords: np.ndarray                  # (n, 3) Cartesian coordinates in Angstrom
    comment: str = ""
    warnings: list = field(default_factory=list)

    def __len__(self):
        return len(self.symbols)

    @property
    def composition(self):
        """{symbol: count}, ordered by atomic number."""
        symbols, counts = np.unique(self.symbols, return_counts=True)
        pairs = zip(symbols.tolist(), counts.tolist())
        return dict(sorted(pairs, key=lambda p: ATOMIC_NUMBER[p[0]]))


@dataclass
class Site:
    number: int          # 1 = the site closest to the crystal centre
    index: int           # index of the representative atom in the structure
    count: int           # number of atoms found with this environment
    coordination: int    # neighbours within the radius, central atom excluded


@dataclass
class SiteAnalysis:
    element: str
    radius: float
    sites: list
    status: str          # COMPLETE, LIKELY or TRUNCATED
    max_radius: float    # largest radius at which some atom is still not truncated


@dataclass
class Environment:
    """Atoms around a central atom, shifted to the origin and sorted by distance."""
    symbols: np.ndarray
    coords: np.ndarray
    distances: np.ndarray
    origin: np.ndarray   # position of the central atom in the original file
    radius: float

    def __len__(self):
        return len(self.symbols)


@dataclass
class Shell:
    symbol: str
    members: list        # indices into the Environment
    minimum: float
    maximum: float
    mean: float


def normalize_element(text):
    """Turn 'ba', 'Ba1', 'BA' or 'Ba2+' into 'Ba'. Returns None if not an element."""
    match = re.match(r"\s*([A-Za-z]{1,2})(?![A-Za-z])", text)
    if not match:
        return None
    symbol = match.group(1).capitalize()
    return symbol if symbol in ATOMIC_NUMBER else None


def parse_radius(text):
    """Parse a radius; both '3.5' and '3,5' are accepted."""
    try:
        radius = float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"'{text}' is not a valid radius. Enter a number such as 3.5.") from None
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("The radius must be a positive number.")
    return radius


def read_xyz(filename):
    """Read the first frame of an XYZ file."""
    with open(filename, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.read().splitlines()

    try:
        declared = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError("This is not an XYZ file: the first line must be the number of atoms.") from None

    comment = lines[1].strip() if len(lines) > 1 else ""
    symbols, coords, unknown, read = [], [], {}, 0
    for number, line in enumerate(lines[2:2 + declared], start=3):
        parts = line.split()
        if not parts:
            continue
        try:
            xyz = [float(value) for value in parts[1:4]]
        except ValueError:
            xyz = []
        if len(xyz) != 3 or not np.all(np.isfinite(xyz)):
            raise ValueError(f"Line {number} is not 'element x y z': {line.strip()!r}")
        read += 1
        symbol = normalize_element(parts[0])
        if symbol is None:
            unknown[parts[0]] = unknown.get(parts[0], 0) + 1
            continue
        symbols.append(symbol)
        coords.append(xyz)

    if not symbols:
        raise ValueError("No atoms with a known element were found in this file.")

    warnings = [f"Skipped {n} atom(s) with unknown element '{name}'." for name, n in unknown.items()]
    if read < declared:
        warnings.append(f"The file announces {declared} atoms but contains only {read}.")
    if any(line.strip() for line in lines[2 + declared:]):
        warnings.append("The file has more lines than announced; only the first structure was read.")
    return Structure(np.array(symbols), np.array(coords, dtype=float), comment, warnings)


def _hull_margin(hull_points, points):
    """Distance from each point to the surface of the convex hull (negative = outside)."""
    if len(hull_points) < 4:
        return None
    try:
        planes = ConvexHull(hull_points).equations
    except QhullError:  # all points in one plane or line
        return None
    planes = np.unique(planes.round(9), axis=0)
    return -(points @ planes[:, :3].T + planes[:, 3]).max(axis=1)


def edge_margins(structure, indices):
    """
    Largest radius at which each atom still has all its neighbours.

    Returns (strict, loose). `loose` is the distance to the surface of the whole
    crystal. That is slightly optimistic: VESTA also draws atoms bonded across the
    boundary, so the outermost layer is only partly filled. `strict` therefore uses
    the region spanned by each element separately and takes the smallest.
    """
    points = structure.coords[indices]
    loose = _hull_margin(structure.coords, points)
    if loose is None:
        zeros = np.zeros(len(indices))
        return zeros, zeros
    strict = loose.copy()
    for symbol in structure.composition:
        margin = _hull_margin(structure.coords[structure.symbols == symbol], points)
        if margin is not None:
            strict = np.minimum(strict, margin)
    return strict, loose


def _cut_between_shells(distances, radius, tol):
    """
    Move the cutoff slightly so it never falls inside a shell.

    Otherwise an atom sitting on the cutoff would be counted for one atom and
    not for an equivalent one, just because of rounding.
    """
    d = np.sort(distances)
    k = int(np.searchsorted(d, radius, side="right"))
    upper = d[k] if k < len(d) else np.inf
    for lower in d[:k][::-1]:
        if upper - lower >= 2 * tol:
            return float(min(max(radius, lower + tol), upper - tol))
        upper = lower
    return radius


class _Fingerprint:
    """Sorted centre-neighbour and neighbour-neighbour distances, grouped by element."""

    def __init__(self, coords, numbers, centre, cut, inner_cut):
        d = np.linalg.norm(coords - centre, axis=1)
        keep = d <= cut
        z, d, coords = numbers[keep], d[keep], coords[keep]
        order = np.lexsort((d, z))
        self._radial = z[order], d[order]
        inner = d <= inner_cut
        self._coords, self._z = coords[inner], z[inner]
        self._pairs = None

    @property
    def pairs(self):
        # Needed to tell apart e.g. cubic and hexagonal stacking, which have the
        # same neighbour distances but different angles. Only computed on demand.
        if self._pairs is None:
            i, j = np.triu_indices(len(self._z), k=1)
            d = np.linalg.norm(self._coords[i] - self._coords[j], axis=1)
            low, high = np.minimum(self._z[i], self._z[j]), np.maximum(self._z[i], self._z[j])
            key = low * 1000 + high
            order = np.lexsort((d, key))
            self._pairs = key[order], d[order]
        return self._pairs

    def matches(self, other, tol):
        return (self._same(self._radial, other._radial, tol)
                and self._same(self.pairs, other.pairs, 2 * tol))

    @staticmethod
    def _same(a, b, tol):
        return (len(a[0]) == len(b[0]) and np.array_equal(a[0], b[0])
                and bool(np.all(np.abs(a[1] - b[1]) <= tol)))


def find_sites(structure, element, radius, tol=SITE_TOLERANCE):
    """
    Find the distinct local environments of `element` within `radius`.

    Only atoms whose full sphere fits in the crystal are compared, because atoms
    near the edge miss neighbours and would look like different sites. If no atom
    qualifies, the atom closest to the centre is returned with status TRUNCATED.
    """
    indices = np.where(structure.symbols == element)[0]
    if len(indices) == 0:
        raise ValueError(f"There are no {element} atoms in this structure. "
                         f"It contains: {', '.join(structure.composition)}.")

    centre = structure.coords.mean(axis=0)
    from_centre = np.linalg.norm(structure.coords[indices] - centre, axis=1)
    order = np.argsort(from_centre, kind="stable")
    indices = indices[order]

    strict, loose = edge_margins(structure, indices)
    max_radius = max(float(loose.max()), 0.0)
    if np.any(strict >= radius):
        status, candidates = COMPLETE, indices[strict >= radius]
    elif np.any(loose >= radius):
        status, candidates = LIKELY, indices[loose >= radius]
    else:
        status, candidates = TRUNCATED, indices[:1]

    tree = cKDTree(structure.coords)
    numbers = np.array([ATOMIC_NUMBER[s] for s in structure.symbols])
    groups = []  # [representative index, (cut, inner cut), fingerprint, count]
    for index in candidates:
        position = structure.coords[index]
        near = np.array(tree.query_ball_point(position, radius + 10 * tol))
        coords, z = structure.coords[near], numbers[near]
        own = {}  # fingerprints of this atom per cutoff
        for group in groups:
            cuts = group[1]
            if cuts not in own:
                own[cuts] = _Fingerprint(coords, z, position, *cuts)
            if group[2].matches(own[cuts], tol):
                group[3] += 1
                break
        else:
            distances = np.linalg.norm(coords - position, axis=1)
            cut = _cut_between_shells(distances, radius, tol)
            inner_cut = cut
            if np.count_nonzero(distances <= cut) > ANGLE_NEIGHBOURS + 1:
                inner_radius = np.sort(distances)[ANGLE_NEIGHBOURS]
                inner_cut = min(cut, _cut_between_shells(distances, inner_radius, tol))
            cuts = cut, inner_cut
            groups.append([int(index), cuts, _Fingerprint(coords, z, position, *cuts), 1])

    sites = []
    for number, (index, _, _, count) in enumerate(groups, start=1):
        within = tree.query_ball_point(structure.coords[index], radius + CUTOFF_EPS)
        sites.append(Site(number, index, count, len(within) - 1))
    return SiteAnalysis(element, radius, sites, status, max_radius)


def extract_environment(structure, index, radius):
    """All atoms within `radius` of atom `index`, with that atom first, at the origin."""
    origin = structure.coords[index].copy()
    coords = structure.coords - origin
    distances = np.linalg.norm(coords, axis=1)
    keep = np.where(distances <= radius + CUTOFF_EPS)[0]
    # the central atom first, then by distance; element as tie-breaker
    order = np.lexsort((structure.symbols[keep], distances[keep].round(4), keep != index))
    keep = keep[order]
    return Environment(structure.symbols[keep], coords[keep], distances[keep], origin, radius)


def shells(environment, gap=0.05):
    """
    Group neighbours of the same element whose distances are closer than `gap`.

    Returns Shell objects sorted by distance.
    """
    result = []
    for symbol in np.unique(environment.symbols[1:]):
        members = [i for i in range(1, len(environment)) if environment.symbols[i] == symbol]
        members.sort(key=lambda i: environment.distances[i])
        start = 0
        for k in range(1, len(members) + 1):
            if k == len(members) or (environment.distances[members[k]]
                                     - environment.distances[members[k - 1]] > gap):
                group = members[start:k]
                d = environment.distances[group]
                result.append(Shell(str(symbol), group, float(d.min()), float(d.max()), float(d.mean())))
                start = k
    return sorted(result, key=lambda shell: shell.mean)


def save_xyz(environment, filename, comment="Filtered structure"):
    """Write an environment as XYZ, with the central atom first at (0, 0, 0)."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{len(environment)}\n")
        f.write(" ".join(comment.split()) + "\n")
        for symbol, (x, y, z) in zip(environment.symbols, environment.coords):
            f.write(f"{symbol:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")


def save_neighbour_table(environment, filename):
    """Write every neighbour with its distance to the central atom as CSV."""
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["element", "distance_A", "x_A", "y_A", "z_A"])
        for i in range(1, len(environment)):
            x, y, z = environment.coords[i]
            writer.writerow([environment.symbols[i], f"{environment.distances[i]:.6f}",
                             f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])
