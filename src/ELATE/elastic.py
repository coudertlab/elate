# -*- coding: utf-8 -*-

import json
import math
from typing import NamedTuple, Tuple

import numpy as np
from scipy import linalg, optimize

__author__ = "Romain Gaillac and François-Xavier Coudert"
__version__ = "2026.12.25"
__license__ = "MIT"


def loading_direction(theta, phi):
    """Return the unit vector at polar angle theta and azimuth phi, in radians."""
    return [math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta)]


def transverse_direction(theta, phi, chi):
    """Return the transverse unit vector at angle chi from e_theta towards e_phi (radians)."""
    return [math.cos(theta)*math.cos(phi)*math.cos(chi) - math.sin(phi)*math.sin(chi),
            math.cos(theta)*math.sin(phi)*math.cos(chi) + math.cos(phi)*math.sin(chi),
            - math.sin(theta)*math.cos(chi)]


class Extremum(NamedTuple):
    """A property value and one set of angles (in radians) at which it occurs.

    Pass *angles to the corresponding directional method. In 2D the tuple
    contains only theta. In 3D it contains theta, phi and, when needed, chi.
    """

    angles: Tuple[float, ...]
    value: float


class Extrema(NamedTuple):
    """Numerical estimates of the global minimum and maximum of a property."""

    minimum: Extremum
    maximum: Extremum

    @property
    def anisotropy(self) -> float:
        """Return max/min, or infinity if the range includes zero.

        For an entirely negative Poisson's ratio, ELATE's signed convention
        gives a ratio at or below one.
        """
        low, high = self.minimum.value, self.maximum.value
        return math.inf if low <= 0 <= high else high / low


class IsotropicModuli(NamedTuple):
    """Isotropic moduli in GPa and dimensionless Poisson's ratio."""

    bulk: float
    young: float
    shear: float
    poisson: float


class Averages(NamedTuple):
    """Polycrystalline averages in Voigt, Reuss and Hill order."""

    voigt: IsotropicModuli
    reuss: IsotropicModuli
    hill: IsotropicModuli


def _isotropic_moduli(bulk, shear):
    young = 1 / (1 / (3 * shear) + 1 / (9 * bulk))
    poisson = (1 - 3 * shear / (3 * bulk + shear)) / 2
    return IsotropicModuli(float(bulk), float(young), float(shear), float(poisson))


def _loading_grid():
    # Opposite loading directions are equivalent, so half the sphere suffices.
    angles, step = np.linspace(0, np.pi, 25, retstep=True)
    return [(theta, phi) for theta in angles for phi in angles], step


def _directional_extrema(func):
    """Sample the directions once, then refine the best point for each extremum."""
    grid, _ = _loading_grid()
    values = [func(*x) for x in grid]

    def search(index, sign):
        angles, value = _refine(lambda x: sign * func(*x), grid[index])
        return Extremum(tuple(map(float, angles)), float(sign * value))

    return Extrema(search(np.argmin(values), 1), search(np.argmax(values), -1))


def _refine(func, x0):
    # The default stopping criteria can miss shallow extrema.
    return optimize.fmin(func, x0, xtol=1e-6, ftol=1e-8, full_output=True, disp=False)[:2]


def _transverse_search(bounds):
    """Optimize over (theta, phi), solving for chi at each loading direction."""
    # min over all three angles = min over loading directions of the transverse
    # minimum, and likewise for the maximum. Each call gives both bounds.
    grid, step = _loading_grid()
    samples = [bounds(*x) for x in grid]
    axes = np.array([loading_direction(*x) for x in grid])
    cutoff = math.cos(2 * step)

    def search(sign):
        def score(b):
            return b.minimum if sign == 1 else -b.maximum

        def objective(x):
            return score(bounds(*x))

        # A single start can miss a competing extremum (e.g. minimum nu for NSI).
        # Exclude axes within two grid steps of each start, including antipodes.
        scores = np.array([score(b) for b in samples])
        candidates = []
        for _ in range(3):
            j = scores.argmin()
            candidates.append(_refine(objective, grid[j]))
            scores[np.abs(axes @ axes[j]) > cutoff] = np.inf

        x, value = min(candidates, key=lambda result: result[1])
        b = bounds(*x)
        chi = b.chi_min if sign == 1 else b.chi_max
        return Extremum((float(x[0]), float(x[1]), chi), float(sign * value))

    return Extrema(search(1), search(-1))


class Bounds(NamedTuple):
    """Transverse extrema and the angles chi (in radians) at which they occur."""

    minimum: float
    maximum: float
    chi_min: float
    chi_max: float


def transverse_extrema(func) -> Bounds:
    """Return the bounds of 1/G or Poisson's ratio as a function of chi.

    For a fixed loading direction a, the transverse unit vector is
    b = u cos(chi) + v sin(chi), with u and v orthonormal and normal to a.
    Writing S for the compliance tensor, we have

        1/G = 4 S(a,b,a,b)    and    nu = -S(a,a,b,b) / S(a,a,a,a).

    Both expressions are quadratic in b since the denominator of nu
    depends only on a. The double-angle identities therefore give

        f(chi) = A + B cos(2 chi) + C sin(2 chi).

    Values at 0, pi/4 and pi/2 are A+B, A+C and A-B, respectively.
    The extrema are A +/- hypot(B, C). The maximum occurs when 2 chi
    equals atan2(C, B), and the minimum is pi/2 away in chi.
    """
    f0 = float(func(0.0))
    f45 = float(func(math.pi / 4))
    f90 = float(func(math.pi / 2))
    A = (f0 + f90) / 2
    B = (f0 - f90) / 2
    C = f45 - A
    radius = math.hypot(B, C)

    # If the variation is just roundoff, any pair of orthogonal axes will do.
    if radius <= 1e-14 * abs(A):
        return Bounds(A, A, 0.0, math.pi / 2)

    chi_max = (math.atan2(C, B) / 2) % math.pi
    chi_min = (chi_max + math.pi / 2) % math.pi
    return Bounds(A - radius, A + radius, chi_min, chi_max)


def _matrix_rows(data):
    """Decode text, JSON or NumPy input into rows, keeping compact triangles intact."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            text = data.replace("|", " ").replace("(", " ").replace(")", " ")
            data = [line.split() for line in text.splitlines() if line.strip()]

    if isinstance(data, np.ndarray):
        if data.shape not in ((3, 3), (6, 6)):
            raise ValueError("expected a 3 by 3 or 6 by 6 matrix")
        data = data.tolist()
    if not isinstance(data, (list, tuple)) or len(data) not in (3, 6):
        raise ValueError("expected three or six rows")
    return data


def _square_matrix(rows):
    """Convert full or compact triangular rows into a square array of real numbers."""
    n = len(rows)
    if not all(isinstance(row, (list, tuple)) or (isinstance(row, np.ndarray) and row.ndim == 1)
               for row in rows):
        raise ValueError("expected a square or triangular matrix")

    # Pad compact triangles so that zero-padded input follows the same path.
    lengths = [len(row) for row in rows]
    if lengths == list(range(n, 0, -1)):
        rows = [[0] * i + list(row) for i, row in enumerate(rows)]
    elif lengths == list(range(1, n + 1)):
        rows = [list(row) + [0] * (n - len(row)) for row in rows]
    elif lengths != [n] * n:
        raise ValueError("expected a square or triangular matrix")

    matrix = np.asarray(rows)
    if matrix.shape != (n, n):
        raise ValueError("expected a square or triangular matrix")
    if np.iscomplexobj(matrix):
        raise ValueError("matrix entries must be real")
    try:
        return matrix.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("not all entries are numbers") from exc


def _voigt_matrices(data, size):
    """Return a symmetric stiffness matrix and its inverse in Voigt notation."""
    matrix = _square_matrix(_matrix_rows(data))
    if not np.isfinite(matrix).all():
        raise ValueError("matrix entries must be finite")
    if len(matrix) != size:
        if len(matrix) == 3:
            raise TypeError("is a 2D material")
        raise ValueError("expected a 3 by 3 matrix for a 2D material")

    if not np.any(np.tril(matrix, -1)):
        matrix += np.triu(matrix, 1).T
    elif not np.any(np.triu(matrix, 1)):
        matrix += np.tril(matrix, -1).T
    elif np.linalg.norm(matrix - matrix.T) > 1e-3:
        raise ValueError("matrix should be symmetric, or triangular")
    else:
        matrix = 0.5 * matrix + 0.5 * matrix.T

    try:
        compliance = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("matrix is singular") from exc
    if not np.isfinite(compliance).all():
        raise ValueError("matrix inverse must be finite")
    return matrix, compliance


def from_matrix(matrix):
    """Build an elastic tensor from a full or triangular stiffness matrix.

    Accept whitespace-separated text, JSON, nested lists or a NumPy array.
    A 3 by 3 matrix (N/m) gives Elastic2D. A 6 by 6 matrix (GPa) gives
    ElasticOrtho if it has orthorhombic form in the supplied axes, and Elastic
    otherwise. Use Elastic(matrix) to request the general 3D formulas explicitly.
    Invertible but mechanically unstable tensors can be inspected with eigenvalues().
    """
    rows = _matrix_rows(matrix)
    if len(rows) == 3:
        return Elastic2D(rows)

    tensor = Elastic(rows)
    return ElasticOrtho(tensor) if tensor.isOrthorhombic() else tensor


class Elastic:
    """General 3D elastic tensor from a 6 by 6 stiffness matrix in GPa."""

    def __init__(self, s):
        self.CVoigt, self.SVoigt = _voigt_matrices(s, 6)

        VoigtMat = [[0, 5, 4], [5, 1, 3], [4, 3, 2]]
        def SVoigtCoeff(p,q):
            return 1. / ((1+p//3)*(1+q//3))

        self.Smat = [[[[ SVoigtCoeff(VoigtMat[i][j], VoigtMat[k][l]) * self.SVoigt[VoigtMat[i][j]][VoigtMat[k][l]]
                         for i in range(3) ] for j in range(3) ] for k in range(3) ] for l in range(3) ]
        return

    def is2D(self):
        return False

    def isOrthorhombic(self):
        """Check the supplied axes, treating couplings below 0.001 GPa in magnitude as zero."""
        def iszero(x): return (abs(x) < 1.e-3)
        return (iszero(self.CVoigt[0][3]) and iszero(self.CVoigt[0][4]) and iszero(self.CVoigt[0][5])
                and iszero(self.CVoigt[1][3]) and iszero(self.CVoigt[1][4]) and iszero(self.CVoigt[1][5])
                and iszero(self.CVoigt[2][3]) and iszero(self.CVoigt[2][4]) and iszero(self.CVoigt[2][5])
                and iszero(self.CVoigt[3][4]) and iszero(self.CVoigt[3][5]) and iszero(self.CVoigt[4][5]))

    def isCubic(self):
        def iszero(x): return (abs(x) < 1.e-3)
        return (self.isOrthorhombic()
                and iszero(self.CVoigt[0][0] - self.CVoigt[1][1]) and iszero(self.CVoigt[0][0] - self.CVoigt[2][2])
                and iszero(self.CVoigt[3][3] - self.CVoigt[4][4]) and iszero(self.CVoigt[3][3] - self.CVoigt[5][5])
                and iszero(self.CVoigt[0][1] - self.CVoigt[0][2]) and iszero(self.CVoigt[0][1] - self.CVoigt[1][2]))

    def young(self, theta, phi):
        """Young's modulus along the loading direction (angles in radians)."""
        a = loading_direction(theta, phi)
        r = sum([ a[i]*a[j]*a[k]*a[l] * self.Smat[i][j][k][l]
                  for i in range(3) for j in range(3) for k in range(3) for l in range(3) ])
        return 1/r

    def linear_compressibility(self, theta, phi):
        """Linear compressibility in TPa^-1 for stiffnesses in GPa (angles in radians)."""
        a = loading_direction(theta, phi)
        r = sum([ a[i]*a[j] * self.Smat[i][j][k][k]
                  for i in range(3) for j in range(3) for k in range(3) ])
        return 1000 * r

    def shear(self, theta, phi, chi):
        """Shear modulus for the loading and transverse directions (angles in radians)."""
        a = loading_direction(theta, phi)
        b = transverse_direction(theta, phi, chi)
        r = sum([ a[i]*b[j]*a[k]*b[l] * self.Smat[i][j][k][l]
                  for i in range(3) for j in range(3) for k in range(3) for l in range(3) ])
        return 1/(4*r)

    def poisson(self, theta, phi, chi):
        """Poisson's ratio for the loading and transverse directions (angles in radians)."""
        a = loading_direction(theta, phi)
        b = transverse_direction(theta, phi, chi)
        r1 = sum([ a[i]*a[j]*b[k]*b[l] * self.Smat[i][j][k][l]
                   for i in range(3) for j in range(3) for k in range(3) for l in range(3) ])
        r2 = sum([ a[i]*a[j]*a[k]*a[l] * self.Smat[i][j][k][l]
                   for i in range(3) for j in range(3) for k in range(3) for l in range(3) ])
        return -r1/r2

    def averages(self) -> Averages:
        """Return the Voigt, Reuss and Hill estimates of the isotropic moduli."""
        A = (self.CVoigt[0][0] + self.CVoigt[1][1] + self.CVoigt[2][2]) / 3
        B = (self.CVoigt[1][2] + self.CVoigt[0][2] + self.CVoigt[0][1]) / 3
        C = (self.CVoigt[3][3] + self.CVoigt[4][4] + self.CVoigt[5][5]) / 3
        a = (self.SVoigt[0][0] + self.SVoigt[1][1] + self.SVoigt[2][2]) / 3
        b = (self.SVoigt[1][2] + self.SVoigt[0][2] + self.SVoigt[0][1]) / 3
        c = (self.SVoigt[3][3] + self.SVoigt[4][4] + self.SVoigt[5][5]) / 3

        KV = (A + 2*B) / 3
        GV = (A - B + 3*C) / 5

        KR = 1 / (3*a + 6*b)
        GR = 5 / (4*a - 4*b + 3*c)

        KH = (KV + KR) / 2
        GH = (GV + GR) / 2

        return Averages(
            voigt=_isotropic_moduli(KV, GV),
            reuss=_isotropic_moduli(KR, GR),
            hill=_isotropic_moduli(KH, GH),
        )

    def eigenvalues(self):
        return np.linalg.eigvalsh(self.CVoigt)

    def shear_bounds(self, theta, phi) -> Bounds:
        """Extrema of the shear modulus over chi for fixed theta and phi (radians)."""
        s = transverse_extrema(lambda chi: 1 / self.shear(theta, phi, chi))
        # Inverting the positive shear compliance exchanges the extrema.
        return Bounds(1 / s.maximum, 1 / s.minimum, s.chi_max, s.chi_min)

    def poisson_bounds(self, theta, phi) -> Bounds:
        """Extrema of Poisson's ratio over chi for fixed theta and phi (radians)."""
        return transverse_extrema(lambda chi: self.poisson(theta, phi, chi))

    def young_extrema(self) -> Extrema:
        """Find the global extrema of Young's modulus over theta and phi."""
        return _directional_extrema(self.young)

    def _compressibility_tensor(self):
        """Contract the Cartesian compliance with the identity, in TPa^-1."""
        return 1000 * np.einsum("ijkk->ij", self.Smat)

    def compressibility_extrema(self) -> Extrema:
        """Return the extreme linear compressibilities in TPa^-1 and their axes."""
        # Hydrostatic pressure p gives stress -p delta_kl and hence strain
        # epsilon_ij = -p sum_k S_ijkk. Along a unit vector n we have
        #   beta(n) = -n^T epsilon n / p = n^T B n,
        # where B_ij = sum_k S_ijkk. Multiply by 1000 for GPa^-1 to TPa^-1.
        # The minor symmetry S_ijkk = S_jikk makes B symmetric. In its
        # orthonormal eigenbasis u_i, beta(n) = sum_i lambda_i (n . u_i)^2.
        # The nonnegative weights sum to one, so the extreme eigenvalues
        # are the global extrema, attained along their respective eigenvectors.
        values, axes = np.linalg.eigh(self._compressibility_tensor())

        def extremum(index):
            # Either sign of an axis is valid, as is any unit vector in
            # the eigenspace of a repeated eigenvalue.
            x, y, z = axes[:, index]
            theta = math.atan2(math.hypot(x, y), z)
            phi = math.atan2(y, x) % (2 * math.pi)
            return Extremum((theta, phi), float(values[index]))

        return Extrema(extremum(0), extremum(-1))

    def shear_extrema(self) -> Extrema:
        """Find the global extrema of shear modulus over theta, phi and chi."""
        return _transverse_search(self.shear_bounds)

    def poisson_extrema(self) -> Extrema:
        """Find the global extrema of Poisson's ratio over theta, phi and chi."""
        return _transverse_search(self.poisson_bounds)


class ElasticOrtho(Elastic):
    """An elastic tensor, for the specific case of an orthorhombic system"""

    def __init__(self, arg):
        """Reuse an existing 3D tensor or read its stiffness matrix."""
        if isinstance(arg, Elastic):
            self.CVoigt = arg.CVoigt
            self.SVoigt = arg.SVoigt
            self.Smat = arg.Smat
        elif isinstance(arg, (str, list, tuple, np.ndarray)):
            super().__init__(arg)
        else:
            raise TypeError("expected a stiffness matrix or an Elastic object")

    def young(self, theta, phi):
        ct2 = math.cos(theta)**2
        st2 = 1 - ct2
        cf2 = math.cos(phi)**2
        sf2 = 1 - cf2
        s11 = self.Smat[0][0][0][0]
        s22 = self.Smat[1][1][1][1]
        s33 = self.Smat[2][2][2][2]
        s44 = 4 * self.Smat[1][2][1][2]
        s55 = 4 * self.Smat[0][2][0][2]
        s66 = 4 * self.Smat[0][1][0][1]
        s12 = self.Smat[0][0][1][1]
        s13 = self.Smat[0][0][2][2]
        s23 = self.Smat[1][1][2][2]
        return 1/(ct2**2*s33 + 2*cf2*ct2*s13*st2 + cf2*ct2*s55*st2 + 2*ct2*s23*sf2*st2 + ct2*s44*sf2*st2 + cf2**2*s11*st2**2 + 2*cf2*s12*sf2*st2**2 + cf2*s66*sf2*st2**2 + s22*sf2**2*st2**2)

    def young_extrema(self) -> Extrema:
        """Find the global extrema of Young's modulus in orthorhombic axes."""
        # Only even powers of the direction cosines occur. Thus u_i = n_i^2
        # maps the sphere onto the triangle u_i >= 0, sum(u) = 1. Collecting
        # terms in q = 1/E = S_ijkl n_i n_j n_k n_l gives q(u) = u^T Q u.
        # For a stable tensor q > 0, so its extrema and those of E occur
        # at the same directions, with minimum and maximum interchanged.
        # For example, the coefficient of u_1 u_2 is 2 S_12 + S_66 in
        # engineering Voigt notation, so Q_12 = S_12 + S_66/2.
        s = self.SVoigt
        xy = s[0, 1] + s[5, 5] / 2
        xz = s[0, 2] + s[4, 4] / 2
        yz = s[1, 2] + s[3, 3] / 2
        Q = np.array([[s[0, 0], xy, xz],
                      [xy, s[1, 1], yz],
                      [xz, yz, s[2, 2]]])

        # Check the three vertices, then stationary points on each edge
        # and in the interior. Restrict Q and u to the nonzero coordinates.
        # A Lagrange multiplier for sum(u) = 1 gives Q u = lambda 1.
        # Multiplying by u^T gives lambda = q(u) > 0. Hence solve Q v = 1
        # and normalize u = v / sum(v), retaining only positive coordinates.
        candidates = list(np.eye(3))
        for indices in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
            try:
                v = np.linalg.solve(Q[np.ix_(indices, indices)], np.ones(len(indices)))
            except np.linalg.LinAlgError:
                # If a stationary point exists, any null vector d satisfies
                # 0 = d^T Q u = lambda sum(d). Moving along d preserves
                # both q and sum(u) until we reach an already checked boundary.
                continue
            if np.all(v > 0):
                u = np.zeros(3)
                u[indices] = v / v.sum()
                candidates.append(u)

        points = []
        for u in candidates:
            x, y, z = np.sqrt(u)
            angles = (math.atan2(math.hypot(x, y), z), math.atan2(y, x))
            points.append(Extremum(angles, float(self.young(*angles))))
        return Extrema(min(points, key=lambda p: p.value), max(points, key=lambda p: p.value))

    def linear_compressibility(self, theta, phi):
        ct2 = math.cos(theta)**2
        cf2 = math.cos(phi)**2
        s11 = self.Smat[0][0][0][0]
        s22 = self.Smat[1][1][1][1]
        s33 = self.Smat[2][2][2][2]
        s12 = self.Smat[0][0][1][1]
        s13 = self.Smat[0][0][2][2]
        s23 = self.Smat[1][1][2][2]
        return 1000 * (ct2 * (s13 + s23 + s33) + (cf2 * (s11 + s12 + s13) + (s12 + s22 + s23) * (1 - cf2)) * (1 - ct2))

    def _compressibility_tensor(self):
        # Match linear_compressibility even when isOrthorhombic() has
        # accepted small nonzero couplings within its tolerance.
        return np.diag(super()._compressibility_tensor().diagonal())

    def shear(self, theta, phi, chi):
        ct = math.cos(theta)
        ct2 = ct*ct
        st2 = 1 - ct2
        cf = math.cos(phi)
        sf = math.sin(phi)
        sf2 = sf*sf
        cx = math.cos(chi)
        cx2 = cx*cx
        sx = math.sin(chi)
        sx2 = 1 - cx2
        s11 = self.Smat[0][0][0][0]
        s22 = self.Smat[1][1][1][1]
        s33 = self.Smat[2][2][2][2]
        s44 = 4 * self.Smat[1][2][1][2]
        s55 = 4 * self.Smat[0][2][0][2]
        s66 = 4 * self.Smat[0][1][0][1]
        s12 = self.Smat[0][0][1][1]
        s13 = self.Smat[0][0][2][2]
        s23 = self.Smat[1][1][2][2]
        r = (
            ct2*ct2*cx2*s44*sf2 + cx2*s44*sf2*st2*st2 + 4*cf**3*ct*cx*(-2*s11 + 2*s12 + s66)*sf*st2*sx
            + 2*cf*ct*cx*sf*(ct2*(s44 - s55) + (4*s13 - 4*s23 - s44 + s55 - 4*s12*sf2 + 4*s22*sf2 - 2*s66*sf2)*st2)*sx
            + s66*sf2*sf2*st2*sx2 + cf**4*st2*(4*ct2*cx2*s11 + s66*sx2)
            + ct2*(2*cx2*(2*s33 + sf2*(-4*s23 - s44 + 2*s22*sf2))*st2 + s55*sf2*sx2)
            + cf**2*(ct2*ct2*cx2*s55 + ct2*(-2*cx2*(4*s13 + s55 - 2*(2*s12 + s66)*sf2)*st2 + s44*sx2)
                     + st2*(cx2*s55*st2 + 2*(2*s11 - 4*s12 + 2*s22 - s66)*sf2*sx2))
            )
        return 1/r

    def poisson(self, theta, phi, chi):
        ct = math.cos(theta)
        ct2 = ct*ct
        st2 = 1 - ct2
        cf = math.cos(phi)
        sf = math.sin(phi)
        cx = math.cos(chi)
        sx = math.sin(chi)
        s11 = self.Smat[0][0][0][0]
        s22 = self.Smat[1][1][1][1]
        s33 = self.Smat[2][2][2][2]
        s44 = 4 * self.Smat[1][2][1][2]
        s55 = 4 * self.Smat[0][2][0][2]
        s66 = 4 * self.Smat[0][1][0][1]
        s12 = self.Smat[0][0][1][1]
        s13 = self.Smat[0][0][2][2]
        s23 = self.Smat[1][1][2][2]

        return (
    (-(ct**2*cx**2*s33*st2) - cf**2*cx**2*s13*st2*st2 - cx**2*s23*sf**2*st2*st2 + ct*cx*s44*sf*st2*(ct*cx*sf + cf*sx) -
            ct**2*s23*(ct*cx*sf + cf*sx)**2 - cf**2*s12*st2*(ct*cx*sf + cf*sx)**2 - s22*sf**2*st2*(ct*cx*sf + cf*sx)**2 +
            cf*ct*cx*s55*st2*(cf*ct*cx - sf*sx) - cf*s66*sf*st2*(ct*cx*sf + cf*sx)*(cf*ct*cx - sf*sx) -
            ct**2*s13*(cf*ct*cx - sf*sx)**2 - cf**2*s11*st2*(cf*ct*cx - sf*sx)**2 - s12*sf**2*st2*(cf*ct*cx - sf*sx)**2)/
            (ct**4*s33 + 2*cf**2*ct**2*s13*st2 + cf**2*ct**2*s55*st2 + 2*ct**2*s23*sf**2*st2 + ct**2*s44*sf**2*st2 +
            cf**4*s11*st2*st2 + 2*cf**2*s12*sf**2*st2*st2 + cf**2*s66*sf**2*st2*st2 + s22*sf**4*st2*st2)
        )


def _stationary_angles(coefficients):
    """Find real stationary axes from coefficients in ascending powers of tan(theta)."""
    scale = np.max(np.abs(coefficients))
    if scale == 0:
        # An identically zero derivative means every direction is equivalent.
        yield 0.0
        return

    # For p(t) = sum p_i t^i and v = (1, t, ..., t^(n-1)), the last row
    # of A v = t B v reads -sum_{i<n} p_i t^i = p_n t^n. Keep the full
    # degree and solve for t = y/x in homogeneous coordinates. This avoids
    # dividing by a tiny p_n and includes the y axis (x = 0) when p_n = 0.
    p = np.asarray(coefficients) / scale
    n = len(p) - 1
    A = np.eye(n, k=1)
    A[-1] = -p[:-1]
    B = np.eye(n)
    B[-1, -1] = p[-1]
    y, x = linalg.eigvals(A, B, homogeneous_eigvals=True)
    for yi, xi in zip(y, x):
        # Allow for roundoff near repeated real roots.
        if abs(yi.imag) <= 1e-7 * math.hypot(yi.real, xi.real):
            yield math.atan2(yi.real, xi.real)


def _in_plane_extrema(func, angles):
    """Evaluate the original directional function at the candidate axes."""
    points = []
    for angle in angles:
        theta = angle % math.pi
        points.append(Extremum((theta,), float(func(theta))))
    return Extrema(min(points, key=lambda p: p.value), max(points, key=lambda p: p.value))


class Elastic2D:
    """In-plane elastic tensor from a 3 by 3 stiffness matrix in N/m."""

    def __init__(self, s):
        self.CVoigt, self.SVoigt = _voigt_matrices(s, 3)

        # Store the important components
        self.s11 = self.SVoigt[0][0]
        self.s12 = self.SVoigt[0][1]
        self.s16 = self.SVoigt[0][2]
        self.s22 = self.SVoigt[1][1]
        self.s26 = self.SVoigt[1][2]
        self.s66 = self.SVoigt[2][2]
        return

    def is2D(self):
        return True

    def young(self, theta):
        """In-plane Young's modulus at angle theta from the x axis, in radians."""
        ct = math.cos(theta)
        st = math.sin(theta)

        return 1/(self.s11*ct**4 + self.s22*st**4 + 2*self.s16*ct**3*st + 2*self.s26*ct*st**3 + (2*self.s12+self.s66)*ct**2*st**2)

    def shear(self, theta):
        """In-plane shear modulus at angle theta from the x axis, in radians."""
        ct = math.cos(theta)
        st = math.sin(theta)

        calc = ((self.s11 + self.s22 - 2*self.s12)*ct**2*st**2
                + self.s66/4*(ct**4 + st**4 - 2*st**2*ct**2)
                + self.s16*(st**3*ct - ct**3*st)
                + self.s26*(ct**3*st - st**3*ct))
        return 1 / (4 * calc)

    def poisson(self, theta):
        """In-plane Poisson's ratio at angle theta from the x axis, in radians."""
        ct = math.cos(theta)
        st = math.sin(theta)

        num = ((self.s11 + self.s22 - self.s66)*ct**2*st**2
               + self.s12*(ct**4 + st**4)
               + self.s16*(st**3*ct - ct**3*st)
               + self.s26*(ct**3*st - st**3*ct))
        denom = ((2*self.s12 + self.s66)*ct**2*st**2
                 + self.s11*ct**4 + self.s22*st**4
                 + 2*self.s16*ct**3*st
                 + 2*self.s26*st**3*ct)
        return -num/denom

    def young_extrema(self) -> Extrema:
        """Find the in-plane extrema of Young's modulus over theta."""
        # With t = tan(theta), factor cos(theta)^4 out of the longitudinal
        # compliance. Then E = (1 + t^2)^2 / P(t), where
        # P = s11 + 2 s16 t + (2 s12 + s66) t^2 + 2 s26 t^3 + s22 t^4.
        # For a stable tensor P > 0. Setting dE/dt = 0 gives the quartic
        # ((1 + t^2) P' - 4t P) / 2 = 0, as the fifth powers cancel.
        cross = 2*self.s12 + self.s66
        coeff = [self.s16, cross - 2*self.s11, 3*(self.s26 - self.s16),
                 2*self.s22 - cross, -self.s26]
        return _in_plane_extrema(self.young, _stationary_angles(coeff))

    def shear_extrema(self) -> Extrema:
        """Find the in-plane extrema of shear modulus over theta."""
        # With x = cos(theta), y = sin(theta), use 4 x^2 y^2 = (1 - cos(4 theta))/2
        # and 4 xy (x^2 - y^2) = sin(4 theta). The shear compliance becomes
        # 1/G = s66 + k/2 - (k/2) cos(4 theta) + (s26 - s16) sin(4 theta).
        # Writing this as A + R cos(4 theta - phase) gives G_min = 1/(A+R)
        # at phase/4 and G_max = 1/(A-R) a further pi/4 away. Evaluate G
        # directly at both angles to avoid cancellation in A-R.
        k = self.s11 + self.s22 - 2*self.s12 - self.s66
        if k == 0 and self.s26 == self.s16:
            return _in_plane_extrema(self.shear, (0.0,))
        phase = math.atan2(self.s26 - self.s16, -k/2)
        return _in_plane_extrema(self.shear, (phase/4, (phase + math.pi)/4))

    def poisson_extrema(self) -> Extrema:
        """Find the in-plane extrema of Poisson's ratio over theta."""
        # With t = tan(theta), the Voigt vectors for unit longitudinal
        # and transverse stresses are u = (1, t^2, t) and v = (t^2, 1, -t),
        # both divided by 1+t^2. The common factors cancel in the ratio
        # nu = -(v^T S u)/(u^T S u) = -N(t)/P(t), with P as in young_extrema.
        # Thus dnu/dt = (N P' - P N') / P^2. The seventh powers cancel.
        # Rescale both strains together before multiplying coefficients.
        P = np.array([self.s11, 2*self.s16, 2*self.s12 + self.s66, 2*self.s26, self.s22])
        N = np.array([self.s12, self.s26 - self.s16, self.s11 + self.s22 - self.s66,
                      self.s16 - self.s26, self.s12])
        scale = np.max(np.abs(P))
        P /= scale
        N /= scale

        # Combine the (i,j) and (j,i) terms of N P' - P N' at degree i+j-1.
        coeff = np.zeros(7)
        for i in range(1, 5):
            for j in range(i):
                coeff[i+j-1] += (i-j) * (P[i]*N[j] - N[i]*P[j])
        return _in_plane_extrema(self.poisson, _stationary_angles(coeff))

    def eigenvalues(self):
        return np.linalg.eigvalsh(self.CVoigt)
