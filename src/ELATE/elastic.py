# -*- coding: utf-8 -*-

import json
import math
from typing import NamedTuple

import numpy as np
from scipy import optimize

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


# Functions to minimize/maximize
def minimize(func, dim):
    """Minimize func(*angles) over two or three angles and return (angles, value)."""
    return _extrema(func, dim, (1,))[0]


def maximize(func, dim):
    """Maximize func(*angles) over two or three angles and return (angles, value)."""
    return _extrema(func, dim, (-1,))[0]


def minmax(func, dim):
    """Return the (angles, value) pairs for the minimum and maximum.

    Pass a function of (theta, phi) or (theta, phi, chi) and set dim to 2 or 3.
    For tensor.shear and tensor.poisson the two searches share one grid of
    loading directions. Both return all three angles, including chi.
    """
    return _extrema(func, dim, (1, -1))


def _extrema(func, dim, signs):
    # Minimize f for sign +1 and -f for sign -1.
    if dim not in (2, 3):
        raise ValueError("Expected two or three angles")

    # Use the analytical reduction only for the two known tensor methods.
    tensor = getattr(func, "__self__", None)
    if dim == 3 and isinstance(tensor, Elastic):
        if func == tensor.shear:
            return _transverse_search(tensor.shear_bounds, signs)
        if func == tensor.poisson:
            return _transverse_search(tensor.poisson_bounds, signs)

    # Retain the full grid search for other functions of two or three angles.
    def search(sign):
        def objective(x):
            return sign * func(*x)

        x0 = optimize.brute(objective, ((0, np.pi),) * dim, Ns=25 if dim == 2 else 20, finish=None)
        x, value = _refine(objective, x0)
        return x, sign * value

    return tuple(search(sign) for sign in signs)


def _refine(func, x0):
    # The default stopping criteria can miss shallow extrema.
    return optimize.fmin(func, x0, xtol=1e-6, ftol=1e-8, full_output=True, disp=False)[:2]


def _transverse_search(bounds, signs):
    """Optimize over (theta, phi), solving for chi at each loading direction."""
    # min over all three angles = min over loading directions of the transverse
    # minimum, and likewise for the maximum. Each call gives both bounds.
    angles, step = np.linspace(0, np.pi, 25, retstep=True)
    grid = [(theta, phi) for theta in angles for phi in angles]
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
        return np.append(x, chi), sign * value

    return tuple(search(sign) for sign in signs)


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


class Elastic:
    """
    An elastic tensor, along with methods to access it.

    It will raise a ValueError when the input is invalid, and a TypeError
    if the input is valid but corresponds to a 2D material.
    """

    def __init__(self, s):
        """Initialize the elastic tensor from a string"""

        # Argument can be a 6-line string, a list of list, or a string representation of the list of list

        # If the argument is JSON, decode it
        if isinstance(s, str):
            try:
                s = json.loads(s)
            except:
                pass

        if isinstance(s, np.ndarray) or isinstance(s, list):
            # If we already have a list or numpy array, fine
            mat = s
        elif isinstance(s, str):
            # Remove braces and pipes
            s = s.replace("|", " ").replace("(", " ").replace(")", " ")

            # Remove empty lines
            lines = [line for line in s.split('\n') if line.strip()]
            if len(lines) == 3:
                raise TypeError("is a 2D material")
            if len(lines) != 6:
                raise ValueError("should have three or six rows")

            # Convert to list of list of floats
            try:
                mat = [list(map(float, line.split())) for line in lines]
            except:
                raise ValueError("not all entries are numbers")
        else:
            raise ValueError("invalid argument as matrix")

        # Make it into a square matrix
        try:
            mat = np.array(mat)
        except:
            # Is it upper triangular?
            if list(map(len, mat)) == [6,5,4,3,2,1]:
                mat = [[0]*i + mat[i] for i in range(6)]
                mat = np.array(mat)
            if list(map(len, mat)) == [3,2,1]:
                mat = [[0]*i + mat[i] for i in range(3)]
                mat = np.array(mat)

            # Is it lower triangular?
            if list(map(len, mat)) == [1,2,3,4,5,6]:
                mat = [mat[i] + [0]*(5-i) for i in range(6)]
                mat = np.array(mat)
            if list(map(len, mat)) == [1,2,3]:
                mat = [mat[i] + [0]*(2-i) for i in range(3)]
                mat = np.array(mat)

        if not isinstance(mat, np.ndarray):
            raise ValueError("should be a square or triangular matrix")
        if mat.shape == (3,3):
            raise TypeError("is a 2D material")
        if mat.shape != (6,6):
            raise ValueError("should be a square or triangular matrix")

        # Check that is is symmetric, or make it symmetric
        if np.linalg.norm(np.tril(mat, -1)) == 0:
            mat = mat + np.triu(mat, 1).transpose()
        if np.linalg.norm(np.triu(mat, 1)) == 0:
            mat = mat + np.tril(mat, -1).transpose()
        if np.linalg.norm(mat - mat.transpose()) > 1e-3:
            raise ValueError("should be symmetric, or triangular")
        elif np.linalg.norm(mat - mat.transpose()) > 0:
            # It was almost symmetric: symmetrize it completely
            mat = 0.5 * (mat + mat.transpose())

        # Store it
        self.CVoigt = mat

        # Put it in a more useful representation
        try:
            self.SVoigt = np.linalg.inv(self.CVoigt)
        except:
            raise ValueError("matrix is singular")

        VoigtMat = [[0, 5, 4], [5, 1, 3], [4, 3, 2]]
        def SVoigtCoeff(p,q):
            return 1. / ((1+p//3)*(1+q//3))

        self.Smat = [[[[ SVoigtCoeff(VoigtMat[i][j], VoigtMat[k][l]) * self.SVoigt[VoigtMat[i][j]][VoigtMat[k][l]]
                         for i in range(3) ] for j in range(3) ] for k in range(3) ] for l in range(3) ]
        return

    def is2D(self):
        return False

    def isOrthorhombic(self):
        def iszero(x): return (abs(x) < 1.e-3)
        return (iszero(self.CVoigt[0][3]) and iszero(self.CVoigt[0][4]) and iszero(self.CVoigt[0][5])
                and iszero(self.CVoigt[1][3]) and iszero(self.CVoigt[1][4]) and iszero(self.CVoigt[1][5])
                and iszero(self.CVoigt[2][3]) and iszero(self.CVoigt[2][4]) and iszero(self.CVoigt[2][5])
                and iszero(self.CVoigt[3][4]) and iszero(self.CVoigt[3][5]) and iszero(self.CVoigt[4][5]))

    def isCubic(self):
        def iszero(x): return (abs(x) < 1.e-3)
        return (iszero(self.CVoigt[0][3]) and iszero(self.CVoigt[0][4]) and iszero(self.CVoigt[0][5])
                and iszero(self.CVoigt[1][3]) and iszero(self.CVoigt[1][4]) and iszero(self.CVoigt[1][5])
                and iszero(self.CVoigt[2][3]) and iszero(self.CVoigt[2][4]) and iszero(self.CVoigt[2][5])
                and iszero(self.CVoigt[3][4]) and iszero(self.CVoigt[3][5]) and iszero(self.CVoigt[4][5])
                and iszero(self.CVoigt[0][0] - self.CVoigt[1][1]) and iszero(self.CVoigt[0][0] - self.CVoigt[2][2])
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

    def averages(self):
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

        return [ [KV, 1/(1/(3*GV) + 1/(9*KV)), GV, (1 - 3*GV/(3*KV+GV))/2],
                 [KR, 1/(1/(3*GR) + 1/(9*KR)), GR, (1 - 3*GR/(3*KR+GR))/2],
                 [KH, 1/(1/(3*GH) + 1/(9*KH)), GH, (1 - 3*GH/(3*KH+GH))/2] ]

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


class ElasticOrtho(Elastic):
    """An elastic tensor, for the specific case of an orthorhombic system"""

    def __init__(self, arg):
        """Initialize from a matrix, or from an Elastic object"""
        if isinstance(arg, str):
            Elastic.__init__(self, arg)
        elif isinstance(arg, Elastic):
            self.CVoigt = arg.CVoigt
            self.SVoigt = arg.SVoigt
            self.Smat = arg.Smat
        else:
            raise TypeError("ElasticOrtho constructor argument should be string or Elastic object")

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


class Elastic2D:
    """Elastic tensor for 2D material, along with methods to access it"""

    def __init__(self, s):
        """Initialize the elastic tensor from a string"""

        # Argument can be a 3-line string, a list of list, or a string representation of the list of list
        try:
            if isinstance(json.loads(s), list):
                s = json.loads(s)
        except:
            pass

        if isinstance(s, str):
            # Remove braces and pipes
            s = s.replace("|", " ").replace("(", " ").replace(")", " ")

            # Remove empty lines
            lines = [line for line in s.split('\n') if line.strip()]
            if len(lines) != 3:
                raise ValueError("should have three rows")

            # Convert to float
            try:
                mat = [list(map(float, line.split())) for line in lines]
            except:
                raise ValueError("not all entries are numbers")
        elif isinstance(s, list):
            # If we already have a list, simply use it
            mat = s
        else:
            raise ValueError("invalid argument as matrix")

        # Make it into a square matrix
        try:
            mat = np.array(mat)
        except:
            # Is it upper triangular?
            if list(map(len, mat)) == [3,2,1]:
                mat = [ [0]*i + mat[i] for i in range(3) ]
                mat = np.array(mat)

            # Is it lower triangular?
            if list(map(len, mat)) == [1,2,3]:
                mat = [ mat[i] + [0]*(2-i) for i in range(3) ]
                mat = np.array(mat)

        if not isinstance(mat, np.ndarray):
            raise ValueError("should be a square or triangular matrix")
        if mat.shape != (3,3):
            raise ValueError("should be a square or triangular matrix")

        # Check that is is symmetric, or make it symmetric
        if np.linalg.norm(np.tril(mat, -1)) == 0:
            mat = mat + np.triu(mat, 1).transpose()
        if np.linalg.norm(np.triu(mat, 1)) == 0:
            mat = mat + np.tril(mat, -1).transpose()
        if np.linalg.norm(mat - mat.transpose()) > 1e-3:
            raise ValueError("should be symmetric, or triangular")
        elif np.linalg.norm(mat - mat.transpose()) > 0:
            mat = 0.5 * (mat + mat.transpose())

        # Store it
        self.CVoigt = mat

        # Put it in a more useful representation
        try:
            self.SVoigt = np.linalg.inv(self.CVoigt)
        except:
            raise ValueError("matrix is singular")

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

    def eigenvalues(self):
        return np.linalg.eigvalsh(self.CVoigt)
