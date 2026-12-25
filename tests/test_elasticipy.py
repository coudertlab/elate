from math import acos, cos, pi, sqrt

import numpy as np
import pytest
from elasticipy.spherical_function import sph2cart
from elasticipy.tensors.elasticity import StiffnessTensor
from numpy.testing import assert_allclose
from scipy.optimize import minimize_scalar

from ELATE import Elastic, ElasticOrtho
from ELATE.elastic import dirVec, dirVec1, dirVec2
from ELATE.refdata import examples_3D


# Keep the expected ElasticOrtho cases independent of isOrthorhombic().
ORTHO_EXAMPLES = ("FAU", "MIL-53", "ZnO", "TiO2")

TENSORS = (
    [(name, Elastic) for name in examples_3D] +
    [(name, ElasticOrtho) for name in ORTHO_EXAMPLES]
)

DIRECTIONS = [
    pytest.param(pi / 2, 0, pi / 2, id="x-y"),
    pytest.param(pi / 2, pi / 2, 0, id="y-z"),
    pytest.param(0, 0, 0, id="z-x"),
    pytest.param(0, 0, pi / 2, id="z-y"),
    pytest.param(acos(1 / sqrt(3)), pi / 4, pi / 2, id="111"),
    pytest.param(0.37, 1.24, 0.63, id="oblique-1"),
    pytest.param(1.13, 2.71, 2.08, id="oblique-2"),
    pytest.param(2.31, 5.12, 1.94, id="oblique-3"),
]


@pytest.mark.parametrize("theta, phi, chi", DIRECTIONS)
def test_direction_vectors_against_elasticipy(theta, phi, chi):
    u, v = sph2cart(phi, theta, pi / 2 - chi)
    assert_allclose(dirVec(theta, phi), u[0], atol=1e-14, rtol=0)
    assert_allclose(dirVec1(theta, phi, chi), u[0], atol=1e-14, rtol=0)
    assert_allclose(dirVec2(theta, phi, chi), v[0], atol=1e-14, rtol=0)


@pytest.mark.parametrize("name, implementation", TENSORS)
@pytest.mark.parametrize("theta, phi, chi", DIRECTIONS)
def test_directional_properties_against_elasticipy(name, implementation, theta, phi, chi):
    tensor = implementation(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Elasticipy takes the azimuth first. Its transverse angle runs from
    # e_phi towards e_theta, whereas ELATE measures chi from e_theta towards e_phi.
    direction = (theta, phi)
    angles = (theta, phi, chi)
    psi = pi / 2 - chi

    young = reference.Young_modulus.eval_spherical(phi, theta)
    assert_allclose(tensor.Young(direction), young, rtol=1e-10)
    assert_allclose(tensor.Young_2(theta, phi), young, rtol=1e-10)
    assert_allclose(tensor.shear(angles), reference.shear_modulus.eval_spherical(phi, theta, psi), rtol=1e-10)
    assert_allclose(tensor.Poisson(angles), reference.Poisson_ratio.eval_spherical(phi, theta, psi), rtol=1e-10)

    # ELATE reports linear compressibility in TPa^-1 for stiffnesses in GPa.
    lc = 1000 * reference.linear_compressibility.eval_spherical(phi, theta)
    assert_allclose(tensor.LC(direction), lc, rtol=1e-10)
    assert_allclose(tensor.LC_2(theta, phi), lc, rtol=1e-10)


@pytest.mark.parametrize("name", examples_3D)
def test_averages_against_elasticipy(name):
    tensor = Elastic(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Each average is isotropic, so any orthogonal pair of directions will do.
    x, y = [1, 0, 0], [0, 1, 0]
    expected = []
    for avg in (reference.Voigt_average(), reference.Reuss_average(), reference.Hill_average()):
        expected.append([
            avg.bulk_modulus,
            avg.Young_modulus.eval(x),
            avg.shear_modulus.eval(x, y),
            avg.Poisson_ratio.eval(x, y),
        ])

    assert_allclose(tensor.averages(), expected, rtol=1e-10)


def numerical_extrema(func):
    """Scan one period and refine both extrema independently of ELATE."""
    angles, step = np.linspace(0, pi, 16, endpoint=False, retstep=True)
    samples = [func(angle) for angle in angles]

    def refine(index, sign):
        # Extend across 0 or pi when necessary. The transverse axis is periodic.
        center = angles[index]
        result = minimize_scalar(lambda angle: sign * func(angle),
                                 bounds=(center - step, center + step),
                                 method="bounded", options={"xatol": 1e-11})
        assert result.success, result.message
        return sign * result.fun

    return refine(np.argmin(samples), 1), refine(np.argmax(samples), -1)


def check_extremal_angles(func, angles, expected):
    # Equivalent axes and flat extrema need not give the same angles as SciPy.
    chi_min, chi_max = angles
    assert abs(cos(chi_max - chi_min)) < 1e-12
    assert_allclose([func(chi_min), func(chi_max)], expected, rtol=1e-10, atol=1e-12)


def check_transverse_extrema(tensor, theta, phi, chi):
    reference = StiffnessTensor(tensor.CVoigt)
    shear = reference.shear_modulus
    poisson = reference.Poisson_ratio

    def g(angle):
        return shear.eval_spherical(phi, theta, pi / 2 - angle)

    def nu(angle):
        return poisson.eval_spherical(phi, theta, pi / 2 - angle)

    # The 3D plots supply initial guesses. The reference search ignores them.
    guesses = (chi, (chi + pi / 2) % pi)
    expected_g = numerical_extrema(g)
    shear_3d = tensor.shear3D(theta, phi, *guesses)
    assert_allclose(tensor.shear2D((theta, phi)), expected_g, rtol=1e-10)
    assert_allclose(shear_3d[:2], expected_g, rtol=1e-10)
    check_extremal_angles(g, shear_3d[2:], expected_g)

    # The plots split negative and positive minima into separate surfaces.
    nu_min, nu_max = numerical_extrema(nu)
    expected_nu = (min(nu_min, 0), max(nu_min, 0), nu_max)
    poisson_3d = tensor.Poisson3D(theta, phi, *guesses)
    assert_allclose(tensor.Poisson2D((theta, phi)), expected_nu, rtol=1e-10, atol=1e-12)
    assert_allclose(poisson_3d[:3], expected_nu, rtol=1e-10, atol=1e-12)
    check_extremal_angles(nu, poisson_3d[3:], (nu_min, nu_max))


@pytest.mark.parametrize("name, implementation", TENSORS)
@pytest.mark.parametrize("theta, phi, chi", DIRECTIONS)
def test_transverse_extrema_against_elasticipy(name, implementation, theta, phi, chi):
    tensor = implementation(examples_3D[name])
    check_transverse_extrema(tensor, theta, phi, chi)


@pytest.mark.parametrize("implementation", [Elastic, ElasticOrtho])
def test_isotropic_transverse_extrema(implementation):
    # Isotropic with G = 3 and nu = -1/4. Even the maximum Poisson ratio is negative.
    matrix = 3 * np.eye(6)
    matrix[:3, :3] = 6 * np.eye(3) - 1
    tensor = Elastic(matrix)
    if implementation is ElasticOrtho:
        tensor = ElasticOrtho(tensor)
    check_transverse_extrema(tensor, 0.37, 1.24, 0.63)
