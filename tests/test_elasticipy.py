from math import acos, cos, pi, sqrt

import numpy as np
import pytest
from elasticipy.spherical_function import sph2cart
from elasticipy.tensors.elasticity import StiffnessTensor
from elasticipy.tensors.stress_strain import StressTensor
from numpy.testing import assert_allclose
from scipy.optimize import minimize_scalar

from ELATE import Bounds, Elastic, ElasticOrtho
from ELATE.elastic import loading_direction, transverse_direction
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
    assert_allclose(loading_direction(theta, phi), u[0], atol=1e-14, rtol=0)
    assert_allclose(transverse_direction(theta, phi, chi), v[0], atol=1e-14, rtol=0)


@pytest.mark.parametrize("name, implementation", TENSORS)
@pytest.mark.parametrize("theta, phi, chi", DIRECTIONS)
def test_directional_properties_against_elasticipy(name, implementation, theta, phi, chi):
    tensor = implementation(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Elasticipy takes the azimuth first. Its transverse angle runs from
    # e_phi towards e_theta, whereas ELATE measures chi from e_theta towards e_phi.
    psi = pi / 2 - chi

    young = reference.Young_modulus.eval_spherical(phi, theta)
    assert_allclose(tensor.young(theta, phi), young, rtol=1e-10)
    assert_allclose(tensor.shear(theta, phi, chi), reference.shear_modulus.eval_spherical(phi, theta, psi), rtol=1e-10)
    assert_allclose(tensor.poisson(theta, phi, chi), reference.Poisson_ratio.eval_spherical(phi, theta, psi), rtol=1e-10)

    # ELATE reports linear compressibility in TPa^-1 for stiffnesses in GPa.
    lc = 1000 * reference.linear_compressibility.eval_spherical(phi, theta)
    assert_allclose(tensor.linear_compressibility(theta, phi), lc, rtol=1e-10)


@pytest.mark.parametrize("name", ORTHO_EXAMPLES)
def test_orthorhombic_young_extrema_against_elasticipy(name):
    tensor = ElasticOrtho(examples_3D[name])
    young = StiffnessTensor(tensor.CVoigt).Young_modulus
    for point, expected in zip(tensor.young_extrema(), (young.min()[0], young.max()[0])):
        assert_allclose(point.value, expected, rtol=1e-8)
        # Equivalent axes can differ between the two implementations.
        assert_allclose(young.eval(loading_direction(*point.angles)), point.value, rtol=1e-12)


@pytest.mark.parametrize("name, implementation", TENSORS)
def test_compressibility_extrema_against_elasticipy(name, implementation):
    tensor = implementation(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Apply 1 GPa of hydrostatic pressure. The principal contractions
    # give the principal compressibilities after conversion to TPa^-1.
    strain = reference.inv() * StressTensor(-np.eye(3))
    beta = -1000 * strain.principal_strains()
    for point, expected in zip(tensor.compressibility_extrema(), (beta.min(), beta.max())):
        assert_allclose(point.value, expected, rtol=1e-12)
        # Check the principal direction without assuming a sign or a
        # particular choice of basis for repeated principal strains.
        n = np.array(loading_direction(*point.angles))
        assert_allclose(-1000 * (strain.matrix @ n), point.value * n, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("implementation", [Elastic, ElasticOrtho])
def test_directional_keyword_arguments(implementation):
    tensor = implementation(examples_3D["MIL-53"])
    theta, phi, chi = 0.37, 1.24, 0.63
    for prop in (tensor.young, tensor.linear_compressibility):
        assert prop(phi=phi, theta=theta) == prop(theta, phi)
    for prop in (tensor.shear, tensor.poisson):
        assert prop(chi=chi, phi=phi, theta=theta) == prop(theta, phi, chi)


@pytest.mark.parametrize("name", examples_3D)
def test_averages_against_elasticipy(name):
    tensor = Elastic(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Each average is isotropic, so any orthogonal pair of directions will do.
    x, y = [1, 0, 0], [0, 1, 0]
    averages = tensor.averages()
    for actual, expected in (
        (averages.voigt, reference.Voigt_average()),
        (averages.reuss, reference.Reuss_average()),
        (averages.hill, reference.Hill_average()),
    ):
        assert_allclose(actual.bulk, expected.bulk_modulus, rtol=1e-10)
        assert_allclose(actual.young, expected.Young_modulus.eval(x), rtol=1e-10)
        assert_allclose(actual.shear, expected.shear_modulus.eval(x, y), rtol=1e-10)
        assert_allclose(actual.poisson, expected.Poisson_ratio.eval(x, y), rtol=1e-10)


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


def check_bounds(func, bounds):
    assert isinstance(bounds, Bounds)
    expected = numerical_extrema(func)
    assert_allclose([bounds.minimum, bounds.maximum], expected, rtol=1e-10, atol=1e-12)

    # Equivalent axes and flat extrema need not give the same angles as SciPy.
    assert abs(cos(bounds.chi_max - bounds.chi_min)) < 1e-12
    assert_allclose([func(bounds.chi_min), func(bounds.chi_max)], expected, rtol=1e-10, atol=1e-12)


def check_transverse_extrema(tensor, theta, phi):
    reference = StiffnessTensor(tensor.CVoigt)
    shear = reference.shear_modulus
    poisson = reference.Poisson_ratio

    def g(angle):
        return shear.eval_spherical(phi, theta, pi / 2 - angle)

    def nu(angle):
        return poisson.eval_spherical(phi, theta, pi / 2 - angle)

    check_bounds(g, tensor.shear_bounds(theta, phi))
    check_bounds(nu, tensor.poisson_bounds(theta, phi))


@pytest.mark.parametrize("name, implementation", TENSORS)
@pytest.mark.parametrize("theta, phi, _chi", DIRECTIONS)
def test_transverse_extrema_against_elasticipy(name, implementation, theta, phi, _chi):
    tensor = implementation(examples_3D[name])
    check_transverse_extrema(tensor, theta, phi)


@pytest.mark.parametrize("implementation", [Elastic, ElasticOrtho])
def test_isotropic_transverse_extrema(implementation):
    # Isotropic with G = 3 and nu = -1/4. Even the maximum Poisson ratio is negative.
    matrix = 3 * np.eye(6)
    matrix[:3, :3] = 6 * np.eye(3) - 1
    tensor = Elastic(matrix)
    if implementation is ElasticOrtho:
        tensor = ElasticOrtho(tensor)
    check_transverse_extrema(tensor, 0.37, 1.24)
