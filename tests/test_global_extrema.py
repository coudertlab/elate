import numpy as np
import pytest
from numpy.testing import assert_allclose

from ELATE import Elastic, Elastic2D, ElasticOrtho, Extrema, Extremum, from_matrix
from ELATE.elastic import loading_direction
from ELATE.refdata import examples_2D, examples_3D


def check_extrema(result, func, n_angles, expected):
    assert isinstance(result, Extrema)
    assert result.minimum.value <= result.maximum.value
    for point, target in zip(result, expected):
        assert isinstance(point, Extremum)
        assert len(point.angles) == n_angles
        assert_allclose(point.value, target, rtol=1e-8)
        assert_allclose(func(*point.angles), point.value, rtol=1e-12, atol=1e-12)


# Reference values from independent multistart optimization with Elasticipy.
@pytest.mark.parametrize("implementation", [Elastic, ElasticOrtho])
def test_loading_extrema(implementation):
    tensor = implementation(examples_3D["MIL-53"])
    check_extrema(tensor.young_extrema(), tensor.young, 2, (0.8989675871065, 94.718189475))
    check_extrema(tensor.compressibility_extrema(), tensor.linear_compressibility, 2,
                  (-257.706556611, 445.427633630))


@pytest.mark.parametrize("i, j, k", [(0, 1, 2), (1, 2, 0), (2, 0, 1)])
def test_orthorhombic_young_competing_maxima(i, j, k):
    # In the ij plane, t = n_j^2 gives 1/E = 1 - t + 3t^2 with minimum
    # 11/12 at t = 1/6. The old grid search picked the slightly worse
    # local maximum of E along k, where 1/E = 0.917.
    s = np.full(6, 3.)
    # Voigt index 3 + k corresponds to shear in the ij plane.
    s[i], s[k], s[3 + k] = 1., 0.917, 1.
    tensor = ElasticOrtho(np.diag(1 / s))
    result = tensor.young_extrema()
    check_extrema(result, tensor.young, 2, (1/3, 12/11))
    u = np.square(loading_direction(*result.maximum.angles))
    assert_allclose(u[[i, j, k]], [5/6, 1/6, 0], atol=1e-12, rtol=0)


@pytest.mark.parametrize("sign", [1, -1])
def test_orthorhombic_young_interior_extremum(sign):
    # For u_i = n_i^2, 1/E = 5 +/- (u_1^2 + 2 u_2^2 + 4 u_3^2).
    # The bracket ranges from 4/7 at (4, 2, 1)/7 to 4 on the z axis.
    s = np.array([5 + sign, 5 + 2*sign, 5 + 4*sign, 10., 10., 10.])
    tensor = ElasticOrtho(np.diag(1 / s))
    result = tensor.young_extrema()
    expected = sorted([1 / (5 + sign * 4/7), 1 / (5 + sign * 4)])
    check_extrema(result, tensor.young, 2, expected)
    point = result.maximum if sign > 0 else result.minimum
    assert_allclose(np.square(loading_direction(*point.angles)), [4/7, 2/7, 1/7], rtol=1e-12)


def test_orthorhombic_young_singular_quadratic():
    # The xy edge is flat and the interior stationary points form a line
    # in squared coordinates. For t = n_z^2, 1/E = 1 - t + 2t^2.
    tensor = ElasticOrtho(np.diag([1., 1., 0.5, 1., 1., 0.5]))
    result = tensor.young_extrema()
    check_extrema(result, tensor.young, 2, (0.5, 8/7))
    assert_allclose(np.cos(result.maximum.angles[0])**2, 0.25, rtol=1e-12)


@pytest.mark.parametrize("sign, expected, projections", [
    (1, (2., 5.), (0., 1.)),
    (-1, (1., 4.), (1., 0.)),
])
def test_compressibility_repeated_eigenvalue(sign, expected, projections):
    # Each normal-shear coupling contributes half its Voigt value to B.
    # In TPa^-1, B has diagonal 3 and off-diagonal entries +/-1. Changing
    # the sign swaps the extrema along [111] and in its perpendicular plane.
    compliance = 3 * np.eye(6)
    compliance[:3, 3:] = compliance[3:, :3] = sign * 2 * np.eye(3)
    tensor = Elastic(np.linalg.inv(compliance / 1000))
    result = tensor.compressibility_extrema()
    check_extrema(result, tensor.linear_compressibility, 2, expected)
    axis = np.ones(3) / np.sqrt(3)
    for point, projection in zip(result, projections):
        assert_allclose(abs(axis @ loading_direction(*point.angles)), projection, atol=1e-12, rtol=0)


def test_compressibility_orthorhombic_tolerance():
    # The orthorhombic directional formula neglects the tiny yz shear.
    matrix = np.eye(6)
    matrix[0, 3] = matrix[3, 0] = 0.0009
    tensor = from_matrix(matrix)
    assert isinstance(tensor, ElasticOrtho)
    check_extrema(tensor.compressibility_extrema(), tensor.linear_compressibility, 2,
                  (1000., 1000. / (1 - 0.0009**2)))


# NSI has competing minima, while K2TeO3 needs tight local convergence.
@pytest.mark.parametrize("implementation, name, property_name, expected", [
    (Elastic, "NSI", "poisson", (-0.0124644935484, 0.742866659392)),
    (Elastic, "quartz", "shear", (29.492559386, 68.417393508)),
    (Elastic, "K2TeO3", "shear", (11.550510257, 16.449489743)),
    (ElasticOrtho, "FAU", "poisson", (0.301702961243, 0.420622278603)),
    (ElasticOrtho, "MIL-53", "shear", (0.351077683931, 39.52)),
])
def test_transverse_global_extrema(implementation, name, property_name, expected):
    tensor = implementation(examples_3D[name])
    result = getattr(tensor, property_name + "_extrema")()
    check_extrema(result, getattr(tensor, property_name), 3, expected)


@pytest.mark.parametrize("implementation", [Elastic2D, Elastic, ElasticOrtho])
def test_isotropic_extrema(implementation):
    # G = 3 and nu = -1/4. Every direction is optimal.
    if implementation is Elastic2D:
        tensor = Elastic2D([[4.8, -1.2, 0], [-1.2, 4.8, 0], [0, 0, 3]])
        n_loading, n_transverse = 1, 1
    else:
        matrix = 3 * np.eye(6)
        matrix[:3, :3] = 6 * np.eye(3) - 1
        tensor = implementation(matrix)
        n_loading, n_transverse = 2, 3
        check_extrema(tensor.compressibility_extrema(), tensor.linear_compressibility, 2,
                      (1000 / 3, 1000 / 3))
    check_extrema(tensor.young_extrema(), tensor.young, n_loading, (4.5, 4.5))
    check_extrema(tensor.shear_extrema(), tensor.shear, n_transverse, (3, 3))
    check_extrema(tensor.poisson_extrema(), tensor.poisson, n_transverse, (-0.25, -0.25))


def test_in_plane_competing_extrema():
    # Both axes are local maxima of E and local minima of nu. A 100-point
    # grid on [0, pi] includes x but misses y, the better of the two.
    tensor = Elastic2D([[1, -0.25, 0], [-0.25, 1.0001, 0], [0, 0, 0.25]])
    stiffest = tensor.young_extrema().maximum
    most_auxetic = tensor.poisson_extrema().minimum
    assert_allclose([stiffest.value, most_auxetic.value], [1.0001 - 0.25**2, -0.25], rtol=1e-12)
    for point in (stiffest, most_auxetic):
        assert_allclose(point.angles, (np.pi / 2,), atol=1e-12, rtol=0)


@pytest.mark.parametrize("alpha", [0., 1e-9, 0.37, np.pi / 4])
def test_rotated_in_plane_extrema(alpha):
    # Rotate the compliance diag(1, 2, 1) using the engineering shear convention.
    c, s = np.cos(alpha), np.sin(alpha)
    rotation = np.array([[c*c, s*s, -c*s],
                         [s*s, c*c, c*s],
                         [2*c*s, -2*c*s, c*c - s*s]])
    tensor = Elastic2D(np.linalg.inv(rotation @ np.diag([1., 2., 1.]) @ rotation.T))

    # In the original axes, u = sin(theta)^2 gives 1/E = 1 - u + 2u^2,
    # 1/G = 1 + 8u(1-u) and nu = -2u(1-u) E. Compare u after undoing
    # the rotation, since several symmetry-related angles can be optimal.
    def u(point):
        return np.sin(point.angles[0] - alpha)**2

    young = tensor.young_extrema()
    shear = tensor.shear_extrema()
    poisson = tensor.poisson_extrema()
    check_extrema(young, tensor.young, 1, (0.5, 8/7))
    check_extrema(shear, tensor.shear, 1, (1/3, 1.))
    assert_allclose([point.value for point in poisson], [-2 / (1 + 2*np.sqrt(2)), 0], rtol=1e-12, atol=1e-12)
    assert_allclose([u(young.minimum), u(young.maximum)], [1., 0.25], rtol=1e-12)
    assert_allclose(u(shear.minimum), 0.5, rtol=1e-12)
    assert_allclose(u(poisson.minimum), np.sqrt(2) - 1, rtol=1e-12)
    for point in (shear.maximum, poisson.maximum):
        assert_allclose(u(point) * (1 - u(point)), 0, atol=1e-12)


def test_in_plane_constant_properties():
    # A zero derivative polynomial is possible even for an anisotropic material.
    tensor = Elastic2D(np.diag([1., 1/3, 1/4]))
    check_extrema(tensor.young_extrema(), tensor.young, 1, (1/3, 1.))
    check_extrema(tensor.shear_extrema(), tensor.shear, 1, (0.25, 0.25))
    check_extrema(tensor.poisson_extrema(), tensor.poisson, 1, (0., 0.))


@pytest.mark.parametrize("factor", [1e-180, 1e180])
def test_in_plane_poisson_scale_invariance(factor):
    # Unscaled products of the two quartics would overflow or underflow.
    tensor = Elastic2D(examples_2D["Pd2O6Se2"])
    scaled = Elastic2D(tensor.CVoigt * factor)
    for point, expected in zip(scaled.poisson_extrema(), tensor.poisson_extrema()):
        assert_allclose(point.value, expected.value, rtol=1e-12)
        assert_allclose(point.angles, expected.angles, rtol=1e-12)
