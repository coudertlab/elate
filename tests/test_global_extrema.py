import numpy as np
import pytest
from numpy.testing import assert_allclose

from ELATE import Elastic, Elastic2D, ElasticOrtho, Extrema, Extremum
from ELATE.refdata import examples_3D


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
