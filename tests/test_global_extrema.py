import pytest
from numpy.testing import assert_allclose

from ELATE import Elastic, ElasticOrtho
from ELATE.elastic import maximize, minimize, minmax
from ELATE.refdata import examples_3D


# Reference values from independent multistart optimization with Elasticipy.
# NSI has competing minima, while K2TeO3 needs tight local convergence.
@pytest.mark.parametrize("name, property_name, search, dim, expected", [
    ("MIL-53", "linear_compressibility", minimize, 2, -257.706556611),
    ("MIL-53", "young", maximize, 2, 94.718189475),
    ("NSI", "poisson", minimize, 3, -0.0124644935484),
    ("NSI", "poisson", maximize, 3, 0.742866659392),
    ("K2TeO3", "shear", maximize, 3, 16.449489743),
])
def test_global_extrema(name, property_name, search, dim, expected):
    func = getattr(Elastic(examples_3D[name]), property_name)
    angles, value = search(func, dim)
    assert_allclose(value, expected, rtol=1e-8)
    assert_allclose(func(*angles), value, rtol=1e-12)


@pytest.mark.parametrize("implementation, name, property_name, expected", [
    (Elastic, "NSI", "poisson", (-0.0124644935484, 0.742866659392)),
    (Elastic, "quartz", "shear", (29.492559386, 68.417393508)),
    (ElasticOrtho, "FAU", "poisson", (0.301702961243, 0.420622278603)),
    (ElasticOrtho, "MIL-53", "shear", (0.351077683931, 39.52)),
])
def test_transverse_global_extrema(implementation, name, property_name, expected):
    func = getattr(implementation(examples_3D[name]), property_name)
    minimum, maximum = minmax(func, 3)
    for (angles, value), target in zip((minimum, maximum), expected):
        assert len(angles) == 3
        assert_allclose(value, target, rtol=1e-8)
        assert_allclose(func(*angles), value, rtol=1e-12)


def test_generic_three_angle_search():
    # An arbitrary function need not have the same dependence on chi.
    def objective(theta, phi, chi):
        return (theta - 1)**2 + (phi - 2)**2 + (chi - 0.5)**2

    angles, value = minimize(objective, 3)
    assert_allclose(angles, [1, 2, 0.5], atol=1e-6)
    assert_allclose(value, 0, atol=1e-12)


def test_invalid_dimension():
    with pytest.raises(ValueError):
        minimize(sum, 4)
