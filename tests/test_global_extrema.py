import pytest
from numpy.testing import assert_allclose

from ELATE import Elastic
from ELATE.elastic import maximize, minimize
from ELATE.refdata import examples_3D


# Reference values from independent multistart optimization with Elasticipy.
# NSI needs a finer grid, while K2TeO3 needs tighter local convergence.
@pytest.mark.parametrize("name, property_name, search, dim, expected", [
    ("MIL-53", "LC", minimize, 2, -257.706556611),
    ("MIL-53", "Young", maximize, 2, 94.718189475),
    ("NSI", "Poisson", minimize, 3, -0.0124644935484),
    ("NSI", "Poisson", maximize, 3, 0.742866659392),
    ("K2TeO3", "shear", maximize, 3, 16.449489743),
])
def test_global_extrema(name, property_name, search, dim, expected):
    func = getattr(Elastic(examples_3D[name]), property_name)
    angles, value = search(func, dim)
    assert_allclose(value, expected, rtol=1e-8)
    assert_allclose(func(angles), value, rtol=1e-12)
