from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from math import pi

import pytest
from numpy.testing import assert_allclose

from ELATE import Bounds, elate, from_matrix, sample_polar, sample_surface
from ELATE.refdata import examples_3D


@pytest.mark.parametrize("minimum, maximum, expected", [
    (-0.3, -0.1, (-0.3, 0, -0.1)),
    (-0.2, 0.4, (-0.2, 0, 0.4)),
    (0.1, 0.4, (0, 0.1, 0.4)),
])
def test_poisson_plots_split_only_the_minimum(monkeypatch, minimum, maximum, expected):
    bounds = Bounds(minimum, maximum, 0, pi / 2)
    tensor = from_matrix(examples_3D["MIL-53"])
    monkeypatch.setattr(tensor, "poisson_bounds", lambda theta, phi: bounds)

    # At zero polar angle the signed radius is x in the xy plot and z in 3D.
    curves = sample_polar(tensor, "poisson", npoints=3)
    surfaces = sample_surface(tensor, "poisson", npoints=3)
    branches = ("negative_minimum", "positive_minimum", "maximum")
    assert_allclose([curves[key].x[0] for key in branches], expected)
    assert_allclose([surfaces[key].z[0, 0] for key in branches], expected)


def test_shear_surface_labels(monkeypatch):
    monkeypatch.setattr(elate, "sample_surface", partial(sample_surface, npoints=3))
    with redirect_stdout(StringIO()):
        page = elate.plot3D(examples_3D["MIL-53"], "MIL-53", "shear")
    assert "'G'+'min'.sub()+' = 7.2GPa," in page
    assert "'G'+'max'.sub()+' = 39.5GPa," in page
