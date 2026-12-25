from math import pi

import pytest
from numpy.testing import assert_allclose

from ELATE import Bounds, elate


@pytest.mark.parametrize("minimum, maximum, expected", [
    (-0.3, -0.1, (-0.3, 0, -0.1)),
    (-0.2, 0.4, (-0.2, 0, 0.4)),
    (0.1, 0.4, (0, 0.1, 0.4)),
])
def test_poisson_plots_split_only_the_minimum(monkeypatch, minimum, maximum, expected):
    bounds = Bounds(minimum, maximum, 0, pi / 2)
    curves, surfaces = [], []

    # At zero polar angle the signed radius is x in the xy plot and z in 3D.
    def curve(x, y, suffix):
        curves.append(x[0])

    def surface(x, y, z, text, color, opacity):
        surfaces.append(z[0][0])

    monkeypatch.setattr(elate, "writePolarPlotData", curve)
    monkeypatch.setattr(elate, "write3DPlotData", surface)
    elate.makePolarPlot3(lambda angle: bounds, 1, npoints=3)
    elate.make3DPlot3(lambda theta, phi: bounds, "Poisson's ratio", npoints=3)
    assert_allclose(curves, expected)
    assert_allclose(surfaces, expected)


def test_shear_surface_labels(monkeypatch):
    labels = []

    def surface(x, y, z, text, color, opacity=1):
        labels.append(text[0][0])

    monkeypatch.setattr(elate, "write3DPlotData", surface)
    elate.make3DPlot2(lambda theta, phi: Bounds(3.5, 7.5, 0, pi / 2), npoints=3)
    assert "3.5GPa" in labels[0]
    assert "7.5GPa" in labels[1]
