import re
from contextlib import redirect_stdout
from functools import partial
from io import StringIO

import numpy as np
import pytest

from ELATE import elate, from_matrix
from ELATE.refdata import examples_2D, examples_3D


@pytest.mark.parametrize("matrix, nplots", [
    (examples_2D["phosphorene"], 3),
    (examples_3D["NSI"], 12),
])
def test_polar_plots(matrix, nplots):
    with redirect_stdout(StringIO()):
        page = elate.ELATE(matrix, "test")
    assert page.count("JXG.JSXGraph.initBoard(") == nplots


@pytest.mark.parametrize("job, plot", [
    ("young", "make3DPlot"), ("lc", "make3DPlotPosNeg"),
    ("shear", "make3DPlot2"), ("poisson", "make3DPlot3"),
])
def test_orthorhombic_surfaces(monkeypatch, job, plot):
    # Exercise the web entry point and the real sampler on a small grid.
    monkeypatch.setattr(elate, plot, partial(getattr(elate, plot), npoints=5))
    with redirect_stdout(StringIO()):
        page = elate.plot3D(examples_3D["MIL-53"], "MIL-53", job)
    assert "Plotly.newPlot(" in page
    assert "var isOrtho = 1" in page


def test_numpy_matrix_in_plot_forms():
    matrix = from_matrix(examples_3D["FAU"]).CVoigt
    with redirect_stdout(StringIO()):
        page = elate.ELATE(matrix, "FAU")
    assert "var isOrtho = 1" in page
    inputs = re.findall(r'<textarea name="matrix"[^>]*>(.*?)</textarea>', page, re.S)
    assert len(inputs) == 4
    for data in inputs:
        np.testing.assert_array_equal(from_matrix(data).CVoigt, matrix)


def test_3d_plot_rejects_2d_input():
    with redirect_stdout(StringIO()):
        page = elate.plot3D(np.eye(3), "test", "young")
    assert "Invalid stiffness matrix" in page
    assert "Plotly.newPlot(" not in page
