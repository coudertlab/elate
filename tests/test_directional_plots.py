from contextlib import redirect_stdout
from functools import partial
from io import StringIO

import pytest

from ELATE import elate
from ELATE.refdata import examples_2D, examples_3D


@pytest.mark.parametrize("matrix, nplots", [
    (examples_2D["phosphorene"], 3),
    (examples_3D["NSI"], 12),
])
def test_polar_plots(matrix, nplots):
    with redirect_stdout(StringIO()):
        page = elate.ELATE(matrix, "test")
    assert page.count("JXG.JSXGraph.initBoard(") == nplots


@pytest.mark.parametrize("job, plot", [("young", "make3DPlot"), ("lc", "make3DPlotPosNeg")])
def test_orthorhombic_surfaces(monkeypatch, job, plot):
    # Exercise the web entry point and the real sampler on a small grid.
    monkeypatch.setattr(elate, plot, partial(getattr(elate, plot), npoints=5))
    with redirect_stdout(StringIO()):
        page = elate.plot3D(examples_3D["MIL-53"], "MIL-53", job)
    assert "Plotly.newPlot(" in page
