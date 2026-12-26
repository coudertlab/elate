import math
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ELATE import ELATE, AnalysisResult, Averages, Extrema, Extremum, IsotropicModuli, analyze, from_matrix
from ELATE.refdata import examples_2D, examples_3D


def test_averages_unpacking_order():
    averages = from_matrix(examples_3D["MIL-53"]).averages()
    assert isinstance(averages, Averages)
    assert tuple(averages) == (averages.voigt, averages.reuss, averages.hill)
    for row in averages:
        assert isinstance(row, IsotropicModuli)
        assert tuple(row) == (row.bulk, row.young, row.shear, row.poisson)


@pytest.mark.parametrize("low, high, expected", [
    (2, 6, 3),
    (-0.4, -0.2, 0.5),
    (-1, 1, math.inf),
    (0, 1, math.inf),
    (-1, 0, math.inf),
])
def test_anisotropy(low, high, expected):
    extrema = Extrema(Extremum((0.,), low), Extremum((1.,), high))
    assert extrema.anisotropy == expected


@pytest.mark.parametrize("name", ["phosphorene", "Pd2O6Se2", "MIL-53", "FAU", "NSI"])
def test_analysis(name):
    in_plane = name in examples_2D
    tensor = from_matrix(examples_2D[name] if in_plane else examples_3D[name])
    result = analyze(tensor)
    assert isinstance(result, AnalysisResult)
    assert result.dimension == (2 if in_plane else 3)
    assert result.stable
    assert_allclose(result.eigenvalues, tensor.eigenvalues())

    properties = [(result.young, tensor.young), (result.shear, tensor.shear),
                  (result.poisson, tensor.poisson)]
    if in_plane:
        assert result.averages is None
        assert result.compressibility is None
    else:
        assert result.averages == tensor.averages()
        properties.append((result.compressibility, tensor.linear_compressibility))

    for extrema, evaluate in properties:
        assert extrema.minimum.value <= extrema.maximum.value
        for point in extrema:
            assert_allclose(point.value, evaluate(*point.angles), rtol=1e-12, atol=1e-12)
    assert result.young.anisotropy == result.young.maximum.value / result.young.minimum.value
    if name == "MIL-53":
        assert math.isinf(result.compressibility.anisotropy)
        assert math.isinf(result.poisson.anisotropy)
    elif name == "FAU":
        assert_allclose(result.poisson.anisotropy, 1.394160259)


@pytest.mark.parametrize("size", [3, 6])
def test_unstable_analysis(size, monkeypatch):
    matrix = 2 * np.eye(size)
    matrix[0, 1] = matrix[1, 0] = 3
    tensor = from_matrix(matrix)
    for method in ("averages", "young_extrema", "compressibility_extrema", "shear_extrema", "poisson_extrema"):
        if hasattr(tensor, method):
            monkeypatch.setattr(tensor, method, pytest.fail)

    result = analyze(tensor)
    assert result.dimension == (2 if size == 3 else 3)
    assert not result.stable
    assert_allclose(result.eigenvalues, [-1] + [2] * (size - 2) + [5])
    assert result.averages is result.compressibility is None
    assert result.young is result.shear is result.poisson is None


@pytest.mark.parametrize("matrix, n_infinite", [
    (examples_2D["phosphorene"], 1),
    (examples_3D["MIL-53"], 2),
    (examples_3D["FAU"], 0),
])
def test_summary_tables(matrix, n_infinite):
    with redirect_stdout(StringIO()):
        page = ELATE(matrix, "test")
    assert "Anisotropy" in page
    assert page.count("&infin;") == n_infinite
    tensor = from_matrix(matrix)
    if tensor.is2D():
        assert "Average properties" not in page
    else:
        assert "Average properties" in page
        assert f"{tensor.averages().hill.bulk:7.5g} GPa" in page
