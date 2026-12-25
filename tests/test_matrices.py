import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from ELATE import Elastic, Elastic2D, ElasticOrtho, from_matrix
from ELATE.refdata import examples_2D, examples_3D


# Distinct, signed off-diagonal entries make misplaced coefficients visible.
C2D = [
    [23, -2, 1],
    [-2, 19, 3],
    [1, 3, 11],
]
C3D = [
    [90, 12, 13, -1, 2, 3],
    [12, 80, 14, 4, -5, 6],
    [13, 14, 70, 7, 8, -9],
    [-1, 4, 7, 50, 10, 11],
    [2, -5, 8, 10, 60, 15],
    [3, 6, -9, 11, 15, 55],
]


def matrix_text(rows):
    return "\n\n".join("| " + "  ".join(map(str, row)) + " |" for row in rows)


@pytest.mark.parametrize("constructor, matrix", [(Elastic2D, C2D), (Elastic, C3D)])
@pytest.mark.parametrize("encode", [list, json.dumps, matrix_text], ids=["list", "json", "text"])
@pytest.mark.parametrize("shape", ["full", "upper", "lower", "padded-upper", "padded-lower"])
def test_matrix_formats(constructor, matrix, encode, shape):
    rows = {
        "full": matrix,
        "upper": [row[i:] for i, row in enumerate(matrix)],
        "lower": [row[:i+1] for i, row in enumerate(matrix)],
        "padded-upper": np.triu(matrix).tolist(),
        "padded-lower": np.tril(matrix).tolist(),
    }[shape]
    for build in (constructor, from_matrix):
        tensor = build(encode(rows))
        assert type(tensor) is constructor
        assert_array_equal(tensor.CVoigt, matrix)
        assert_allclose(tensor.SVoigt @ matrix, np.eye(len(matrix)), atol=1e-14)
        assert tensor.is2D() == (constructor is Elastic2D)


@pytest.mark.parametrize("constructor, matrix", [(Elastic2D, C2D), (Elastic, C3D)])
@pytest.mark.parametrize("triangle", [np.asarray, np.triu, np.tril])
def test_numpy_matrix(constructor, matrix, triangle):
    data = triangle(matrix)
    data.flags.writeable = False
    for build in (constructor, from_matrix):
        tensor = build(data)
        assert type(tensor) is constructor
        assert_array_equal(tensor.CVoigt, matrix)
        assert not np.shares_memory(tensor.CVoigt, data)


@pytest.mark.parametrize("name", examples_2D)
def test_automatic_2d_tensor(name):
    assert type(from_matrix(examples_2D[name])) is Elastic2D


@pytest.mark.parametrize("name", examples_3D)
def test_automatic_3d_tensor(name):
    expected = ElasticOrtho if name in ("FAU", "MIL-53", "ZnO", "TiO2") else Elastic
    tensor = from_matrix(examples_3D[name])
    assert type(tensor) is expected
    assert_array_equal(tensor.SVoigt, Elastic(examples_3D[name]).SVoigt)


@pytest.mark.parametrize("coupling, expected", [(0.0009, ElasticOrtho), (0.001, Elastic)])
def test_automatic_symmetry_tolerance(coupling, expected):
    matrix = np.eye(6)
    matrix[0, 3] = matrix[3, 0] = coupling
    assert type(from_matrix(matrix)) is expected


def test_automatic_selection_after_symmetrizing():
    matrix = np.eye(6)
    matrix[0, 3], matrix[3, 0] = 0.0011, 0.0007
    tensor = from_matrix(matrix)
    assert type(tensor) is ElasticOrtho
    assert_allclose(tensor.CVoigt[0, 3], 0.0009)


@pytest.mark.parametrize("data", [
    matrix_text(C2D),
    C2D,
    [[23, -2, 1], [19, 3], [11]],
    [[23], [-2, 19], [1, 3, 11]],
])
def test_3d_constructor_signals_2d_input(data):
    with pytest.raises(TypeError, match="2D material"):
        Elastic(data)


@pytest.mark.parametrize("constructor, matrix", [(Elastic2D, C2D), (Elastic, C3D)])
def test_small_asymmetry_is_averaged(constructor, matrix):
    noisy = np.array(matrix, dtype=float)
    noisy[0, 1] += 0.0002
    noisy[1, 0] -= 0.0002
    assert_allclose(constructor(noisy.tolist()).CVoigt, matrix, rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", examples_3D)
def test_symmetry(name):
    tensor = Elastic(examples_3D[name])
    assert tensor.isCubic() == (name == "FAU")
    assert tensor.isOrthorhombic() == (name in ("FAU", "MIL-53", "ZnO", "TiO2"))


@pytest.mark.parametrize("i, j", [(0, 0), (0, 1), (3, 3)])
def test_breaking_cubic_symmetry(i, j):
    # Change one independent coefficient while preserving orthorhombic symmetry.
    matrix = Elastic(examples_3D["FAU"]).CVoigt.copy()
    matrix[i, j] += 1
    matrix[j, i] = matrix[i, j]
    tensor = Elastic(matrix)
    assert tensor.isOrthorhombic()
    assert not tensor.isCubic()


def test_orthorhombic_from_elastic():
    tensor = Elastic(examples_3D["MIL-53"])
    ortho = ElasticOrtho(tensor)
    assert_array_equal(ortho.CVoigt, tensor.CVoigt)
    assert_array_equal(ortho.SVoigt, tensor.SVoigt)
    assert_array_equal(ortho.Smat, tensor.Smat)


def test_orthorhombic_matrix_input():
    matrix = Elastic(examples_3D["MIL-53"]).CVoigt
    for data in (matrix, matrix.tolist(), json.dumps(matrix.tolist())):
        assert_array_equal(ElasticOrtho(data).CVoigt, matrix)
        assert type(from_matrix(data)) is ElasticOrtho


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_stable_eigenvalues(constructor, size):
    # The 2x2 block has eigenvalues 7 +/- 2. Other modes are uncoupled.
    matrix = np.diag([7, 7, 3, 12, 12, 11][:size])
    matrix[0, 1] = matrix[1, 0] = 2
    tensor = constructor(matrix.tolist())
    assert_allclose(tensor.eigenvalues(), [3, 5, 9, 11, 12, 12][:size])
