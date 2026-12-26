from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ELATE import ELATE, Elastic, Elastic2D, ElasticOrtho, from_matrix


@pytest.mark.parametrize("constructor", [Elastic2D, Elastic, from_matrix])
@pytest.mark.parametrize("data", [
    pytest.param(None, id="none"),
    pytest.param("{}", id="json-object"),
    pytest.param("", id="empty-string"),
    pytest.param("1 2\n3 4", id="wrong-row-count"),
    pytest.param([], id="empty-list"),
    pytest.param([1, 2, 3], id="flat-list"),
    pytest.param([[1], 2, [3]], id="mixed-rows"),
    pytest.param(np.ones((3, 3, 1)), id="extra-dimension"),
    pytest.param(np.ones((3, 3, 1)).tolist(), id="nested-entries"),
    pytest.param(np.eye(3, dtype=complex), id="complex"),
])
def test_invalid_matrix_input(constructor, data):
    with pytest.raises(ValueError):
        constructor(data)


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_ragged_matrix(constructor, size):
    rows = np.eye(size).tolist()
    rows[-1].pop()
    with pytest.raises(ValueError, match="square or triangular"):
        constructor(rows)
    with pytest.raises(ValueError, match="square or triangular"):
        from_matrix(rows)


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_matrix(constructor, size, bad):
    matrix = np.eye(size)
    matrix[0, 1] = bad
    for data in (matrix, matrix.tolist(), "\n".join(" ".join(map(str, row)) for row in matrix)):
        for build in (constructor, from_matrix):
            with pytest.raises(ValueError, match="finite"):
                build(data)


def test_2d_constructor_rejects_3d_input():
    with pytest.raises(ValueError, match="3 by 3"):
        Elastic2D(np.eye(6))


def test_nonfinite_inverse():
    # The stiffnesses are finite, but the compliance would overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="finite|singular"):
            from_matrix(np.diag([1e-310, 1., 1.]))


def test_invalid_orthorhombic_input():
    with pytest.raises(TypeError):
        ElasticOrtho(None)


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_nonnumeric_entry(constructor, size):
    text = "\n".join(" ".join(map(str, row)) for row in np.eye(size))
    with pytest.raises(ValueError, match="not all entries are numbers"):
        constructor(text.replace("1.0", "bad", 1))


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_nonsymmetric_matrix(constructor, size):
    matrix = np.eye(size)
    matrix[0, 1] = 0.1
    matrix[1, 0] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        constructor(matrix.tolist())
    with pytest.raises(ValueError, match="symmetric"):
        from_matrix(matrix)


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_positive_semidefinite_matrix(constructor, size):
    # Two identical rows give a zero eigenvalue and no inverse.
    matrix = np.eye(size)
    matrix[0, 1] = matrix[1, 0] = 1
    with pytest.raises(ValueError, match="singular"):
        constructor(matrix.tolist())


def render_report(data):
    # ELATE redirects sys.stdout internally. Restore it even on failure.
    with redirect_stdout(StringIO()):
        return ELATE(data, "test")


@pytest.mark.parametrize("size", [3, 6])
def test_invalid_matrix_report(size):
    matrix = np.zeros((size, size))
    for data in (matrix, matrix.tolist()):
        report = render_report(data)
        assert "Invalid stiffness matrix" in report
        assert "singular" in report


@pytest.mark.parametrize("constructor, size", [(Elastic2D, 3), (Elastic, 6)])
def test_indefinite_matrix(constructor, size):
    # Positive diagonal entries alone do not guarantee mechanical stability.
    matrix = 2 * np.eye(size)
    matrix[0, 1] = matrix[1, 0] = 3
    data = matrix.tolist()
    tensor = constructor(data)
    assert_allclose(tensor.eigenvalues(), [-1] + [2] * (size - 2) + [5])
    assert_allclose(from_matrix(data).eigenvalues(), tensor.eigenvalues())

    # The matrix is invertible. The report checks stability after construction.
    report = render_report(data)
    assert "mechanically unstable" in report
    assert "Average properties" not in report
    assert "Variations of the elastic moduli" not in report
