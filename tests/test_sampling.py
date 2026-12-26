from math import cos, pi, sin
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from ELATE import PolarCurve, Surface, from_matrix, sample_polar, sample_surface
from ELATE.elastic import loading_direction
from ELATE.refdata import examples_2D, examples_3D


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_plane_orientation_and_inversion(plane):
    tensor = from_matrix(examples_3D["NSI"])
    curve = sample_polar(tensor, "young", plane, npoints=7)["value"]
    assert isinstance(curve, PolarCurve)
    assert_allclose(curve.angle[:7], np.linspace(0, pi, 7))
    assert_allclose(curve.angle[7:], curve.angle[:7] + pi)
    assert_array_equal(curve.values[7:], curve.values[:7])
    assert_array_equal(curve.x[7:], -curve.x[:7])
    assert_array_equal(curve.y[7:], -curve.y[:7])

    for angle, value, x, y in zip(*curve):
        theta, phi = {"xy": (pi / 2, angle), "xz": (angle, 0), "yz": (angle, pi / 2)}[plane]
        assert_allclose(value, tensor.young(theta, phi))
        direction = (cos(angle), sin(angle)) if plane == "xy" else (sin(angle), cos(angle))
        assert_allclose([x, y], value * np.array(direction), atol=1e-12)


def test_in_plane_curves(monkeypatch):
    tensor = from_matrix(examples_2D["phosphorene"])
    angles = np.array([0, 0.37, pi / 4, 2.71, 4.1])
    for name in ("young", "shear"):
        curve = sample_polar(tensor, name, angles=angles)["value"]
        assert_array_equal(curve.angle, angles)
        assert_allclose(curve.values, [getattr(tensor, name)(a) for a in angles])

    nu = np.array([tensor.poisson(a) for a in angles])
    evaluate = Mock(wraps=tensor.poisson)
    monkeypatch.setattr(tensor, "poisson", evaluate)
    curves = sample_polar(tensor, "poisson", angles=angles)
    assert evaluate.call_count == len(angles)
    assert nu.min() < 0 < nu.max()
    assert_allclose(curves["positive"].values, np.maximum(nu, 0))
    assert_allclose(curves["negative"].values, np.minimum(nu, 0))
    assert_allclose(curves["negative"].x, np.maximum(-nu, 0) * np.cos(angles))
    assert_allclose(curves["negative"].y, np.maximum(-nu, 0) * np.sin(angles))


@pytest.mark.parametrize("name", ["NSI", "MIL-53"])
@pytest.mark.parametrize("prop", ["young", "compressibility", "shear", "poisson"])
def test_surface_values_and_coordinates(name, prop):
    tensor = from_matrix(examples_3D[name])
    surfaces = sample_surface(tensor, prop, npoints=5)
    columns = 9 if prop in ("shear", "poisson") else 10
    for branch, surface in surfaces.items():
        assert isinstance(surface, Surface)
        assert_allclose(surface.theta, np.linspace(0, pi, 5))
        assert_allclose(surface.phi, np.linspace(0, 2 * pi, columns))
        assert surface.values.shape == (5, columns)
        assert_allclose(surface.values[:, 0], surface.values[:, -1], atol=1e-12)
        for i, j in [(0, 0), (1, 3), (2, 0), (3, 5)]:
            theta, phi = surface.theta[i], surface.phi[j]
            if prop == "young":
                expected = tensor.young(theta, phi)
            elif prop == "compressibility":
                beta = tensor.linear_compressibility(theta, phi)
                expected = max(beta, 0) if branch == "positive" else min(beta, 0)
            elif prop == "shear":
                expected = getattr(tensor.shear_bounds(theta, phi), branch)
            else:
                nu = tensor.poisson_bounds(theta, phi)
                expected = {"negative_minimum": min(0, nu.minimum), "positive_minimum": max(0, nu.minimum),
                            "maximum": nu.maximum}[branch]
            assert_allclose(surface.values[i, j], expected, atol=1e-12)
            radius = abs(expected) if branch == "negative" else expected
            xyz = [surface.x[i, j], surface.y[i, j], surface.z[i, j]]
            assert_allclose(xyz, radius * np.array(loading_direction(theta, phi)), atol=1e-12)


@pytest.mark.parametrize("prop, method", [
    ("compressibility", "linear_compressibility"), ("shear", "shear_bounds"), ("poisson", "poisson_bounds"),
])
def test_one_evaluation_per_direction(monkeypatch, prop, method):
    tensor = from_matrix(examples_3D["MIL-53"])
    evaluate = Mock(wraps=getattr(tensor, method))
    monkeypatch.setattr(tensor, method, evaluate)
    curves = sample_polar(tensor, prop, "xz", npoints=5)
    assert evaluate.call_count == 5

    evaluate.reset_mock()
    surfaces = sample_surface(tensor, prop, npoints=5, nphi=7)
    assert evaluate.call_count == 5 * 7
    assert curves.keys() == surfaces.keys()
    for branch, surface in surfaces.items():
        assert surface.values.shape == (5, 7)
        assert_allclose(surface.values[:, 0], curves[branch].values[:5])


def test_invalid_sampling_requests():
    tensor = from_matrix(examples_2D["phosphorene"])
    with pytest.raises(ValueError, match="3D"):
        sample_surface(tensor, "young")
    with pytest.raises(ValueError, match="xy"):
        sample_polar(tensor, "young", "xz")
    with pytest.raises(ValueError, match="compressibility"):
        sample_polar(tensor, "compressibility")

    tensor = from_matrix(examples_3D["NSI"])
    with pytest.raises(ValueError, match="plane"):
        sample_polar(tensor, "young", "zx")
    for angles in ([], [[0, 1]], [0, np.nan]):
        with pytest.raises(ValueError, match="angles"):
            sample_polar(tensor, "young", angles=angles)
    with pytest.raises(ValueError, match="npoints"):
        sample_polar(tensor, "young", npoints=1)
    with pytest.raises(ValueError, match="nphi"):
        sample_surface(tensor, "young", nphi=1)
    with pytest.raises(ValueError, match="unknown"):
        sample_surface(tensor, "unknown")
