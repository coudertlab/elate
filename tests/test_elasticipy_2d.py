from math import cos, pi, radians, sin

import numpy as np
import pytest
from elasticipy.tensors.elasticity import StiffnessTensor
from numpy.testing import assert_allclose
from scipy.optimize import minimize_scalar

from ELATE import Elastic2D
from ELATE.refdata import examples_2D


def in_plane_reference(tensor):
    # Elasticipy requires a 3D tensor. Embed the 2D stiffness in the xx, yy,
    # xy block. The other components are uncoupled, so their positive diagonal
    # values do not affect the in-plane compliance when the matrix is inverted.
    in_plane = [0, 1, 5]
    stiffness = np.eye(6)
    stiffness[np.ix_(in_plane, in_plane)] = tensor.CVoigt
    return StiffnessTensor(stiffness)


@pytest.mark.parametrize("name", examples_2D)
@pytest.mark.parametrize("degrees", range(0, 180, 15))
def test_in_plane_properties_against_elasticipy(name, degrees):
    tensor = Elastic2D(examples_2D[name])
    reference = in_plane_reference(tensor)
    theta = radians(degrees)
    u = [cos(theta), sin(theta), 0]
    v = [-sin(theta), cos(theta), 0]

    assert_allclose(tensor.young(theta), reference.Young_modulus.eval(u), rtol=1e-10)
    assert_allclose(tensor.shear(theta), reference.shear_modulus.eval(u, v), rtol=1e-10)
    assert_allclose(tensor.poisson(theta), reference.Poisson_ratio.eval(u, v), rtol=1e-10)


@pytest.mark.parametrize("name", examples_2D)
@pytest.mark.parametrize("prop", ["young", "shear", "poisson"])
def test_in_plane_extrema_against_elasticipy(name, prop):
    tensor = Elastic2D(examples_2D[name])
    reference = in_plane_reference(tensor)

    def evaluate(theta):
        u = [cos(theta), sin(theta), 0]
        if prop == "young":
            return reference.Young_modulus.eval(u)
        v = [-sin(theta), cos(theta), 0]
        if prop == "shear":
            return reference.shear_modulus.eval(u, v)
        return reference.Poisson_ratio.eval(u, v)

    # Refine each interval independently, including one that straddles zero.
    result = getattr(tensor, prop + "_extrema")()
    step = pi / 12
    for point, sign in ((result.minimum, 1), (result.maximum, -1)):
        candidates = []
        for i in range(12):
            fit = minimize_scalar(lambda x: sign * evaluate(x), method="bounded",
                                  bounds=((i - 0.5) * step, (i + 0.5) * step),
                                  options={"xatol": 1e-11})
            assert fit.success
            candidates.append(fit.fun)
        assert_allclose(point.value, sign * min(candidates), rtol=1e-10, atol=1e-12)
        assert_allclose(evaluate(*point.angles), point.value, rtol=1e-10, atol=1e-12)
