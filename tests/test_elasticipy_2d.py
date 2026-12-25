from math import cos, radians, sin

import numpy as np
import pytest
from elasticipy.tensors.elasticity import StiffnessTensor
from numpy.testing import assert_allclose

from ELATE import Elastic2D
from ELATE.refdata import examples_2D


@pytest.mark.parametrize("name", examples_2D)
@pytest.mark.parametrize("degrees", range(0, 180, 15))
def test_in_plane_properties_against_elasticipy(name, degrees):
    tensor = Elastic2D(examples_2D[name])

    # Elasticipy requires a 3D tensor. Embed the 2D stiffness in the xx, yy,
    # xy block. The other components are uncoupled, so their positive diagonal
    # values do not affect the in-plane compliance when the matrix is inverted.
    in_plane = [0, 1, 5]
    stiffness = np.eye(6)
    stiffness[np.ix_(in_plane, in_plane)] = tensor.CVoigt
    reference = StiffnessTensor(stiffness)

    theta = radians(degrees)
    u = [cos(theta), sin(theta), 0]
    v = [-sin(theta), cos(theta), 0]

    assert_allclose(tensor.young(theta), reference.Young_modulus.eval(u), rtol=1e-10)
    assert_allclose(tensor.shear(theta), reference.shear_modulus.eval(u, v), rtol=1e-10)
    assert_allclose(tensor.poisson(theta), reference.Poisson_ratio.eval(u, v), rtol=1e-10)
