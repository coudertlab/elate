from math import acos, pi, sqrt

from elasticipy.tensors.elasticity import StiffnessTensor
from numpy.testing import assert_allclose

from ELATE import Elastic
from ELATE.refdata import examples_3D


def test_directional_properties_against_elasticipy():
    tensor = Elastic(examples_3D["NSI"])
    reference = StiffnessTensor(tensor.CVoigt)

    # ELATE takes angles in radians. Elasticipy normalizes Cartesian vectors.
    direction = (acos(1 / sqrt(3)), pi / 4)
    angles = (*direction, pi / 2)
    u, v = [1, 1, 1], [-1, 1, 0]

    assert_allclose(tensor.Young(direction), reference.Young_modulus.eval(u), rtol=1e-10)
    assert_allclose(tensor.shear(angles), reference.shear_modulus.eval(u, v), rtol=1e-10)
    assert_allclose(tensor.Poisson(angles), reference.Poisson_ratio.eval(u, v), rtol=1e-10)

    # ELATE reports linear compressibility in TPa^-1 for stiffnesses in GPa.
    assert_allclose(tensor.LC(direction), 1000 * reference.linear_compressibility.eval(u), rtol=1e-10)
