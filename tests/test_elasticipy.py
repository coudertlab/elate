from math import acos, pi, sqrt

import pytest
from elasticipy.tensors.elasticity import StiffnessTensor
from numpy.testing import assert_allclose

from ELATE import Elastic, ElasticOrtho
from ELATE.refdata import examples_3D


# Keep the expected ElasticOrtho cases independent of isOrthorhombic().
ORTHO_EXAMPLES = ("FAU", "MIL-53", "ZnO", "TiO2")


@pytest.mark.parametrize(
    "name, implementation",
    [(name, Elastic) for name in examples_3D] +
    [(name, ElasticOrtho) for name in ORTHO_EXAMPLES],
)
@pytest.mark.parametrize("theta, phi, chi", [
    pytest.param(pi / 2, 0, pi / 2, id="x-y"),
    pytest.param(pi / 2, pi / 2, 0, id="y-z"),
    pytest.param(0, 0, 0, id="z-x"),
    pytest.param(0, 0, pi / 2, id="z-y"),
    pytest.param(acos(1 / sqrt(3)), pi / 4, pi / 2, id="111"),
    pytest.param(0.37, 1.24, 0.63, id="oblique-1"),
    pytest.param(1.13, 2.71, 2.08, id="oblique-2"),
    pytest.param(2.31, 5.12, 1.94, id="oblique-3"),
])
def test_directional_properties_against_elasticipy(name, implementation, theta, phi, chi):
    tensor = implementation(examples_3D[name])
    reference = StiffnessTensor(tensor.CVoigt)

    # Elasticipy takes the azimuth first. Its transverse angle runs from
    # e_phi towards e_theta, whereas ELATE measures chi from e_theta towards e_phi.
    direction = (theta, phi)
    angles = (theta, phi, chi)
    psi = pi / 2 - chi

    assert_allclose(tensor.Young(direction), reference.Young_modulus.eval_spherical(phi, theta), rtol=1e-10)
    assert_allclose(tensor.shear(angles), reference.shear_modulus.eval_spherical(phi, theta, psi), rtol=1e-10)
    assert_allclose(tensor.Poisson(angles), reference.Poisson_ratio.eval_spherical(phi, theta, psi), rtol=1e-10)

    # ELATE reports linear compressibility in TPa^-1 for stiffnesses in GPa.
    lc = reference.linear_compressibility.eval_spherical(phi, theta)
    assert_allclose(tensor.LC(direction), 1000 * lc, rtol=1e-10)
