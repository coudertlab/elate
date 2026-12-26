"""Numerical summaries of 2D and 3D elastic tensors."""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

from .elastic import Averages, Elastic, Elastic2D, Extrema


@dataclass(frozen=True)
class AnalysisResult:
    """Stability, polycrystalline averages and directional extrema.

    Eigenvalues and elastic moduli are in N/m for 2D and GPa for 3D.
    Linear compressibility is in TPa^-1. Poisson's ratio and anisotropies
    are dimensionless. Angles are in radians.

    Averages and linear compressibility are available only in 3D.
    For unstable tensors all property fields are None.
    """

    dimension: int
    eigenvalues: Tuple[float, ...]
    stable: bool
    averages: Optional[Averages] = None
    young: Optional[Extrema] = None
    compressibility: Optional[Extrema] = None
    shear: Optional[Extrema] = None
    poisson: Optional[Extrema] = None


def analyze(tensor: Union[Elastic, Elastic2D]) -> AnalysisResult:
    """Analyze a tensor created with from_matrix() or an explicit constructor.

    Check positive definiteness before computing averages or searching for
    extrema. The result contains no plot samples or formatted output.
    """
    dimension = 2 if tensor.is2D() else 3
    eigenvalues = tuple(map(float, tensor.eigenvalues()))
    if eigenvalues[0] <= 0:
        return AnalysisResult(dimension, eigenvalues, stable=False)

    return AnalysisResult(
        dimension, eigenvalues, stable=True,
        averages=tensor.averages() if dimension == 3 else None,
        young=tensor.young_extrema(),
        compressibility=tensor.compressibility_extrema() if dimension == 3 else None,
        shear=tensor.shear_extrema(),
        poisson=tensor.poisson_extrema(),
    )
