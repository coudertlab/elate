"""Numerical data for polar plots and directional surfaces.

Both samplers return a dictionary of named curves or surfaces. The keys
depend on the directional property and the dimension of the tensor.

* Young's modulus and 2D shear modulus give "value".
* Linear compressibility and 2D Poisson's ratio give "positive" and
  "negative". Values retain their sign, but distances use their magnitude.
* 3D shear modulus gives "minimum" and "maximum" over transverse directions.
* 3D Poisson's ratio gives "negative_minimum", "positive_minimum" and
  "maximum". All three use signed radii, even if the maximum is negative.

The two parts of a split quantity are zero outside their respective signs.
Add their values to recover the original quantity. Units are the same as
for the tensor methods. All angles are in radians.
"""

from itertools import product
from typing import Dict, NamedTuple

import numpy as np


class PolarCurve(NamedTuple):
    """Samples in a plane. The x and y arrays are horizontal and vertical plot coordinates."""

    angle: np.ndarray
    values: np.ndarray
    x: np.ndarray
    y: np.ndarray


class Surface(NamedTuple):
    """One-dimensional angle axes and 2D arrays indexed by [theta index, phi index]."""

    theta: np.ndarray
    phi: np.ndarray
    values: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray


def _sample_values(tensor, property_name, directions, shape):
    """Evaluate each direction once, including for properties with multiple branches."""
    if not tensor.is2D() and property_name in ("shear", "poisson"):
        bounds = tensor.shear_bounds if property_name == "shear" else tensor.poisson_bounds
        low, high = np.empty((2, *shape))
        for i, angles in enumerate(directions):
            pair = bounds(*angles)
            low.flat[i], high.flat[i] = pair.minimum, pair.maximum
        if property_name == "shear":
            return {"minimum": low, "maximum": high}
        return {"negative_minimum": np.minimum(low, 0), "positive_minimum": np.maximum(low, 0),
                "maximum": high}

    if property_name == "young":
        evaluate = tensor.young
    elif property_name == "compressibility" and not tensor.is2D():
        evaluate = tensor.linear_compressibility
    elif property_name == "shear":
        evaluate = tensor.shear
    elif property_name == "poisson":
        evaluate = tensor.poisson
    else:
        raise ValueError(f"Unknown or unavailable property {property_name!r} for this tensor")

    values = np.fromiter((evaluate(*angles) for angles in directions), dtype=float).reshape(shape)
    if property_name in ("compressibility", "poisson"):
        return {"positive": np.maximum(values, 0), "negative": np.minimum(values, 0)}
    return {"value": values}


def _radius(branch, values):
    # Only the negative branch of a scalar property is drawn with its magnitude.
    return np.abs(values) if branch == "negative" else values


def _plane_directions(tensor, plane, angles):
    """Map each angle in a section to the arguments of a tensor method."""
    if tensor.is2D():
        if plane != "xy":
            raise ValueError("2D materials only support the xy plane")
        return ((a,) for a in angles)
    if plane == "xy":
        return ((np.pi / 2, a) for a in angles)
    if plane == "xz":
        return ((a, 0) for a in angles)
    if plane == "yz":
        return ((a, np.pi / 2) for a in angles)
    raise ValueError("plane must be 'xy', 'xz' or 'yz'")


def sample_polar(tensor, property_name, plane="xy", *, npoints=180, angles=None) -> Dict[str, PolarCurve]:
    """Sample young, compressibility, shear or poisson in a coordinate plane.

    In xy the angle runs from x towards y. In xz and yz it runs from z
    towards x or y. For 2D tensors ELATE supports young, shear and poisson
    in xy only. See the module docstring for the branch names.

    By default sample npoints from 0 to pi inclusive and use inversion
    symmetry to complete the circle (2*npoints entries, pi repeated).
    Supply a 1D array of angles to sample just those directions instead.
    """
    if angles is None:
        if npoints < 2:
            raise ValueError("npoints must be at least 2")
        angle = np.linspace(0, np.pi, npoints)
    else:
        angle = np.array(angles, dtype=float)
        if angle.ndim != 1 or not angle.size or not np.isfinite(angle).all():
            raise ValueError("angles must be a nonempty 1D array of finite numbers")

    directions = _plane_directions(tensor, plane, angle)
    samples = _sample_values(tensor, property_name, directions, angle.shape)
    x, y = np.cos(angle), np.sin(angle)
    if plane != "xy":
        x, y = y, x
    if angles is None:
        angle = np.concatenate((angle, angle + np.pi))
        x, y = np.concatenate((x, -x)), np.concatenate((y, -y))

    curves = {}
    for branch, values in samples.items():
        if angles is None:
            values = np.concatenate((values, values))
        radius = _radius(branch, values)
        curves[branch] = PolarCurve(angle, values, radius * x, radius * y)
    return curves


def sample_surface(tensor, property_name, *, npoints=200, nphi=None) -> Dict[str, Surface]:
    """Sample young, compressibility, shear or poisson on the unit sphere.

    Rows cover theta from 0 to pi and columns cover phi from 0 to 2*pi,
    including both endpoints. By default use npoints rows and 2*npoints
    columns. For transverse bounds the two hemispheres share the column
    at pi, giving 2*npoints - 1 columns. Set nphi to choose the column
    count explicitly. See the module docstring for the branch names.
    """
    if tensor.is2D():
        raise ValueError("Surface sampling requires a 3D tensor")
    if npoints < 2 or (nphi is not None and nphi < 2):
        raise ValueError("npoints and nphi must be at least 2")

    transverse = property_name in ("shear", "poisson")
    theta = np.linspace(0, np.pi, npoints)
    if nphi is None and transverse:
        phi = np.concatenate((theta, theta[1:] + np.pi))
    else:
        phi = np.linspace(0, 2 * np.pi, 2 * npoints if nphi is None else nphi)

    samples = _sample_values(tensor, property_name, product(theta, phi), (theta.size, phi.size))
    sin_theta, cos_theta = np.sin(theta[:, None]), np.cos(theta[:, None])
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    if transverse:
        # Reuse the projected unit vectors for both bounds.
        dx, dy = sin_theta * cos_phi, sin_theta * sin_phi

    surfaces = {}
    for branch, values in samples.items():
        radius = _radius(branch, values)
        if transverse:
            x, y = radius * dx, radius * dy
        else:
            radial = radius * sin_theta
            x, y = radial * cos_phi, radial * sin_phi
        surfaces[branch] = Surface(theta, phi, values, x, y, radius * cos_theta)
    return surfaces
