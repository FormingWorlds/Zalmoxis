"""Unit tests of the reference values for the Earth in ``zalmoxis.constants``."""

from __future__ import annotations

import math

import pytest

from zalmoxis.constants import earth_mass, earth_radius

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_earth_radius_is_the_mean_radius_of_the_reference_ellipsoid():
    """``earth_radius`` is the mean radius of the GRS 80 ellipsoid to 0.1 km, for both definitions:
    the arithmetic mean (2a + b)/3 = 6371.009 km and the radius of the sphere of equal volume,
    (a^2 b)^(1/3) = 6371.001 km.

    The equatorial radius a is 1.1e-3 higher and the radius of curvature of the meridian at the
    equator, b^2/a = 6335.4 km, 5.6e-3 lower: both are far outside the limits.

    Reference: Moritz (2000), Geodetic Reference System 1980, J. Geod. 74, 128,
    https://doi.org/10.1007/s001900050278.
    """
    a = 6378137.0  # semi-major axis [m]
    b = a * (1.0 - 1.0 / 298.257222101)  # semi-minor axis [m]
    assert earth_radius == pytest.approx((2.0 * a + b) / 3.0, rel=2e-6)
    volume = 4.0 / 3.0 * math.pi * earth_radius**3  # [m^3]
    assert volume == pytest.approx(4.0 / 3.0 * math.pi * a**2 * b, rel=1e-6)
    assert earth_mass / volume == pytest.approx(5513.0, abs=1.0)  # mean density [kg/m^3]
    assert abs(b**2 / a / earth_radius - 1.0) > 5e-3
