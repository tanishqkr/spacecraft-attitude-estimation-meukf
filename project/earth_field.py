"""Earth magnetic field model(s), common interface.

Phase 2 implements the tilted-dipole model (closed form, trivial to unit
test). IGRF is intended as a drop-in replacement behind the same interface
once the dipole-based pipeline is validated (guide Section 2.1 / Phase 2
item 11) -- not yet implemented here.

Since this project does not propagate orbital position/translation dynamics
(explicitly out of scope, Section 1.2), the satellite position used to
evaluate the field is a fixed representative point supplied by the caller
(e.g. a nominal LEO altitude), not a propagated trajectory.
"""
import numpy as np

RE_KM = 6371.2  # mean Earth radius, km (IGRF convention)
# Dipole reference field strength: magnitude of the IGRF g10 Gauss
# coefficient (dominant dipole term), used here as a first-order dipole
# approximation to the real field. Value in nT.
B0_NT = 29404.8


def dipole_axis(tilt_deg=11.5, lon_deg=-70.0):
    """Unit vector of the dipole (magnetic) axis in the inertial frame,
    tilted by `tilt_deg` from the rotation (z) axis toward longitude
    `lon_deg`. Treated as fixed for the duration of a run, consistent with
    this project not modeling Earth rotation or orbital motion."""
    tilt = np.deg2rad(tilt_deg)
    lon = np.deg2rad(lon_deg)
    return np.array([
        np.sin(tilt) * np.cos(lon),
        np.sin(tilt) * np.sin(lon),
        np.cos(tilt),
    ])


def field_dipole(r_eci_km, tilt_deg=11.5, lon_deg=-70.0):
    """Centered-tilted-dipole magnetic field at inertial-frame position
    `r_eci_km` (km). Returns B in nT, inertial frame.

    B(r) = B0 * (Re/|r|)^3 * [3 (m_hat . r_hat) r_hat - m_hat]
    """
    r_eci_km = np.asarray(r_eci_km, dtype=float)
    r_norm = np.linalg.norm(r_eci_km)
    r_hat = r_eci_km / r_norm
    m_hat = dipole_axis(tilt_deg, lon_deg)

    scale = B0_NT * (RE_KM / r_norm) ** 3
    return scale * (3.0 * np.dot(m_hat, r_hat) * r_hat - m_hat)


def nominal_leo_position_km(altitude_km=550.0, lat_deg=0.0, lon_deg=0.0):
    """A fixed representative inertial-frame position at the given altitude
    above the mean Earth radius, latitude, and longitude. Used as a stand-in
    for satellite position since orbital translation is out of scope."""
    r = RE_KM + altitude_km
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    return r * np.array([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])
