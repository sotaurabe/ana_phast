"""太陽系重心補正（P5）。λ_bary = λ_obs (1 + v_bc / c)。"""
import re

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time


def site_location(site):
    return EarthLocation(lat=site['lat_deg'] * u.deg, lon=site['lon_deg'] * u.deg, height=site['height_m'] * u.m)


def parse_radec(ra, dec):
    """ヘッダの RA/DEC（'23:31:52.18' や "3h36'47.29\""、度記号が '?' に化けたもの）を SkyCoord にする。"""
    ra = re.sub(r"[h'\"?]", ':', str(ra)).strip(':').replace('::', ':')
    dec = re.sub(r"[?'\"]", ':', str(dec)).strip(':').replace('::', ':')
    return SkyCoord(ra, dec, unit=(u.hourangle, u.deg))


def v_bc_kms(coord, t_mid_isot, loc):
    t = Time(t_mid_isot, scale='utc')
    return float(coord.radial_velocity_correction('barycentric', obstime=t, location=loc).to_value(u.km / u.s))
