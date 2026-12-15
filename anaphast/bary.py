"""太陽系重心補正（P5）。λ_bary = λ_obs (1 + v_bc / c)。v_bc は露光中央の時刻で計算する。"""
import re

import astropy.units as u
import numpy as np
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
    """t_mid_isot は 1 つでも配列でもよい（配列なら一度に計算する）。"""
    t = Time(np.atleast_1d(t_mid_isot), scale='utc')
    v = coord.radial_velocity_correction('barycentric', obstime=t, location=loc).to_value(u.km / u.s)
    return v if np.ndim(t_mid_isot) else float(v[0])
