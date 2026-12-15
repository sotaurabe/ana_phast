"""fits の台帳を作る（P4: 時刻はヘッダ 1 行目の書き込み時刻から作る）。"""
import glob
import os
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
import astropy.units as u

_WRITE_RE = re.compile(r'(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{2}):(\d{2})')


def read_image(path):
    """fits を float の 2 次元配列で読む（C# ソフトの fits は SIMPLE の書式が崩れているので緩く読む）。"""
    with fits.open(path, ignore_missing_simple=True) as hd:
        return hd[0].data.astype(float), hd[0].header


def write_time_utc(header, utc_offset_h=9.0):
    """C# 取得ソフトがヘッダ 1 行目のコメントに書く時刻（JST、ファイルを書いた時刻 = 露光終了）を UTC の Time にする。
    無ければ None。"""
    m = _WRITE_RE.search(str(header.comments['SIMPLE']))
    if not m:
        return None
    y, mo, d, h, mi, s = (int(v) for v in m.groups())
    t = Time(f'{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}', scale='utc')
    return t - utc_offset_h * u.hour


def frame_kind(fname, prefix):
    b = os.path.basename(fname).lower()
    for k in ('comp', 'flat', 'dark'):
        if b.startswith(k):
            return k
    if b.startswith(prefix.lower()):
        return 'science'
    return 'other'


def inventory(night_dir, prefix, utc_offset_h=9.0):
    """夜のフォルダの fits を全部読んで台帳（DataFrame）にする。
    exptime_s: C# ソフトは ms、Artemis Capture は s で書くので s にそろえる。
    t_end_utc / t_mid_utc: C# ソフトのフレームは書き込み時刻から。Artemis のフレームは DATE-OBS（露光開始）から。
    jd_header_minus_true_h: ヘッダ JD − 本当の露光終了時刻（時間）。2022-09 の夜で約 −744 h になる。"""
    rows = []
    for f in sorted(glob.glob(os.path.join(night_dir, '*.fit')) + glob.glob(os.path.join(night_dir, '*.fits'))):
        with fits.open(f, ignore_missing_simple=True) as hd:
            h = hd[0].header
            shape = hd[0].data.shape
        is_csharp = 'C#' in str(h.comments['SIMPLE'])
        et = h.get('EXPTIME')
        et_s = (et / 1000.0 if is_csharp else float(et)) if et is not None else np.nan
        t_end = write_time_utc(h, utc_offset_h) if is_csharp else None
        if t_end is None and not is_csharp and h.get('DATE-OBS'):
            t_end = Time(h['DATE-OBS'], scale='utc') + et_s * u.s
        jd_diff = ((Time(h['JD'], format='jd') - t_end).to_value(u.hour)
                   if (is_csharp and t_end is not None and h.get('JD')) else np.nan)
        rows.append(dict(
            path=f, file=os.path.basename(f), kind=frame_kind(f, prefix),
            software='C#' if is_csharp else str(h.get('SWCREATE', '')),
            object_header=str(h.get('OBJECT', '')).strip(), exptime_s=et_s,
            t_end_utc=t_end.isot if t_end is not None else None,
            t_mid_utc=(t_end - et_s / 2 * u.s).isot if t_end is not None else None,
            mjd_mid=(t_end - et_s / 2 * u.s).mjd if t_end is not None else np.nan,
            jd_header=h.get('JD'), jd_header_minus_true_h=jd_diff,
            ra_header=h.get('RA'), dec_header=h.get('DEC'), ccd_temp=h.get('CCD-TEMP'),
            ny=shape[0], nx=shape[1]))
    df = pd.DataFrame(rows)
    df['frame_no'] = df.file.str.extract(r'_(\d{3})[._]')[0].astype(float)
    return df
