"""夜のフォルダの fits の一覧（台帳）を作る。

フレームの種類はファイル名の頭で決める（ヘッダの OBJECT は 'DARK' や別の天体名になっていることがあるので使わない、M6）。

  天体フレーム（kind = 'object'）: 目的星を撮ったフレーム。SCAT の解析と同じ呼び方。ファイル名は「天体名の略_露光_番号」
  比較光（kind = 'comp'）       : Ne ランプのスペクトル。波長較正に使う
  フラット（kind = 'flat'）      : ハロゲンランプを一様に当てたフレーム。画素ごとの感度差の補正に使う
  ダーク（kind = 'dark'）        : シャッターを閉じたフレーム。暗電流とバイアスを引くのに使う

時刻（P4）: C# ソフトのフレームは書き込み時刻（JST、露光終了）から、Artemis のフレームは DATE-OBS（露光開始）から、
露光中央の UTC を作る。ヘッダの JD・DATE-OBS（C# ソフトでは丸めた仮の値）は使わず、ずれを記録だけする。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import fitsio

KINDS = ('comp', 'flat', 'dark')
MJD_UNIX_EPOCH = 40587.0          # 1970-01-01T00:00 UTC の MJD


def frame_kind(name, prefix):
    name = name.lower()
    for kind in KINDS:
        if name.startswith(kind):
            return kind
    return 'object' if name.startswith(prefix.lower()) else 'other'


def _header_row(path, prefix):
    h = fitsio.read_header(path)
    csharp = fitsio.is_csharp(h)
    exptime = h.get('EXPTIME')
    exptime_s = np.nan if exptime is None else (exptime / 1000.0 if csharp else float(exptime))
    return dict(
        path=str(path), file=path.name, kind=frame_kind(path.name, prefix),
        software='C#' if csharp else str(h.get('SWCREATE', '')),
        object_header=str(h.get('OBJECT', '')).strip(),
        exptime_s=exptime_s,
        write_time_jst=fitsio.write_time_jst(h) if csharp else None,
        date_obs=h.get('DATE-OBS'), jd_header=h.get('JD'),
        ra_header=h.get('RA'), dec_header=h.get('DEC'), ccd_temp=h.get('CCD-TEMP'),
        ny=h.get('NAXIS2'), nx=h.get('NAXIS1'))


def build(night_dir, prefix, cfg):
    """台帳（DataFrame、露光中央の時刻順）を返す。画像は読まずヘッダだけ読む。"""
    paths = sorted(p for p in Path(night_dir).iterdir() if p.suffix.lower() in ('.fit', '.fits'))
    df = pd.DataFrame([_header_row(p, prefix) for p in paths])
    df['frame_no'] = df.file.str.extract(r'_(\d{3})[._]')[0].astype(float)

    # 露光終了時刻（UTC）: C# は書き込み時刻（JST）、それ以外は DATE-OBS + 露光時間
    t_end = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    cs = df.write_time_jst.notna()
    t_end[cs] = pd.to_datetime(df.write_time_jst[cs]) - pd.Timedelta(hours=cfg.time['write_time_utc_offset_h'])
    art = ~cs & df.date_obs.notna()
    t_end[art] = pd.to_datetime(df.date_obs[art]) + pd.to_timedelta(df.exptime_s[art], unit='s')
    t_mid = t_end - pd.to_timedelta(df.exptime_s / 2, unit='s')
    df['t_end_utc'] = t_end.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3]
    df['t_mid_utc'] = t_mid.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3]
    df['mjd_mid'] = (t_mid - pd.Timestamp('1970-01-01')).dt.total_seconds() / 86400 + MJD_UNIX_EPOCH

    # ヘッダの誤りを記録する（使わない）: JD のずれ [h]、OBJECT がファイル名と合っているか
    jd = pd.to_numeric(df.jd_header, errors='coerce')
    df['jd_header_minus_true_h'] = np.where(cs & jd.notna(), (jd - 2400000.5 - (df.mjd_mid + df.exptime_s / 2 / 86400)) * 24, np.nan)
    obj = df.kind == 'object'
    df['object_header_ok'] = np.where(obj, df.object_header.str.lower().str.replace(' ', '').str.startswith(prefix.lower()), np.nan)
    return df.sort_values('mjd_mid', kind='stable').reset_index(drop=True)
