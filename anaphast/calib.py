"""ダーク・フラットを選んで平均する（一次処理、M1）。

全部の夜のフォルダからダーク・フラットを集めた「較正フレームの一覧」から選ぶ。同じ夜に無ければ近い夜から借りる。
  ダーク : 露光時間が同じで、CCD 温度の差が dark_max_dtemp 以内のもの。その中で日付の近い夜の組の中央値。
           温度の違うダークを引くと暗電流の分布が違い、星の行に偽の構造を作る（2022-11-03 で連続光が半分になった）。
           該当が無ければ引かない（空を引くので、一様な暗電流とバイアスは空と一緒に消える）。
  フラット: 日付の最も近い組の中央値。同じファイルが複数の夜のフォルダに複製されているので md5 で重複を除く。
           ランプのスペクトルの形（波長方向）とスリットの明るさの形（空間方向）を割り、画素ごとの感度差だけを残す。
選んだファイルと理由は calib.json に書く。
"""
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d

from . import fitsio, inventory


def _md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def library(cfg):
    """全部の夜のダーク・フラットの台帳（中身が同じファイルは 1 つにまとめる）。"""
    rows = []
    for night, ncfg in cfg.nights.items():
        inv = inventory.build(cfg.data_root / night, ncfg['prefix'], cfg)
        cal = inv[inv.kind.isin(['dark', 'flat'])].copy()
        cal['night'] = night
        rows.append(cal)
    lib = pd.concat(rows, ignore_index=True)
    lib['md5'] = [_md5(p) for p in lib.path]
    lib = lib.drop_duplicates('md5').reset_index(drop=True)
    lib['t_end'] = pd.to_datetime(lib.t_end_utc)
    return lib


@lru_cache(maxsize=8)
def _median_stack(paths):
    return np.median(np.stack([fitsio.read_image(p) for p in paths]), axis=0)


def _nearest_group(cand, t_obs):
    """日付の最も近い 1 組（同じ夜のフォルダで、温度差 1 °C 以内）を選ぶ。"""
    dt_day = (cand.t_end - t_obs).abs().dt.total_seconds() / 86400
    best = cand.loc[dt_day.idxmin()]
    return cand[(cand.night == best.night) & ((cand.ccd_temp - best.ccd_temp).abs() <= 1.0)]


def choose_dark(lib, exptime_s, temp, t_obs, max_dtemp):
    cand = lib[(lib.kind == 'dark') & np.isclose(lib.exptime_s, exptime_s)]
    info = dict(exptime_s=exptime_s, temp_target=temp)
    if cand.empty:
        return None, dict(info, used=False, note=f'露光 {exptime_s:g} s のダークがどの夜にも無いので引かない')
    near = cand[(cand.ccd_temp - temp).abs() <= max_dtemp]
    if near.empty:
        dtmin = (cand.ccd_temp - temp).abs().min()
        return None, dict(info, used=False,
                          note=f'露光 {exptime_s:g} s のダークは CCD 温度の差が最小でも {dtmin:.1f} °C（> {max_dtemp} °C）なので引かない')
    grp = _nearest_group(near, t_obs)
    info.update(used=True, n=len(grp), night=grp.night.iloc[0], files=' '.join(grp.file),
                temp_mean=float(grp.ccd_temp.mean()),
                dt_day=float((grp.t_end.iloc[0] - t_obs).total_seconds() / 86400))
    return _median_stack(tuple(grp.path)), info


def master_flat(lib, t_obs, fcfg, max_dtemp):
    """画素ごとの感度差だけを残したフラット（平均 1）。光の弱い画素は NaN（割らない）。"""
    cand = lib[lib.kind == 'flat']
    if cand.empty:
        return None, dict(used=False, note='フラットがどの夜にも無い')
    grp = _nearest_group(cand, t_obs)
    flat = _median_stack(tuple(grp.path)).copy()
    dark, dinfo = choose_dark(lib, float(grp.exptime_s.iloc[0]), float(grp.ccd_temp.mean()), grp.t_end.iloc[0], max_dtemp)
    if dark is not None:
        flat -= dark
    r0, r1 = fcfg['norm_rows']
    # ランプのスペクトル S(x): 光の当たっている行の中央値をなめらかにしたもの
    lamp = median_filter(np.median(flat[r0:r1], axis=0), size=fcfg['smooth_cols'])
    lamp = uniform_filter1d(lamp, fcfg['smooth_cols'])
    # スリットの明るさ R(y): S(x) で割った後の、行ごとの中央値をなめらかにしたもの
    slit = median_filter(np.median(flat / lamp, axis=1), size=fcfg['smooth_rows'])
    model = np.outer(slit, lamp)
    with np.errstate(invalid='ignore', divide='ignore'):
        flat = flat / model
    flat[(model < fcfg['min_illum_frac'] * np.median(lamp)) | ~np.isfinite(flat)] = np.nan
    info = dict(used=True, n=len(grp), night=grp.night.iloc[0], files=' '.join(grp.file),
                dt_day=float((grp.t_end.iloc[0] - t_obs).total_seconds() / 86400),
                dark=dinfo.get('files', dinfo.get('note')),
                pixel_rms=float(np.nanstd(flat[r0:r1])))
    return flat.astype(np.float32), info
