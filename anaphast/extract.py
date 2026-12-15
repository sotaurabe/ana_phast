"""星のスペクトルを 1 次元にする（M5）。

空      : 星の中心から sky_nsig_in〜sky_nsig_out σ の行の、列ごとの中央値。
宇宙線  : 空間 3 × 波長 7 画素の移動中央値から cosmic_clip_nsig σ 以上明るい画素を外す。
最適抽出: Horne (1986) の重み付き和。星の空間方向の形 P（列方向にならした実測の形）と画素ごとの分散 V で
          f = Σ P D / V ÷ Σ P² / V。S/N の低いフレームで、単純な和（ボックス）より雑音が小さくなる。
分散 V  : 空の領域の実測のばらつき（読み出し雑音・暗電流・空の光子雑音を全部含む）＋ 星の光子雑音（信号 / ゲイン）。
          ボックスの和も同じ V で誤差を出す。空の中央値の誤差（全部の行に共通に効く）も足す。
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

MEDIAN_ERR = 1.2533          # 正規分布の中央値の誤差は平均の誤差の √(π/2) 倍


@dataclass
class Spectrum1D:
    flux: np.ndarray          # 最適抽出 [ADU]
    err: np.ndarray
    flux_box: np.ndarray      # ボックスの和 [ADU]（比較用）
    err_box: np.ndarray
    info: dict


def extract(img, trace, ecfg, gain):
    ny, nx = img.shape
    x = np.arange(nx)
    yc = trace.y(x)
    sig = trace.sigma
    half = int(np.ceil(ecfg['sky_nsig_out'] * sig)) + 2
    yref = int(round(np.median(yc)))
    lo, hi = max(yref - half - 3, 0), min(yref + half + 4, ny)
    cut = img[lo:hi].astype(np.float64)
    dy = np.abs(np.arange(lo, hi)[:, None] - yc[None, :]) / sig
    src = dy <= ecfg['src_nsig']
    sky = (dy >= ecfg['sky_nsig_in']) & (dy <= ecfg['sky_nsig_out'])

    # 宇宙線・ホットピクセル
    smooth = median_filter(np.nan_to_num(cut), size=(3, 7), mode='nearest')
    resid_sky = np.where(sky, cut - smooth, np.nan)
    s_pix = 1.4826 * np.nanmedian(np.abs(resid_sky - np.nanmedian(resid_sky)))
    bad = ~np.isfinite(cut) | ((cut - smooth) > ecfg['cosmic_clip_nsig'] * s_pix + 0.3 * np.abs(smooth))

    # 空を引く
    sky_vals = np.where(sky & ~bad, cut, np.nan)
    sky_level = np.nanmedian(sky_vals, axis=0)
    n_sky = np.sum(sky & ~bad, axis=0)
    data = cut - sky_level

    # 画素ごとの分散: 空の実測のばらつき（列のまとまりごと）＋ 星の光子雑音
    sky_var = uniform_filter1d(np.nan_to_num(np.nanvar(np.where(sky & ~bad, data, np.nan), axis=0)), ecfg['var_smooth_cols'])
    sky_var = np.maximum(sky_var, 1e-6)
    sky_med_var = (MEDIAN_ERR ** 2) * sky_var / np.maximum(n_sky, 1)

    # 星の形 P: 列方向にならした D を、列ごとに和 1 に規格化（星の領域の外と負の値は 0）
    w = np.where(src & ~bad, data, 0.0)
    prof = uniform_filter1d(w, ecfg['profile_smooth_cols'], axis=1)
    prof = np.where(src, np.clip(prof, 0, None), 0.0)
    prof /= np.maximum(prof.sum(axis=0), 1e-12)

    mask = src & ~bad
    # ボックスの和。外した画素の分は星の形で補う（形の和は 1 なので、残った画素の形の和で割る）
    flux_box = np.where(mask, data, 0).sum(axis=0) / np.maximum(np.where(mask, prof, 0).sum(axis=0), 0.5)
    f = flux_box.copy()
    for _ in range(2):                                                         # 分散の星の項と外れ値を 2 回更新
        var = sky_var + np.clip(prof * f, 0, None) / gain
        mask &= (data - prof * f) ** 2 < ecfg['optimal_clip_nsig'] ** 2 * var
        a = np.where(mask, prof ** 2 / var, 0).sum(axis=0)
        f = np.where(mask, prof * data / var, 0).sum(axis=0) / np.maximum(a, 1e-12)
    var = sky_var + np.clip(prof * f, 0, None) / gain
    a = np.where(mask, prof ** 2 / var, 0).sum(axis=0)
    wsum = np.where(mask, prof / var, 0).sum(axis=0) / np.maximum(a, 1e-12)  # 空の誤差に掛かる係数 Σw
    err = np.sqrt(1 / np.maximum(a, 1e-12) + sky_med_var * wsum ** 2)
    n_src = src.sum(axis=0)
    err_box = np.sqrt(np.where(src, var, 0).sum(axis=0) + sky_med_var * n_src ** 2)

    info = dict(sigma_sky_pix_adu=float(s_pix), n_src_med=int(np.median(n_src)), n_sky_med=int(np.median(n_sky)),
                n_cosmic=int((bad & (src | sky)).sum()), y_center=float(np.median(yc)))
    return Spectrum1D(flux=f, err=err, flux_box=flux_box, err_box=err_box, info=info)
