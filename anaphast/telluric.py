"""大気の H₂O 吸収線で、比較光による波長のゼロ点のずれを測る（L2）。検出できた夜は pipeline がこの δ で補正する。

PHAST の波長範囲（約 6489〜6652 Å）に O₂ の帯は無く、弱い H₂O の線だけがある。1 枚の S/N では測れないので、
夜の天体フレームを観測系の波長（λ_obs、重心補正の前）で足したものに対して当てる。

モデル: F(λ) = C(λ) · [T(λ − δ)^a ⊗ G](λ)
  T : 大気の透過率（ESO SkyCalc、Paranal・エアマス 1・可降水量 10 mm。Noll et al. 2012; Jones et al. 2013）。
      線の位置は観測地に依らないので、ずれの基準に使える。深さは倍率 a（べき）で合わせる。
  G : 装置の線の形（比較光で実測した FWHM のガウス、M2）
  C : 連続光。chunk_A ごとの 2 次式（各 δ・a で線形に解く）
  δ : 比較光で決めた波長 − 正しい波長 [Å]。正なら較正後の波長が赤い側にずれている。
Hα の周り（± mask_halpha_A）は除く。星の吸収線もモデルに入っていないので、δ には星の線による偏りが残りうる。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .config import C_KMS

DATA = Path(__file__).resolve().parent / 'data' / 'telluric_skycalc_pwv10_airmass1.csv'


def _fit(flux, ivar, model, chunks):
    """各区間で連続光（2 次式）を線形に解く。戻り値: χ², 当てはめた F（区間外は NaN）, 連続光。"""
    chi2, fitted, cont = 0.0, np.full(flux.size, np.nan), np.full(flux.size, np.nan)
    for idx in chunks:
        u = (np.arange(idx.size) - idx.size / 2) / idx.size
        basis = np.vstack([np.ones_like(u), u, u ** 2]).T
        A = model[idx, None] * basis
        w = ivar[idx]
        coef, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], flux[idx] * np.sqrt(w), rcond=None)
        fitted[idx], cont[idx] = A @ coef, basis @ coef
        chi2 += np.sum(w * (flux[idx] - fitted[idx]) ** 2)
    return chi2, fitted, cont


def _chi2(flux, ivar, model, chunks):
    return _fit(flux, ivar, model, chunks)[0]


def check_zero_point(lam, flux, err, fwhm_kms, tcfg, lambda_ha):
    """lam・flux・err は夜の足し合わせ（観測系）。戻り値: 結果の dict、χ²(δ) の表、当てはめの表（図用）。"""
    tab = pd.read_csv(DATA)
    tl, tt = tab.lambda_air_A.values, np.clip(tab.trans.values, 1e-6, 1)
    lo, hi = tcfg['fit_range_A']
    use = (lam > lo) & (lam < hi) & np.isfinite(flux) & (err > 0) & (np.abs(lam - lambda_ha) > tcfg['mask_halpha_A'])
    idx_all = np.where(use)[0]
    edges = np.arange(lo, hi + tcfg['chunk_A'], tcfg['chunk_A'])
    chunks = [idx_all[(lam[idx_all] >= a) & (lam[idx_all] < b)] for a, b in zip(edges[:-1], edges[1:])]
    chunks = [c for c in chunks if c.size > 30]
    ivar = np.where(err > 0, 1 / err ** 2, 0)
    fwhm_A = fwhm_kms / C_KMS * lambda_ha

    deltas = np.arange(-tcfg['max_delta_A'], tcfg['max_delta_A'] + 1e-9, tcfg['delta_step_A'])
    powers = np.asarray(tcfg['powers'])
    sigma_pix = fwhm_A / 2.355 / np.median(np.diff(tl))
    smoothed = [gaussian_filter1d(tt ** a, sigma_pix) for a in powers]      # T^a ⊗ G（δ に依らない）
    grid = np.array([[_chi2(flux, ivar, np.interp(lam - d, tl, t), chunks) for t in smoothed] for d in deltas])
    i, j = np.unravel_index(np.argmin(grid), grid.shape)
    chi2_none = _chi2(flux, ivar, np.ones_like(lam), chunks)
    n_pts = int(sum(c.size for c in chunks))
    red = grid[i, j] / max(n_pts - 3 * len(chunks) - 2, 1)
    prof = grid[:, j] / red                                   # 残差で規格化した χ²(δ)
    k = slice(max(i - 3, 0), min(i + 4, len(deltas)))
    curv = np.polyfit(deltas[k], prof[k], 2)[0] if (k.stop - k.start) >= 3 else np.nan
    delta_err = float(np.sqrt(1 / curv)) if curv > 0 else np.nan
    res = dict(delta_A=float(deltas[i]), delta_err_A=delta_err,
               delta_kms=float(deltas[i] / lambda_ha * C_KMS),
               delta_err_kms=delta_err / lambda_ha * C_KMS if np.isfinite(delta_err) else np.nan,
               power=float(powers[j]), dchi2_detect=float((chi2_none - grid[i, j]) / red),
               at_grid_edge=bool(i in (0, len(deltas) - 1)), n_points=n_pts, reduced_chi2=float(red))
    curve = pd.DataFrame(dict(delta_A=deltas, dchi2=prof - prof.min()))
    model = np.interp(lam - deltas[i], tl, smoothed[j])
    _, fitted, cont = _fit(flux, ivar, model, chunks)
    fit_tab = pd.DataFrame(dict(lambda_obs_A=lam, flux_norm=flux / cont, err_norm=err / cont,
                                model_norm=fitted / cont, used=np.isfinite(fitted)))
    return res, curve, fit_tab
