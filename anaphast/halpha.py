"""Hα 輝線の簡単な測定（確認用、M5）。

連続光 F_c(λ): 2 つの窓（cont_A）に重み付きで 1 次式を当てる。
等価幅      : EW = Σ (F / F_c − 1) Δλ（λ0 ± window_A、輝線なら正）。
誤差        : 各画素の誤差に加え、連続光の 1 次式の係数の誤差（共分散）も伝える。
重心の速度  : F / F_c − 1 の重心を Hα からの速度にしたもの。
"""
import numpy as np

from .config import C_KMS


def measure(lam, flux, err, hcfg):
    ok = np.isfinite(lam) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    lam, flux, err = lam[ok], flux[ok], err[ok]
    in_cont = np.zeros(lam.size, bool)
    for a, b in hcfg['cont_A']:
        in_cont |= (lam > a) & (lam < b)
    if in_cont.sum() < 20:
        return {}
    l0 = hcfg['lambda_A']
    # 連続光: (λ − λ0) の 1 次式を重み付き最小二乗で
    A = np.vstack([lam[in_cont] - l0, np.ones(in_cont.sum())]).T
    w = 1 / err[in_cont] ** 2
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    coef = cov @ (A.T @ (w * flux[in_cont]))
    fc = coef[0] * (lam - l0) + coef[1]

    win = np.abs(lam - l0) < hcfg['window_A']
    dl = np.gradient(lam)[win]
    r = flux[win] / fc[win] - 1
    ew = float(np.sum(r * dl))
    # 誤差: 画素の雑音 ＋ 連続光の係数の誤差（∂EW/∂coef = −Σ F/F_c² Δλ ∂F_c/∂coef）
    var_pix = np.sum((err[win] / fc[win] * dl) ** 2)
    jac = -np.array([np.sum(flux[win] / fc[win] ** 2 * dl * (lam[win] - l0)), np.sum(flux[win] / fc[win] ** 2 * dl)])
    ew_err = float(np.sqrt(var_pix + jac @ cov @ jac))
    v_cen = float(np.sum(r * (lam[win] - l0)) / np.sum(r) / l0 * C_KMS) if np.sum(r) > 0 else np.nan

    cont_resid = flux[in_cont] - fc[in_cont]
    return dict(ha_cont_adu=float(np.median(fc[in_cont])),
                ha_cont_snr_pix=float(np.median(fc[in_cont]) / np.std(cont_resid)),
                ew_emission_A=ew, ew_emission_err_A=ew_err, ew_err_pixel_only_A=float(np.sqrt(var_pix)),
                v_centroid_kms=v_cen)
