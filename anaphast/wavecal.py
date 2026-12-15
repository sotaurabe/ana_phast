"""比較光（Ne ランプ）による波長較正（P1〜P3、M2）。

1. 比較光を、天体フレームの星と同じ行（± profile_halfrows 行）の中央値で 1 次元にし、ゆっくりした背景を引く。
2. 強い線の雛形との相互相関で、夜ごとの全体のずれ（数十 pix）を求める。
3. 各線の予想位置の近くで最大を探し、± fit_halfwidth_pix にガウスを当てて中心を測る（P2）。
4. 線の有無を最も強い Ne 6506.5 Å 線の S/N で判定する（P3）。
5. λ(x) = c0 + c1 (x − x0) + c2 (x − x0)² を位置の誤差の重みで当てる（P1）。弱い線が使えないときは
   c2 を夜をまたいだ値に固定し、強い線で c0・c1 だけ決める。
線の FWHM（km/s）も記録し、装置の分解能の実測値とする（M2）。
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from .config import C_KMS
from .trace import gauss

DISPERSION_RANGE = (0.056, 0.0625)       # Å/pix。これを外れた解は線の取り違え
CENTER_RANGE_A = (6540.0, 6585.0)        # 列 x0 の波長の範囲


@dataclass
class LineFit:
    lambda_A: float
    strong: bool
    pix: float = np.nan
    pix_err: float = np.nan
    amp: float = np.nan
    sigma_pix: float = np.nan
    snr: float = np.nan


@dataclass
class Solution:
    coef: np.ndarray = None              # np.polyval 用 [c2, c1, c0]（x − x0 に対して）
    method: str = 'none'                 # quad_free（5 本で 2 次式）/ quad_fixed_c2（c2 固定）
    ok: bool = False
    reason: str = ''
    n_lines: int = 0
    rms_A: float = np.nan
    resid_A: list = field(default_factory=list)

    def wavelength(self, x, x0):
        return np.polyval(self.coef, np.asarray(x) - x0)


def comp_profile(img, y_center, half_rows, bg_filter_cols):
    y0 = int(round(y_center - half_rows))
    prof = np.nanmedian(img[y0:y0 + 2 * half_rows + 1], axis=0).astype(np.float64)
    prof -= median_filter(prof, size=bg_filter_cols, mode='nearest')
    noise = 1.4826 * np.median(np.abs(prof - np.median(prof)))
    return prof, noise


def global_lag(prof, ref_pix, max_lag):
    """強い線の位置にガウスを置いた雛形と、比較光の相互相関の最大のずれ [pix]。"""
    x = np.arange(len(prof))
    template = np.exp(-0.5 * ((x[:, None] - np.asarray(ref_pix)[None, :]) / 3.0) ** 2).sum(axis=1)
    cc = np.correlate(prof, template, mode='full')          # 添字 len-1 がずれ 0
    mid = len(prof) - 1
    window = cc[mid - max_lag: mid + max_lag + 1]
    return int(np.argmax(window)) - max_lag


def measure_lines(prof, noise, lines, wc):
    ref = np.asarray(lines['ref_pix'])
    strong = np.asarray(lines['strong'])
    lag = global_lag(prof, ref[strong], wc['max_global_lag_pix'])
    x = np.arange(len(prof))
    fits = []
    for lam, r, st in zip(lines['lambda_A'], ref, strong):
        lf = LineFit(lambda_A=lam, strong=bool(st))
        a = int(r + lag - wc['search_halfwidth_pix'])
        b = int(r + lag + wc['search_halfwidth_pix']) + 1
        if a >= 0 and b <= len(prof):
            pk = a + int(np.argmax(prof[a:b]))
            sl = slice(pk - wc['fit_halfwidth_pix'], pk + wc['fit_halfwidth_pix'] + 1)
            try:
                p, cov = curve_fit(gauss, x[sl], prof[sl], p0=[prof[pk], pk, 2.5, 0.0], maxfev=4000)
                e = np.sqrt(np.diag(cov))
                if sl.start < p[1] < sl.stop and 0.8 < abs(p[2]) < 8 and p[0] > 0 and np.isfinite(e[1]):
                    lf.pix, lf.pix_err, lf.amp, lf.sigma_pix, lf.snr = p[1], e[1], p[0], abs(p[2]), p[0] / noise
            except (RuntimeError, ValueError):
                pass
        fits.append(lf)
    return fits, lag


def fwhm_kms(lf, dispersion):
    return 2.355 * lf.sigma_pix * dispersion / lf.lambda_A * C_KMS


def solve(fits, wc):
    x0 = wc['x0']
    lam = np.array([f.lambda_A for f in fits])
    x = np.array([f.pix for f in fits]) - x0
    perr = np.array([f.pix_err for f in fits])
    snr = np.array([f.snr for f in fits])
    strong = np.array([f.strong for f in fits])
    sol = Solution(resid_A=[np.nan] * len(fits))

    gate = fits[0].snr                                    # 最も強い Ne 6506.5 Å 線
    if not (np.isfinite(gate) and gate >= wc['min_snr_gate']):
        sol.reason = f"Ne 6506.5 Å 線の S/N {gate:.1f} < {wc['min_snr_gate']}（線が写っていない）"
        return sol
    use = np.isfinite(x) & (perr <= wc['max_pixerr']) & (snr >= wc['min_snr_line'])
    if (use & strong).sum() < 2:
        sol.reason = f'使える強い線が {(use & strong).sum()} 本（2 本以上必要）'
        return sol

    disp0 = np.mean(DISPERSION_RANGE)
    for _ in range(len(fits)):
        w = 1.0 / np.maximum(perr[use] * disp0, 0.005)
        if use.sum() >= 4 and (use & strong).sum() == strong.sum():
            coef = np.polyfit(x[use], lam[use], 2, w=w)
            method = 'quad_free'
        else:
            c2 = wc['default_c2']
            c1, c0 = np.polyfit(x[use], lam[use] - c2 * x[use] ** 2, 1, w=w)
            coef = np.array([c2, c1, c0])
            method = 'quad_fixed_c2'
        resid = np.polyval(coef, x) - lam
        worst = int(np.nanargmax(np.where(use, np.abs(resid), -1)))
        if abs(resid[worst]) > wc['max_resid_A'] and not strong[worst]:
            use[worst] = False                            # 外れた弱い線を落としてやり直す
            continue
        break

    sol.coef, sol.method, sol.n_lines = coef, method, int(use.sum())
    sol.resid_A = list(np.where(use, resid, np.nan))
    sol.rms_A = float(np.sqrt(np.mean(resid[use] ** 2)))
    disp = coef[1]                                        # x = x0 での分散
    worst_strong = np.max(np.abs(resid[use & strong]))
    if not CENTER_RANGE_A[0] < coef[2] < CENTER_RANGE_A[1]:
        sol.reason = f'列 {x0} の波長 {coef[2]:.1f} Å が範囲外（線の取り違え）'
    elif not DISPERSION_RANGE[0] < disp < DISPERSION_RANGE[1]:
        sol.reason = f'分散 {disp:.4f} Å/pix が範囲外（線の取り違え）'
    elif worst_strong > wc['max_resid_A']:
        sol.reason = f'強い線の残差 {worst_strong:.3f} Å が大きい'
    else:
        sol.ok = True
    return sol


def interpolate(coef_a, t_a, coef_b, t_b, t):
    """前後 2 枚の比較光の係数を時刻で直線に内挿する。"""
    f = (t - t_a) / (t_b - t_a)
    return (1 - f) * np.asarray(coef_a) + f * np.asarray(coef_b)
