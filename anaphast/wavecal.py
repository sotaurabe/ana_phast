"""波長較正（P1〜P3）。

P2: 比較光の各線の中心は、線の位置の ±fit_halfwidth 画素に正しくガウスを当てて求める
    （ノートブック wave() は線を消した後の Series を位置で切っていたため、別の範囲に当てていた）。
P1: λ(x) = c0 + c1 (x − x0) + c2 (x − x0)^2。Ne 5 本を位置の誤差の重みで同時に当てる。
    弱い線が使えないときは曲率 c2 を夜をまたいだ値に固定し、強い線で c0・c1 だけ決める。
P3: 線の S/N・位置の誤差・残差で比較光の良し悪しを判定し、使えない比較光は外す。
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from .extract import gauss

C_KMS = 299792.458


def comp_profile(img, yc, half):
    """比較光の 1 次元化: 星と同じ行（yc ± half）の中央値から、ゆっくりした背景（151 画素の移動中央値）を引く。"""
    y0, y1 = int(round(yc - half)), int(round(yc + half)) + 1
    p = np.nanmedian(img[y0:y1], axis=0)
    p = p - median_filter(p, size=151, mode='nearest')
    noise = 1.4826 * np.median(np.abs(p - np.median(p)))
    return p, noise


def measure_lines(prof, noise, lines, wc):
    """Ne 線の中心を測る。まず強い線の雛形との相互相関で夜ごとの全体のずれ（lag）を求め、
    各線の予想位置 ± search_halfwidth で最大を探してから、± fit_halfwidth にガウスを当てる。"""
    x = np.arange(len(prof))
    ref = np.array(lines['ref_pix'])
    strong = np.array(lines['strong'])
    tmpl = sum(np.exp(-0.5 * ((x - r) / 3.0) ** 2) for r in ref[strong])
    L = wc['max_global_lag_pix']
    lags = np.arange(-L, L + 1)
    cc = [np.dot(np.roll(tmpl, l), prof) for l in lags]
    lag = int(lags[int(np.argmax(cc))])
    out = []
    for lam, r, st in zip(lines['lambda_A'], ref, strong):
        x0 = r + lag
        a, b = int(x0 - wc['search_halfwidth_pix']), int(x0 + wc['search_halfwidth_pix']) + 1
        rec = dict(lambda_A=lam, strong=bool(st), pix=np.nan, pixerr=np.nan, amp=np.nan, sigma_pix=np.nan, snr=np.nan)
        if a < 0 or b > len(prof):
            out.append(rec); continue
        pk = a + int(np.argmax(prof[a:b]))
        lo, hi = pk - wc['fit_halfwidth_pix'], pk + wc['fit_halfwidth_pix'] + 1
        try:
            p, cov = curve_fit(gauss, x[lo:hi], prof[lo:hi], p0=[prof[pk], pk, 2.5, 0.0], maxfev=4000)
            e = np.sqrt(np.diag(cov))
            if lo < p[1] < hi and 0.8 < abs(p[2]) < 8 and p[0] > 0 and np.isfinite(e[1]):
                rec.update(pix=p[1], pixerr=e[1], amp=p[0], sigma_pix=abs(p[2]), snr=p[0] / noise)
        except Exception:
            pass
        out.append(rec)
    return out, lag


def solve(meas, wc):
    """波長解を求める。戻り値 dict: coef（np.polyval 用, x − x0 に対して）, method, ok, reason, rms_A, n_lines,
    resid_A（線ごと）, sig_lambda_Ha_A（Hα 付近の波長の誤差）。"""
    x0 = wc['x0']
    lam = np.array([m['lambda_A'] for m in meas])
    pix = np.array([m['pix'] for m in meas]) - x0
    perr = np.array([m['pixerr'] for m in meas])
    snr = np.array([m['snr'] for m in meas])
    strong = np.array([m['strong'] for m in meas])
    good = np.isfinite(pix) & (perr <= wc['max_pixerr']) & np.where(strong, snr >= wc['min_snr_strong'],
                                                                      snr >= wc['min_snr_weak'])
    disp0 = 0.0593
    res = dict(coef=None, method='none', ok=False, reason='', rms_A=np.nan, n_lines=int(good.sum()),
               resid_A=[np.nan] * len(meas), sig_lambda_Ha_A=np.nan)
    if not np.isfinite(snr[0]) or snr[0] < wc['min_snr_gate']:
        res['reason'] = f'Ne 6506.5 Å 線の S/N {snr[0]:.1f} < {wc["min_snr_gate"]}（線が写っていない）'
        return res
    if (good & strong).sum() < 2:
        res['reason'] = f'使える強い線が {(good & strong).sum()} 本（2 本以上必要）'
        return res
    use = good.copy()
    for _ in range(3):
        w = 1.0 / np.maximum(perr[use] * disp0, 0.005)
        if use.sum() >= 4 and (use & strong).sum() == 3:
            coef, cov = np.polyfit(pix[use], lam[use], 2, w=w, cov='unscaled')
            method = 'quad_free'
        else:
            c2 = wc['default_c2']
            c, cov1 = np.polyfit(pix[use], lam[use] - c2 * pix[use] ** 2, 1, w=w, cov='unscaled') \
                if use.sum() >= 3 else (np.polyfit(pix[use], lam[use] - c2 * pix[use] ** 2, 1), np.full((2, 2), np.nan))
            coef = np.array([c2, c[0], c[1]])
            cov = np.full((3, 3), 0.0); cov[1:, 1:] = cov1
            method = 'quad_fixed_c2'
        r = np.polyval(coef, pix) - lam
        worst = np.nanargmax(np.where(use, np.abs(r), -1))
        if abs(r[worst]) > wc['max_resid_A'] and not strong[worst]:
            use[worst] = False                   # 弱い線の外れを落としてやり直す
            continue
        break
    res.update(coef=coef, method=method, n_lines=int(use.sum()), resid_A=list(np.where(use, r, np.nan)),
               rms_A=float(np.sqrt(np.nanmean(r[use] ** 2))))
    # Hα 付近（x ≈ 1240）の波長の誤差（形式誤差）
    xh = 1240 - x0
    J = np.array([xh ** 2, xh, 1.0])
    res['sig_lambda_Ha_A'] = float(np.sqrt(max(J @ cov @ J, 0))) if np.all(np.isfinite(cov)) else np.nan
    # 妥当性: 分散と Hα 付近の波長が装置の範囲に入っているか、強い線の残差が小さいか
    disp = np.polyval(np.polyder(coef), 0)
    lam_mid = np.polyval(coef, 0)
    rs = np.abs(r[use & strong])
    if not (0.056 < disp < 0.0625):
        res['reason'] = f'分散 {disp:.4f} Å/pix が範囲外'
    elif not (6540 < lam_mid < 6585):
        res['reason'] = f'列 {x0} の波長 {lam_mid:.1f} Å が範囲外'
    elif len(rs) and rs.max() > wc['max_resid_A']:
        res['reason'] = f'強い線の残差 {rs.max():.3f} Å が大きい'
    else:
        res['ok'] = True
    return res


def interp_coef(sol_a, t_a, sol_b, t_b, t):
    """前後 2 枚の比較光の波長解を時刻で線形に内挿する（片側しか無ければその 1 枚）。"""
    if sol_b is None or t_b is None or t_a == t_b:
        return np.array(sol_a)
    f = (t - t_a) / (t_b - t_a)
    return (1 - f) * np.array(sol_a) + f * np.array(sol_b)


def wavelength(coef, x0, nx):
    return np.polyval(coef, np.arange(nx) - x0)
