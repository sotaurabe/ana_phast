"""星のスペクトルの 1 次元化。ノートブック onedim と同じ幅（星 ±3σ、空 ±5〜8σ）を numpy で書き直したもの。"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
from scipy.stats import trim_mean


def gauss(x, a, mu, s, c):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2) + c


def fit_trace(img, cfg):
    """空間方向の星の位置 yc(x) と幅 σ を求める。
    列を 200 列ずつまとめた中央値プロファイルにガウスを当て、中心を列の 1 次式で結ぶ。
    戻り値: (coef[傾き, 切片], σ[pix], info)。星が見つからなければ coef=None。"""
    r0, r1 = cfg['trace_search_rows']
    w = cfg['trace_block_cols']
    # まず列 800〜2000 をまとめた中央値プロファイルで星の行を決める（暗い星でも安定）
    # 中央値は整数に量子化されて暗い星で山が消えるので、上下 10 % を切った平均を使う
    prof_all = trim_mean(np.nan_to_num(img[:, 800:2000]), 0.1, axis=1)
    seg = prof_all[r0:r1] - median_filter(prof_all[r0:r1], size=151, mode='nearest')
    base = 0.0
    # 雑音は隣り合う行の差から（空のゆるい傾きの影響を受けない）
    noise_all = 1.4826 * np.nanmedian(np.abs(np.diff(seg))) / np.sqrt(2)
    yall = r0 + int(np.nanargmax(seg - base))
    yy = np.arange(yall - 40, yall + 41)
    try:
        p, _ = curve_fit(gauss, yy, prof_all[yy], p0=[seg[yall - r0], yall, 6, np.median(prof_all[yy])], maxfev=4000)
    except Exception:
        return None, np.nan, dict(n_blocks=0, reason='全体プロファイルのガウスが当たらない')
    if not (1.5 < abs(p[2]) < 30 and p[0] > 5 * noise_all and abs(p[1] - yall) < 15):
        return None, np.nan, dict(n_blocks=0, reason=f'星の山が弱い（高さ {p[0]:.1f}、雑音 {noise_all:.1f}）')
    ystar = p[1]
    hw = int(max(40, 5 * abs(p[2])))      # 星の像が広い夜（IM Peg 2023-07-24 は σ ≈ 15 行）にも合わせる
    xs, ys, ss = [], [], []
    for xc in range(500, 2300, w):
        prof = trim_mean(np.nan_to_num(img[:, xc - w // 2:xc + w // 2]), 0.1, axis=1)
        lo, hi = int(ystar - hw), int(ystar + hw + 1)
        yy = np.arange(lo, hi)
        b = np.nanmedian(prof[lo:hi])
        try:
            q, _ = curve_fit(gauss, yy, prof[lo:hi], p0=[prof[int(ystar)] - b, ystar, abs(p[2]), b], maxfev=4000)
        except Exception:
            continue
        if 1.5 < abs(q[2]) < 40 and q[0] > 0 and abs(q[1] - ystar) < 20:
            xs.append(xc); ys.append(q[1]); ss.append(abs(q[2]))
    if len(xs) < 3:
        return None, np.nan, dict(n_blocks=len(xs))
    xs, ys = np.array(xs), np.array(ys)
    coef = np.polyfit(xs, ys, 1)
    res = ys - np.polyval(coef, xs)
    ok = np.abs(res) < 3 * max(1.4826 * np.median(np.abs(res)), 0.5)
    if ok.sum() >= 3:
        coef = np.polyfit(xs[ok], ys[ok], 1)
    return coef, float(np.median(np.array(ss)[ok] if ok.sum() >= 3 else ss)), dict(n_blocks=int(ok.sum()))


def extract(img, coef, sig, cfg):
    """列ごとに 星 − 空 を求める。宇宙線は空間 3 × 波長 7 の中央値から大きく外れた画素を置き換える。
    戻り値: flux[ADU], err[ADU]（空の領域のばらつきから見積もった、背景で決まる誤差）, n_src, n_sky"""
    ny, nx = img.shape
    x = np.arange(nx)
    yc = np.polyval(coef, x)
    half = int(np.ceil(cfg['sky_nsig_out'] * sig)) + 2
    yref = int(round(np.median(yc)))
    lo, hi = max(yref - half - 3, 0), min(yref + half + 4, ny)
    cut = img[lo:hi].copy()
    dy = (np.arange(lo, hi)[:, None] - yc[None, :])
    src = np.abs(dy) <= cfg['src_nsig'] * sig
    sky = (np.abs(dy) >= cfg['sky_nsig_in'] * sig) & (np.abs(dy) <= cfg['sky_nsig_out'] * sig)
    # 宇宙線・ホットピクセル（正の外れ値）を中央値で置き換える
    mf = median_filter(np.nan_to_num(cut), size=(3, 7), mode='nearest')
    skyvals = (cut - mf)[sky]
    s_pix = 1.4826 * np.nanmedian(np.abs(skyvals - np.nanmedian(skyvals)))
    bad = (cut - mf) > cfg['cosmic_clip_nsig'] * s_pix + 0.3 * np.abs(mf)
    cut[bad | ~np.isfinite(cut)] = mf[bad | ~np.isfinite(cut)]
    n_src = src.sum(axis=0)
    n_sky = sky.sum(axis=0)
    skyc = np.array([np.median(cut[sky[:, i], i]) if n_sky[i] else np.nan for i in range(nx)])
    flux = np.where(src, cut, 0).sum(axis=0) - skyc * n_src
    # 背景で決まる誤差: 星の n_src 画素の雑音 + 空の中央値の誤差（中央値は平均の 1.25 倍の誤差）
    err = s_pix * np.sqrt(n_src + n_src ** 2 * 1.57 / np.maximum(n_sky, 1))
    return flux, err, dict(sigma_pix_noise=float(s_pix), n_src_med=int(np.median(n_src)),
                           n_sky_med=int(np.median(n_sky)), n_cosmic=int(bad.sum()), y_center=float(np.median(yc)))
