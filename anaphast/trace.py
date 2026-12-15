"""天体フレームで星の像の位置（空間方向の行 y）と幅を求める。

1. 列 collapse_cols をまとめた刈り込み平均（上下 10 % を捨てた平均）のプロファイルで星の行を決める。
   中央値は ADU の整数に丸められて、暗い星（1 画素あたり S/N ≈ 1）では山が消えるので使わない。
2. その近くで、block_cols 列ごとのプロファイルにガウスを当て、中心 y(x) を列 x の 1 次式で結ぶ。
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
from scipy.stats import trim_mean


def gauss(x, amp, mu, sigma, base):
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + base


@dataclass
class Trace:
    coef: np.ndarray        # y(x) = coef[0] x + coef[1]
    sigma: float            # 星の像の空間方向のガウス σ [pix]
    n_blocks: int

    def y(self, x):
        return np.polyval(self.coef, x)

    @property
    def fwhm(self):
        return 2.355 * self.sigma


def _fit_gauss(yy, prof, p0):
    try:
        p, _ = curve_fit(gauss, yy, prof, p0=p0, maxfev=4000)
    except (RuntimeError, ValueError):
        return None
    p[2] = abs(p[2])
    return p


def find(img, tcfg):
    """戻り値: (Trace または None, 理由の文字列)。"""
    r0, r1 = tcfg['search_rows']
    c0, c1 = tcfg['collapse_cols']
    prof = trim_mean(np.nan_to_num(img[:, c0:c1]), 0.1, axis=1)
    seg = prof[r0:r1] - median_filter(prof[r0:r1], size=tcfg['bg_filter_rows'], mode='nearest')
    noise = 1.4826 * np.median(np.abs(np.diff(seg))) / np.sqrt(2)   # 隣の行との差から（空の傾きに強い）
    ypk = r0 + int(np.argmax(seg))
    yy = np.arange(ypk - 40, ypk + 41)
    p = _fit_gauss(yy, prof[yy], [seg[ypk - r0], ypk, 6.0, np.median(prof[yy])])
    if p is None:
        return None, 'ガウスが当たらない'
    if not (1.5 < p[2] < 30 and abs(p[1] - ypk) < 15):
        return None, f'星の像の形がおかしい（σ = {p[2]:.1f} 行）'
    if p[0] < tcfg['min_peak_nsig'] * noise:
        return None, f"星の山が弱い（高さ {p[0]:.1f}、雑音 {noise:.1f} ADU、{tcfg['min_peak_nsig']}σ 未満）"
    y_star, sig0 = p[1], p[2]

    # 列のまとまりごとの中心（全まとまりの刈り込み平均を一度に計算）
    w = tcfg['block_cols']
    b0, b1 = tcfg['block_range_cols']
    nb = (b1 - b0) // w
    hw = int(max(40, 5 * sig0))
    lo, hi = int(y_star) - hw, int(y_star) + hw + 1
    yy = np.arange(lo, hi)
    cube = np.nan_to_num(img[lo:hi, b0:b0 + nb * w]).reshape(hi - lo, nb, w)
    blocks = trim_mean(cube, 0.1, axis=2)                     # (行, まとまり)
    xs, ys, ss = [], [], []
    for k in range(nb):
        pb = blocks[:, k]
        q = _fit_gauss(yy, pb, [pb[hw] - np.median(pb), y_star, sig0, np.median(pb)])
        if q is not None and 1.5 < q[2] < 40 and q[0] > 0 and abs(q[1] - y_star) < 20:
            xs.append(b0 + (k + 0.5) * w); ys.append(q[1]); ss.append(q[2])
    if len(xs) < 3:
        return None, f'列のまとまりで星が測れたのが {len(xs)} 個（3 個以上必要）'
    xs, ys, ss = map(np.asarray, (xs, ys, ss))
    coef = np.polyfit(xs, ys, 1)
    res = ys - np.polyval(coef, xs)
    ok = np.abs(res) < 3 * max(1.4826 * np.median(np.abs(res)), 0.5)
    if ok.sum() >= 3:
        coef = np.polyfit(xs[ok], ys[ok], 1)
    else:
        ok = np.ones_like(ok)
    return Trace(coef=coef, sigma=float(np.median(ss[ok])), n_blocks=int(ok.sum())), ''
