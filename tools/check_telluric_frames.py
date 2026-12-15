"""大気の H₂O 線のずれ δ を天体フレーム 1 枚ごとにも測り、夜の和で測った δ と比べる（夜ごとに補正してよいかの根拠）。

    python tools/check_telluric_frames.py      # products/figs/fig_telluric_per_frame.{png,csv}

1 枚ごとの δ は、補正の前の波長（spectra の λ_obs を夜の補正量で戻したもの）で測る。
夜の中で δ がフレームごとに誤差以上に動かなければ、夜の和の δ 1 つで夜の全フレームを補正するのが最も精度が良い。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anaphast import config, telluric  # noqa: E402
from anaphast.config import C_KMS  # noqa: E402

plt.rcParams.update({'font.family': ['Hiragino Sans', 'DejaVu Sans'], 'axes.unicode_minus': False})
COLOR = {'20220903': '#2ca02c', '20220927': '#1f77b4', '20221103': '#9467bd', '20230121_arpsc': '#8c564b', '20230724_IMPeg': '#ff7f0e'}


def main():
    cfg = config.load()
    P = cfg.products_root
    rows = []
    for n, nc in cfg.nights.items():
        s = json.loads((P / n / 'night_summary.json').read_text())
        t, fw = s['telluric'], s['resolution']['fwhm_kms']
        f = pd.read_csv(P / n / 'object_frames.csv')
        for r in f[f.status == 'ok'].itertuples():
            sp = pd.read_csv(P / n / 'spectra' / (r.file.rsplit('.', 1)[0] + '.csv'))
            lam = sp.lambda_obs_A.values / (1 + t['correction_kms'] / C_KMS)          # 補正の前に戻す
            q, *_ = telluric.check_zero_point(lam, sp.flux_adu.values, sp.err_adu.values, fw, cfg.telluric, cfg.halpha['lambda_A'])
            rows.append(dict(night=n, object=nc['object'], file=r.file, t_mid_utc=r.t_mid_utc, snr_pix=r.snr_pix,
                             delta_kms=q['delta_kms'], delta_err_kms=q['delta_err_kms'], dchi2=q['dchi2_detect'],
                             detected=q['dchi2_detect'] >= cfg.telluric['min_dchi2_detect'] and not q['at_grid_edge'],
                             night_delta_kms=t['delta_kms'], night_delta_err_kms=t['delta_err_kms'], night_applied=t['applied']))
    d = pd.DataFrame(rows)
    # 夜の中のばらつきが誤差で説明できるか（χ² / 自由度）
    for n, g in d[d.detected].groupby('night'):
        w = 1 / g.delta_err_kms ** 2
        m = np.sum(w * g.delta_kms) / w.sum()
        d.loc[g.index, 'night_chi2_dof'] = float(np.sum(w * (g.delta_kms - m) ** 2) / max(len(g) - 1, 1))

    use = d[d.night_applied]
    nights = list(dict.fromkeys(use.night))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for j, n in enumerate(nights):
        g = use[use.night == n]
        nd, ne = g.night_delta_kms.iloc[0], g.night_delta_err_kms.iloc[0]
        ax.add_patch(plt.Rectangle((nd - ne, j - 0.35), 2 * ne, 0.7, color=COLOR[n], alpha=0.2, lw=0))
        ax.plot([nd, nd], [j - 0.35, j + 0.35], color=COLOR[n], lw=2)
        yy = j + np.linspace(-0.25, 0.25, len(g)) if len(g) > 1 else [j]
        ok = g.detected.values
        ax.errorbar(g.delta_kms[ok], np.asarray(yy)[ok], xerr=g.delta_err_kms[ok], fmt='o', color=COLOR[n], mec='k', ms=5, capsize=2)
        ax.errorbar(g.delta_kms[~ok], np.asarray(yy)[~ok], xerr=g.delta_err_kms[~ok], fmt='o', mfc='none', color=COLOR[n], ms=5, capsize=2)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(nights)))
    ax.set_yticklabels([f"{n[:4]}-{n[4:6]}-{n[6:8]} {cfg.nights[n]['object']}" for n in nights])
    ax.invert_yaxis()
    ax.set_xlabel('比較光で決めた波長 − 大気の H₂O 線の波長 δ [km/s]（補正の前）')
    ax.legend([plt.Line2D([], [], marker='o', ls='', color='#555', mec='k'), plt.Line2D([], [], marker='o', ls='', mfc='none', color='#555'),
               plt.Line2D([], [], color='#555', lw=2), plt.Rectangle((0, 0), 1, 1, fc='#555', alpha=0.2)],
              ['天体フレーム 1 枚（検出）', '天体フレーム 1 枚（Δχ² < 25）', '夜の和の δ（補正に使った値）', '夜の和の δ の ±1σ'],
              bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    out = P / 'figs'
    fig.savefig(out / 'fig_telluric_per_frame.png', dpi=120, bbox_inches='tight')
    d.to_csv(out / 'fig_telluric_per_frame.csv', index=False)
    print(d.groupby('night').agg(n=('file', 'size'), detected=('detected', 'sum'), chi2_dof=('night_chi2_dof', 'first'),
                                 err_med=('delta_err_kms', 'median')).round(2))


if __name__ == '__main__':
    main()
