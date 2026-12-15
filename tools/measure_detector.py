"""検出器のゲイン（e⁻/ADU）と読み出し雑音を、同じ日に撮ったフラット 5 s とダーク 5 s の組から測る（M5）。

フォトントランスファー法（Janesick 2001）:
    g = (⟨F1⟩ + ⟨F2⟩ − ⟨D1⟩ − ⟨D2⟩) / (Var(F1 − F2) − Var(D1 − D2))
    RN [ADU] = sqrt(Var(D1 − D2) / 2)
ここで F はフラット、D はダーク。差を取るので固定パターン（画素ごとの感度差）は消える。
フラットの明るさが違う領域ごとに g を求め、中央値を採る。

    python tools/measure_detector.py      # products/detector.json と figs/fig_detector_ptc.{png,csv}
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anaphast import config, fitsio, inventory  # noqa: E402

BOX = 64      # 統計を取る小領域の大きさ [pix]


def main():
    cfg = config.load()
    night = '20221103'             # フラット・ダーク 5 s がそろっている夜（どちらも 2022-09-05 撮影）
    inv = inventory.build(cfg.data_root / night, cfg.nights[night]['prefix'], cfg)
    flats = inv[inv.kind == 'flat'].path.tolist()
    darks = inv[(inv.kind == 'dark') & np.isclose(inv.exptime_s, 5)].path.tolist()
    F = [fitsio.read_image(p) for p in flats]
    D = [fitsio.read_image(p) for p in darks]
    var_dd = np.median([np.var((a - b)[900:1500, 200:2500]) for a, b in itertools.combinations(D, 2)])
    dmean = np.mean([d[900:1500, 200:2500].mean() for d in D])
    rows = []
    for (i, a), (j, b) in itertools.combinations(enumerate(F), 2):
        diff = a - b
        for y in range(900, 1500, BOX):
            for x in range(200, 2500, BOX):
                sa, sb = a[y:y + BOX, x:x + BOX], b[y:y + BOX, x:x + BOX]
                sig = sa.mean() + sb.mean() - 2 * dmean
                v = np.var(diff[y:y + BOX, x:x + BOX]) - var_dd
                if v > 0 and sig > 0:
                    rows.append(dict(pair=f'{i}-{j}', y=y, x=x, signal_adu=sig / 2, var_adu2=v / 2, gain=sig / v))
    df = pd.DataFrame(rows)
    gain = float(df.gain.median())
    rn_adu = float(np.sqrt(var_dd / 2))
    out = dict(gain_e_per_adu=round(gain, 3), read_noise_adu=round(rn_adu, 2), read_noise_e=round(rn_adu * gain, 2),
               n_flat=len(F), n_dark=len(D), flats=[os.path.basename(p) for p in flats],
               darks=[os.path.basename(p) for p in darks],
               method='フォトントランスファー法（Janesick 2001）、64 pix 四方ごとの中央値。読み出し雑音はダーク 5 s の差から（5 s の暗電流の揺らぎを含む上限値）')
    os.makedirs(cfg.products_root, exist_ok=True)
    json.dump(out, open(cfg.products_root / 'detector.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Hiragino Sans', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(df.signal_adu, df.var_adu2, s=4, alpha=0.3, color='#1f77b4', label='64 pix 四方の領域（フラットの組ごと）')
    xs = np.linspace(0, df.signal_adu.max() * 1.05, 50)
    ax.plot(xs, xs / gain, color='k', lw=1.2, label=f'分散 = 信号 / g（g = {gain:.2f} e⁻/ADU）')
    ax.set_xlabel('フラットの信号（ダークを引いた平均）[ADU]')
    ax.set_ylabel('揺らぎの分散 [ADU²]')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    figdir = cfg.products_root / 'figs'
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(figdir / 'fig_detector_ptc.png', dpi=120, bbox_inches='tight')
    df.to_csv(figdir / 'fig_detector_ptc.csv', index=False)


if __name__ == '__main__':
    main()
