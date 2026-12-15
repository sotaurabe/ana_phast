"""パイプラインの出力から図を作る（1 図 1 パネル、凡例は枠外、図と同名の CSV）。

    python tools/make_qa.py            # products/figs/ に出す
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anaphast import pipeline  # noqa: E402

plt.rcParams['font.family'] = ['Hiragino Sans', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
C = 299792.458
NC = {'20220903': '#2ca02c', '20220927': '#1f77b4', '20221103': '#9467bd',
      '20230121_arpsc': '#8c564b', '20230724_IMPeg': '#ff7f0e'}

cfg = pipeline.load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'phast.json'))
P = cfg['products_root']
FIG = os.path.join(P, 'figs')
os.makedirs(FIG, exist_ok=True)
NIGHTS = list(cfg['nights'])
LAB = {n: f"{n[:4]}-{n[4:6]}-{n[6:8]} {cfg['nights'][n]['object']}" for n in NIGHTS}


def save(fig, name, df):
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=120, bbox_inches='tight')
    df.to_csv(os.path.join(FIG, name + '.csv'), index=False)
    plt.close(fig)
    print('saved', name)


fr = {n: pd.read_csv(os.path.join(P, n, 'frames.csv')) for n in NIGHTS}
cp = {n: pd.read_csv(os.path.join(P, n, 'comps.csv')) for n in NIGHTS}
cmpn = {n: pd.read_csv(os.path.join(P, n, 'compare_notebook.csv')) for n in NIGHTS
        if os.path.exists(os.path.join(P, n, 'compare_notebook.csv'))}

# ---------------------------------------------------------------- 1. 改善後の処理の流れ
steps = [
    ('台帳', 'io.inventory', '全 fits の種類・露光時間・CCD 温度。\n時刻はヘッダ 1 行目の書き込み時刻（JST）＝露光終了', 'P4'),
    ('一次処理', 'calib', 'フラット割り。ダークは露光時間と CCD 温度（差 2 °C 以内）が\n合うときだけ引く。使ったものを calib.json に記録', ''),
    ('星の位置', 'extract.fit_trace', '列をまとめたプロファイルで星の行を決め、\n200 列ごとのガウスを 1 次式で結ぶ', ''),
    ('1 次元化', 'extract.extract', '星 ±3σ − 空（±5〜8σ の中央値）。宇宙線を除き、\n背景で決まる誤差も出す', ''),
    ('比較光の線', 'wavecal.measure_lines', 'Ne 5 本の中心を正しい範囲のガウスで測る', 'P2'),
    ('比較光の良し悪し', 'wavecal.solve', 'Ne 6506.5 Å 線の S/N < 8 は「線なし」。\n強い線の残差 > 0.08 Å も外す', 'P3'),
    ('波長解', 'wavecal.solve', '2 次式 λ = c0 + c1 x + c2 x²。弱い線が使えないときは\n曲率 c2 を 4 夜の値に固定', 'P1'),
    ('フレームごとの波長', 'pipeline.run_night', '前後の使える比較光を星の行で測り直し、時刻で内挿。\n1 枚では線が弱い夜は、その夜の比較光を全部足して測る', 'P3'),
    ('重心補正', 'bary.v_bc_kms', '露光中央の時刻で v_bc を計算し λ(1 + v_bc/c)', 'P5'),
    ('出力', 'products/<night>/', 'frames.csv・comps.csv・spectra/・stack_bary.csv', ''),
]
fig, ax = plt.subplots(figsize=(11, 7.6))
ax.set_xlim(0, 11); ax.set_ylim(-0.6, len(steps) - 0.4); ax.invert_yaxis(); ax.axis('off')
for i, (st, fn, what, tag) in enumerate(steps):
    fc = '#fde0dc' if tag else '#e8eef7'
    ec = '#d62728' if tag else '#4a6fa5'
    ax.add_patch(FancyBboxPatch((0.1, i - 0.36), 2.4, 0.72, boxstyle='round,pad=0.02', fc=fc, ec=ec, lw=1.4))
    ax.text(1.3, i, st, ha='center', va='center', fontsize=10.5, weight='bold')
    ax.text(2.7, i, fn, ha='left', va='center', fontsize=8.5, family='monospace')
    ax.text(5.0, i, what, ha='left', va='center', fontsize=8.5)
    if tag:
        ax.add_patch(FancyBboxPatch((10.25, i - 0.2), 0.6, 0.4, boxstyle='round,pad=0.02', fc='#d62728', ec='none'))
        ax.text(10.55, i, tag, ha='center', va='center', color='white', fontsize=9, weight='bold')
    if i < len(steps) - 1:
        ax.annotate('', xy=(1.3, i + 0.62), xytext=(1.3, i + 0.38), arrowprops=dict(arrowstyle='->', color='#4a6fa5'))
for x, t, ha in [(1.3, '工程', 'center'), (2.7, 'コード', 'left'), (5.0, '中身', 'left'), (10.55, '改善', 'center')]:
    ax.text(x, -0.75, t, ha=ha, va='bottom', fontsize=10, weight='bold')
ax.legend([plt.Rectangle((0, 0), 1, 1, fc='#fde0dc', ec='#d62728'), plt.Rectangle((0, 0), 1, 1, fc='#e8eef7', ec='#4a6fa5')],
          ['今回直した工程（P1〜P5）', 'ノートブックと同じ考え方の工程'], bbox_to_anchor=(1.0, 0.0), loc='upper right', ncol=2, frameon=False)
save(fig, 'fig_flow_new', pd.DataFrame(steps, columns=['step', 'code', 'what', 'improvement']))

# ---------------------------------------------------------------- 2. 夜ごとの比較光の内訳
rows = []
for n in NIGHTS:
    c = cp[n]
    nolines = c.reason.fillna('').str.contains('線が写っていない').sum()
    rows.append(dict(night=n, usable=int(c.ok.sum()), no_lines=int(nolines), rejected_other=int(len(c) - c.ok.sum() - nolines),
                     total=len(c)))
d2 = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(d2))
ax.barh(y, d2.usable, color='#2ca02c', label='使える')
ax.barh(y, d2.no_lines, left=d2.usable, color='#d62728', label='線が写っていない（S/N < 8）')
ax.barh(y, d2.rejected_other, left=d2.usable + d2.no_lines, color='#ff7f0e', label='線はあるが残差・誤差で外した')
for i, r in d2.iterrows():
    ax.text(r.total + 0.5, i, f'{r.usable} / {r.total}', va='center', fontsize=9)
ax.set_yticks(y); ax.set_yticklabels([LAB[n] for n in d2.night]); ax.invert_yaxis()
ax.set_xlabel('比較光の枚数 [枚]'); ax.set_xlim(0, 42)
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
save(fig, 'fig_comps_per_night', d2)

# ---------------------------------------------------------------- 3. 夜ごとの科学フレームの波長の出どころ
rows = []
for n in NIGHTS:
    f = fr[n]
    ws = f.get('wave_source', pd.Series([np.nan] * len(f))).fillna('')
    rows.append(dict(night=n, interp=int((ws == 'interp').sum()), nearest=int((ws == 'nearest').sum()),
                     stacked=int((ws == 'night_comp_stack').sum()),
                     borrowed=int(ws.str.startswith('borrowed').sum()),
                     no_star=int((f.status == '星が見つからない').sum()), no_comp=int((f.status == '使える比較光なし').sum()),
                     total=len(f)))
d3 = pd.DataFrame(rows)
cols = [('interp', '#2ca02c', '前後 2 枚の比較光で内挿'), ('nearest', '#98df8a', '片側 1 枚の比較光'),
        ('stacked', '#bcbd22', 'その夜の比較光を全部足して測った'), ('borrowed', '#8c564b', '別の夜の解を借用'), ('no_star', '#7f7f7f', '星が見つからない'), ('no_comp', '#d62728', '使える比較光なし')]
fig, ax = plt.subplots(figsize=(8, 3.6))
left = np.zeros(len(d3))
for k, c, lab in cols:
    ax.barh(np.arange(len(d3)), d3[k], left=left, color=c, label=lab); left += d3[k]
for i, r in d3.iterrows():
    ax.text(r.total + 0.3, i, f'{r.total} 枚', va='center', fontsize=9)
ax.set_yticks(np.arange(len(d3))); ax.set_yticklabels([LAB[n] for n in d3.night]); ax.invert_yaxis()
ax.set_xlabel('科学フレームの枚数 [枚]'); ax.set_xlim(0, 25)
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
save(fig, 'fig_frames_wave_source', d3)

# ---------------------------------------------------------------- 4. 改善前後の波長の差（Hα の位置）
rows = []
for n, d in cmpn.items():
    for r in d.itertuples():
        rows.append(dict(night=n, file=r.file, dv_wave_kms=getattr(r, 'dv_wave_kms', np.nan),
                         dv_total_kms=getattr(r, 'dv_total_kms', np.nan),
                         notebook_failed=not np.isfinite(getattr(r, 'dv_wave_kms', np.nan))))
d4 = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 4))
for j, n in enumerate(NIGHTS):
    g = d4[d4.night == n]
    ok = g[~g.notebook_failed & (g.dv_wave_kms.abs() < 60)]
    big = g[~g.notebook_failed & (g.dv_wave_kms.abs() >= 60)]
    ax.scatter(ok.dv_wave_kms, [j] * len(ok) + np.random.default_rng(j).uniform(-0.15, 0.15, len(ok)), color=NC[n], s=26, ec='k', lw=0.3, zorder=3)
    for sgn, mk in ((1, '>'), (-1, '<')):
        b = big[np.sign(big.dv_wave_kms) == sgn]
        if len(b):
            ax.scatter([58 * sgn] * len(b), [j] * len(b), marker=mk, color=NC[n], s=60, ec='k', lw=0.3, zorder=3)
    nf = int(g.notebook_failed.sum())
    ax.text(62, j, f'失敗 {nf} 枚' + (f'・枠外 {len(big)} 枚' if len(big) else ''), va='center', fontsize=8.5)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlim(-60, 60)
ax.set_yticks(range(len(NIGHTS))); ax.set_yticklabels([LAB[n] for n in NIGHTS]); ax.invert_yaxis()
ax.set_xlabel('改善前 − 改善後 の波長の差（Hα の位置、重心補正の前）[km/s]')
save(fig, 'fig_wave_before_after', d4)

# ---------------------------------------------------------------- 5. 重心補正の大きさ（科学フレームごと）
rows = []
for n in NIGHTS:
    f = fr[n][fr[n].status == 'ok']
    for r in f.itertuples():
        rows.append(dict(night=n, file=r.file, t_mid_utc=r.t_mid_utc, v_bc_kms=r.v_bc_kms,
                         jd_header_minus_true_h=r.jd_header_minus_true_h))
d5 = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 3.8))
for j, n in enumerate(NIGHTS):
    g = d5[d5.night == n]
    ax.scatter(g.v_bc_kms, [j] * len(g), color=NC[n], s=30, ec='k', lw=0.3, zorder=3)
ax.axvline(0, color='#888', lw=0.8)
ax.set_xlim(-35, 30)
ax.set_yticks(range(len(NIGHTS))); ax.set_yticklabels([LAB[n] for n in NIGHTS]); ax.invert_yaxis()
ax.set_xlabel('太陽系重心補正の速度 $v_{\\rm bc}$ [km/s]（露光中央の時刻で計算）')
save(fig, 'fig_vbc_per_frame', d5)

# ---------------------------------------------------------------- 6. 夜ごとの波長の時間変化（日データ）
for n in NIGHTS:
    c = cp[n].copy(); f = fr[n]
    if not c.ok.any():
        continue
    c['t'] = pd.to_datetime(c.t_mid_utc)
    g = c[c.ok]
    disp = 0.0593
    ref = g.pix_6507.median()
    c['shift_kms'] = (c.pix_6507 - ref) * disp / 6506.528 * C
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r in f[f.status == 'ok'].itertuples():
        t1 = pd.to_datetime(r.t_mid_utc); h = pd.Timedelta(seconds=r.exptime_s / 2)
        ax.axvspan(t1 - h, t1 + h, color=NC[n], alpha=0.18, lw=0)
    ax.plot(c[c.ok].t, c[c.ok].shift_kms, 'o-', color='k', ms=4, lw=0.8, label='使える比較光')
    nl = c[~c.ok & c.reason.fillna('').str.contains('線が写っていない')]
    ax.plot(nl.t, [0] * len(nl), 'x', color='#d62728', ms=8, mew=2, ls='', label='線が写っていない比較光（位置なし）')
    oth = c[~c.ok & ~c.reason.fillna('').str.contains('線が写っていない')]
    ax.plot(oth.t, oth.shift_kms, 's', mfc='none', color='#ff7f0e', ms=6, ls='', label='外した比較光')
    ax.axhline(0, color='#888', lw=0.6)
    ax.set_xlabel('時刻 [UT]'); ax.set_ylabel('Ne 6506.5 Å 線の位置の変化 [km/s]')
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    hd = [plt.Rectangle((0, 0), 1, 1, fc=NC[n], alpha=0.25)] + ax.get_legend_handles_labels()[0]
    lb = ['科学フレームの露光'] + ax.get_legend_handles_labels()[1]
    ax.legend(hd, lb, bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, f'fig_night_{n}_wavecal', c.drop(columns='t'))

# ---------------------------------------------------------------- 7. 夜ごとの Hα（重心系、積算、連続光で規格化）
rows = []
for n in NIGHTS:
    s = pd.read_csv(os.path.join(P, n, 'stack_bary.csv'))
    m = (s.lambda_bary_A > 6535) & (s.lambda_bary_A < 6590) & (s.flux_adu != 0)
    s = s[m].copy()
    cm = ((s.lambda_bary_A > 6545) & (s.lambda_bary_A < 6553)) | ((s.lambda_bary_A > 6572) & (s.lambda_bary_A < 6580))
    cc = np.polyfit(s.lambda_bary_A[cm], s.flux_adu[cm], 1)
    s['norm'] = s.flux_adu / np.polyval(cc, s.lambda_bary_A)
    # 0.5 Å ごとに平均（表示用）
    b = np.arange(6535, 6590.01, 0.5)
    idx = np.digitize(s.lambda_bary_A, b)
    sb = s.groupby(idx).agg(lambda_bary_A=('lambda_bary_A', 'mean'), norm=('norm', 'mean'))
    sb['night'] = n
    rows.append(sb)
d7 = pd.concat(rows)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for k, n in enumerate(NIGHTS):
    g = d7[d7.night == n]
    ax.plot(g.lambda_bary_A, g.norm + 0.0 * k, color=NC[n], lw=1.2, label=LAB[n] + f"（{int((fr[n].status == 'ok').sum())} 枚）")
ax.axvline(6562.80, color='k', ls=':', lw=1)
ax.set_xlabel('波長（太陽系重心系、空気中）[Å]'); ax.set_ylabel('連続光で規格化した強度（0.5 Å 平均）')
ax.set_xlim(6535, 6590)
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
save(fig, 'fig_halpha_per_night', d7)

# ---------------------------------------------------------------- 8. EQ Peg の Hα ダイナミックスペクトル
n = '20221103'
f = fr[n][fr[n].status == 'ok'].sort_values('mjd_mid')
grid = np.arange(6550, 6576, 0.25)
rows, img = [], []
for r in f.itertuples():
    s = pd.read_csv(os.path.join(P, n, 'spectra', r.file.rsplit('.', 1)[0] + '.csv'))
    cm = ((s.lambda_bary_A > 6545) & (s.lambda_bary_A < 6553)) | ((s.lambda_bary_A > 6572) & (s.lambda_bary_A < 6580))
    cc = np.polyfit(s.lambda_bary_A[cm], s.flux_adu[cm], 1)
    norm = s.flux_adu / np.polyval(cc, s.lambda_bary_A)
    idx = np.digitize(s.lambda_bary_A, grid)
    v = pd.Series(norm.values).groupby(idx).mean().reindex(range(1, len(grid))).values
    img.append(v)
    for lam, val in zip(grid[:-1] + 0.125, v):
        rows.append(dict(file=r.file, t_mid_utc=r.t_mid_utc, lambda_bary_A=lam, norm=val))
img = np.array(img)
t = pd.to_datetime(f.t_mid_utc)
hrs = (t - t.iloc[0]).dt.total_seconds().values / 3600
fig, ax = plt.subplots(figsize=(7.5, 5))
vel = (grid - 6562.80) / 6562.80 * C
pc = ax.pcolormesh(vel, np.r_[hrs - 0.125, hrs[-1] + 0.125], np.clip(img, 0, None), cmap='Reds', shading='flat',
                   vmin=0.5, vmax=np.nanpercentile(img, 99))
ax.set_xlabel('Hα からの速度（太陽系重心系）[km/s]')
ax.set_ylabel(f'時間 [時]（{t.iloc[0]:%H:%M} UT から）')
cb = fig.colorbar(pc, ax=ax); cb.set_label('連続光で規格化した強度（0.25 Å 平均）')
save(fig, 'fig_eqpeg_20221103_dynamic', pd.DataFrame(rows))

# ---------------------------------------------------------------- 9. EQ Peg の Hα EW の時間変化
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.errorbar(t, f.ew_emission_A, yerr=f.ew_emission_err_A, fmt='o', color=NC[n], ms=5, ecolor='#555', capsize=2)
ax.set_xlabel('露光中央の時刻 [UT]'); ax.set_ylabel('Hα 輝線の等価幅 [Å]\n（±3 Å、輝線を正）')
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
save(fig, 'fig_eqpeg_20221103_ew', f[['file', 't_mid_utc', 'ew_emission_A', 'ew_emission_err_A', 'v_centroid_kms', 'snr_pix']])
