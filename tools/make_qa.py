"""パイプラインの出力から確認用の図を作る（1 図 1 パネル、凡例は枠外、図と同名の CSV を同じ場所に置く）。

    python tools/make_qa.py            # products/figs/ に出す

用語: 天体フレーム = 目的星を撮ったフレーム（SCAT の解析と同じ呼び方）。比較光 = Ne ランプのフレーム。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anaphast import config  # noqa: E402
from anaphast.config import C_KMS  # noqa: E402

plt.rcParams.update({'font.family': ['Hiragino Sans', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 10})

CFG = config.load()
P = CFG.products_root
FIG = P / 'figs'
FIG.mkdir(parents=True, exist_ok=True)
NIGHTS = list(CFG.nights)
# 夜ごとの色。HR 1099 はリポジトリ共通の青 #1f77b4
COLOR = {'20220903': '#2ca02c', '20220927': '#1f77b4', '20221103': '#9467bd',
         '20230121_arpsc': '#8c564b', '20230724_IMPeg': '#ff7f0e'}
LABEL = {n: f"{n[:4]}-{n[4:6]}-{n[6:8]} {CFG.nights[n]['object']}" for n in NIGHTS}
HALPHA = CFG.halpha['lambda_A']


def load(night, name):
    return pd.read_csv(P / night / name)


def summary(night):
    return json.loads((P / night / 'night_summary.json').read_text())


def save(fig, name, table):
    fig.savefig(FIG / f'{name}.png', dpi=120, bbox_inches='tight')
    table.to_csv(FIG / f'{name}.csv', index=False)
    plt.close(fig)
    print('saved', name)


def night_axis(ax):
    ax.set_yticks(range(len(NIGHTS)))
    ax.set_yticklabels([LABEL[n] for n in NIGHTS])
    ax.invert_yaxis()


def normalize(lam, flux):
    """Hα の両側の窓の 1 次式で割る。"""
    cont = np.zeros(lam.size, bool)
    for a, b in CFG.halpha['cont_A']:
        cont |= (lam > a) & (lam < b)
    return flux / np.polyval(np.polyfit(lam[cont], flux[cont], 1), lam)


# ------------------------------------------------------------------------------------------- 流れ
def fig_flow():
    steps = [
        ('台帳', 'inventory.build', '種類はファイル名から、時刻はヘッダ 1 行目の書き込み時刻\n（JST、露光終了）から。ヘッダの誤りは記録だけ', 'P4 M6'),
        ('ダーク・フラット', 'calib', '全部の夜から選ぶ。ダークは CCD 温度の差 2 °C 以内だけ。\nフラットは画素ごとの感度差だけを残す', 'M1'),
        ('星の位置', 'trace.find', '列をまとめた刈り込み平均で星の行を決め、\n200 列ごとのガウスを 1 次式で結ぶ', ''),
        ('1 次元化', 'extract.extract', '空を引き、宇宙線を除いて最適抽出（Horne 1986）。\n分散は空の実測のばらつき＋星の光子雑音（ゲイン実測）', 'M5'),
        ('比較光の線', 'wavecal.measure_lines', 'Ne 5 本の中心を正しい範囲のガウスで測る。\n線の FWHM を分解能として記録', 'P2 M2'),
        ('比較光の良し悪し', 'wavecal.solve', 'Ne 6506.5 Å 線の S/N < 8 は「線なし」。\n分散・中心波長・強い線の残差でも外す', 'P3'),
        ('波長解', 'wavecal.solve', '2 次式 λ = c0 + c1 (x − x0) + c2 (x − x0)²。\n弱い線が使えないときは曲率 c2 を固定', 'P1'),
        ('天体フレームの波長', 'pipeline.wavelength_for_frame', '前後の使える比較光を星の行で測り直し時刻で内挿。\n無い夜はその夜の比較光を全部足して測る', 'P3'),
        ('重心補正', 'bary.v_bc_kms', '露光中央の時刻で v_bc を計算し λ (1 + v_bc / c)', 'P5'),
        ('ゼロ点の補正', 'telluric.check_zero_point', '夜の和（観測系）を大気の H₂O 線と比べて\nずれ δ を測り、検出した夜は全フレームを補正', 'L2'),
        ('出力', 'products/<night>/', 'object_frames.csv・comps.csv・spectra/\nnight_summary.json（処理時間も記録）', 'L1'),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 8.4))
    ax.set_xlim(0, 11.5); ax.set_ylim(len(steps) - 0.4, -1.0); ax.axis('off')
    for i, (step, code, what, tag) in enumerate(steps):
        fc, ec = ('#fde0dc', '#d62728') if tag else ('#e8eef7', '#4a6fa5')
        ax.add_patch(FancyBboxPatch((0.1, i - 0.36), 2.4, 0.72, boxstyle='round,pad=0.02', fc=fc, ec=ec, lw=1.4))
        ax.text(1.3, i, step, ha='center', va='center', fontsize=10.5, weight='bold')
        ax.text(2.7, i, code, ha='left', va='center', fontsize=8, family='monospace')
        ax.text(5.3, i, what, ha='left', va='center', fontsize=8.5)
        for k, t in enumerate(tag.split()):
            ax.add_patch(FancyBboxPatch((10.0 + 0.7 * k, i - 0.2), 0.6, 0.4, boxstyle='round,pad=0.02', fc='#d62728', ec='none'))
            ax.text(10.3 + 0.7 * k, i, t, ha='center', va='center', color='white', fontsize=8.5, weight='bold')
        if i < len(steps) - 1:
            ax.annotate('', xy=(1.3, i + 0.62), xytext=(1.3, i + 0.38), arrowprops=dict(arrowstyle='->', color='#4a6fa5'))
    for x, t, ha in [(1.3, '工程', 'center'), (2.7, 'コード', 'left'), (5.3, '中身', 'left'), (10.65, '改善', 'center')]:
        ax.text(x, -0.75, t, ha=ha, va='bottom', fontsize=10, weight='bold')
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc='#fde0dc', ec='#d62728'), plt.Rectangle((0, 0), 1, 1, fc='#e8eef7', ec='#4a6fa5')],
              ['見直しの改善点（P・M・L）を入れた工程', 'ノートブックと同じ考え方の工程'],
              bbox_to_anchor=(1.0, 0.0), loc='upper right', ncol=2, frameon=False)
    save(fig, 'fig_flow_new', pd.DataFrame(steps, columns=['step', 'code', 'what', 'improvement']))


# ------------------------------------------------------------------------------------------- 俯瞰
def fig_comps_per_night():
    rows = []
    for n in NIGHTS:
        c = load(n, 'comps.csv')
        nolines = c.reason.fillna('').str.contains('線が写っていない').sum()
        rows.append(dict(night=n, usable=int(c.ok.sum()), no_lines=int(nolines),
                         rejected_other=int(len(c) - c.ok.sum() - nolines), total=len(c)))
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(d))
    for key, color, label in [('usable', '#2ca02c', '使える'), ('no_lines', '#d62728', '線が写っていない（S/N < 8）'),
                              ('rejected_other', '#ff7f0e', '線はあるが残差・分散で外した')]:
        ax.barh(range(len(d)), d[key], left=left, color=color, label=label)
        left += d[key]
    for i, r in d.iterrows():
        ax.text(r.total + 0.5, i, f'{r.usable} / {r.total}', va='center', fontsize=9)
    night_axis(ax)
    ax.set_xlabel('比較光の枚数 [枚]'); ax.set_xlim(0, 42)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_comps_per_night', d)


def fig_frames_wave_source():
    rows = []
    for n in NIGHTS:
        f = load(n, 'object_frames.csv')
        ws = f.get('wave_source', pd.Series('', index=f.index)).fillna('')
        rows.append(dict(night=n, interp=int((ws == 'interp').sum()), nearest=int((ws == 'nearest').sum()),
                         stacked=int((ws == 'night_comp_stack').sum()), borrowed=int(ws.str.startswith('borrowed').sum()),
                         no_star=int((f.status == '星が見つからない').sum()), total=len(f)))
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(d))
    for key, color, label in [('interp', '#2ca02c', '前後 2 枚の比較光で内挿'), ('nearest', '#98df8a', '片側 1 枚の比較光'),
                              ('stacked', '#bcbd22', 'その夜の比較光を全部足して測った'), ('borrowed', '#8c564b', '別の夜の解を借用'),
                              ('no_star', '#7f7f7f', '星が見つからない')]:
        ax.barh(range(len(d)), d[key], left=left, color=color, label=label)
        left += d[key]
    for i, r in d.iterrows():
        ax.text(r.total + 0.3, i, f'{r.total} 枚', va='center', fontsize=9)
    night_axis(ax)
    ax.set_xlabel('天体フレームの枚数 [枚]'); ax.set_xlim(0, 25)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_frames_wave_source', d)


def fig_calib_temperature():
    """M1: 天体フレームの CCD 温度と、同じ露光時間のダーク（全部の夜）の温度。"""
    lib_rows, obj_rows = [], []
    for n in NIGHTS:
        inv = load(n, 'inventory.csv')
        obj = inv[inv.kind == 'object']
        obj_rows += [dict(night=n, file=r.file, kind='object', exptime_s=r.exptime_s, ccd_temp=r.ccd_temp) for r in obj.itertuples()]
        lib_rows += [dict(folder=n, file=r.file, kind='dark', exptime_s=r.exptime_s, ccd_temp=r.ccd_temp)
                     for r in inv[inv.kind == 'dark'].itertuples()]
    darks = pd.DataFrame(lib_rows).drop_duplicates('file')
    objs = pd.DataFrame(obj_rows)
    tol = CFG.calib['dark_max_dtemp']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    rows = []
    for j, n in enumerate(NIGHTS):
        o = objs[objs.night == n]
        t0, exp = o.ccd_temp.mean(), o.exptime_s.iloc[0]
        ax.add_patch(plt.Rectangle((t0 - tol, j - 0.3), 2 * tol, 0.6, fc=COLOR[n], alpha=0.15, lw=0))
        ax.scatter(o.ccd_temp, np.full(len(o), j), marker='|', s=200, color=COLOR[n], lw=2)
        d = darks[np.isclose(darks.exptime_s, exp)]
        ax.scatter(d.ccd_temp, np.full(len(d), j) + 0.18, marker='x', color='k', s=30)
        info = json.loads((P / n / 'calib.json').read_text())['dark_object']
        rows += [dict(night=n, object_temp_mean=t0, exptime_s=exp, dark_temps=' '.join(f'{t:.1f}' for t in d.ccd_temp),
                      dark_used=info.get('used'), note=info.get('note', ''))]
    night_axis(ax)
    ax.set_xlabel('CCD 温度 [°C]')
    ax.legend([plt.Line2D([], [], marker='|', ls='', color='k', ms=12, mew=2), plt.Line2D([], [], marker='x', ls='', color='k'),
               plt.Rectangle((0, 0), 1, 1, fc='#888', alpha=0.3)],
              ['天体フレーム', '同じ露光時間のダーク（全部の夜）', f'天体フレームの平均 ± {tol:g} °C'],
              bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_calib_temperature', pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------- 分類
def fig_wave_before_after():
    d = pd.concat([load(n, 'compare_notebook.csv') for n in NIGHTS], ignore_index=True)
    d['notebook_failed'] = d.dv_wave_kms.isna()
    fig, ax = plt.subplots(figsize=(8, 4))
    rng = np.random.default_rng(0)
    for j, n in enumerate(NIGHTS):
        g = d[d.night == n]
        ok = g[g.dv_wave_kms.abs() < 60]
        ax.scatter(ok.dv_wave_kms, j + rng.uniform(-0.15, 0.15, len(ok)), color=COLOR[n], s=26, ec='k', lw=0.3, zorder=3)
        big = g[g.dv_wave_kms.abs() >= 60]
        for sgn, mk in ((1, '>'), (-1, '<')):
            b = big[np.sign(big.dv_wave_kms) == sgn]
            ax.scatter(np.full(len(b), 58 * sgn), np.full(len(b), j), marker=mk, color=COLOR[n], s=60, ec='k', lw=0.3, zorder=3)
        ax.text(62, j, f'失敗 {int(g.notebook_failed.sum())} 枚' + (f'・枠外 {len(big)} 枚' if len(big) else ''), va='center', fontsize=8.5)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlim(-60, 60)
    night_axis(ax)
    ax.set_xlabel('改善前 − 改善後 の波長の差（Hα の位置、重心補正の前）[km/s]')
    save(fig, 'fig_wave_before_after', d)


def fig_telluric_zero_point():
    """L2: 大気の H₂O 線で測った波長のゼロ点のずれ δ。"""
    rows = []
    for n in NIGHTS:
        t = summary(n)['telluric']
        rows.append(dict(night=n, delta_kms=t.get('delta_kms'), delta_err_kms=t.get('delta_err_kms'),
                         dchi2_detect=t.get('dchi2_detect'), detected=t.get('detected', False)))
    d = pd.DataFrame(rows)
    nb = pd.concat([load(n, 'compare_notebook.csv') for n in NIGHTS])
    nb_med = nb.dv_wave_kms[nb.dv_wave_kms.abs() < 60].median()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, r in d.iterrows():
        if r.detected:
            ax.errorbar(r.delta_kms, j, xerr=r.delta_err_kms, fmt='o', color=COLOR[r.night], ms=7, mec='k', capsize=3)
        else:
            ax.text(10.8, j, f'検出できず（Δχ² = {r.dchi2_detect:.0f}）', ha='left', va='center', fontsize=8.5, color='#666', clip_on=False)
    ax.axvline(0, color='k', lw=0.8)
    ax.axvline(nb_med, color='#d62728', ls='--', lw=1.2, label=f'改善前の手順のずれ（中央値 {nb_med:.1f} km/s）')
    ax.set_xlim(-25, 10)
    night_axis(ax)
    ax.set_xlabel('比較光で決めた波長 − 大気の H₂O 線の波長 δ [km/s]\n（検出した夜は、この δ を引いて補正した）')
    ax.legend(bbox_to_anchor=(0.0, 1.02), loc='lower left', frameon=False)
    save(fig, 'fig_telluric_zero_point', d)


def fig_telluric_fit(night='20220927'):
    t = load(night, 'telluric_fit.csv')
    m = (t.lambda_obs_A > 6510) & (t.lambda_obs_A < 6560)
    t = t[m]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(t.lambda_obs_A, t.flux_norm, color=COLOR[night], lw=0.8, label=f'{LABEL[night]} の夜の和（観測系、連続光で規格化）')
    ax.plot(t.lambda_obs_A, t.model_norm, color='k', lw=1.2, label='大気の透過率モデル（H₂O、ずれ δ を当てた後）')
    ax.set_xlabel('波長（観測系、空気中）[Å]'); ax.set_ylabel('規格化した強度')
    ax.legend(bbox_to_anchor=(0.0, 1.02), loc='lower left', frameon=False, ncol=2, fontsize=8.5)
    save(fig, f'fig_telluric_fit_{night}', t)


def fig_snr_optimal_vs_box():
    """M5: 最適抽出とボックスの和の S/N（1 画素あたり）。"""
    d = pd.concat([load(n, 'object_frames.csv').assign(night=n) for n in NIGHTS])
    d = d[d.status == 'ok']
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for n in NIGHTS:
        g = d[d.night == n]
        ax.scatter(g.snr_pix_box, g.snr_pix, color=COLOR[n], s=30, ec='k', lw=0.3, label=LABEL[n])
    lim = [0, d[['snr_pix', 'snr_pix_box']].max().max() * 1.1]
    ax.plot(lim, lim, color='#888', lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('ボックスの和の S/N（1 画素あたり）'); ax.set_ylabel('最適抽出の S/N（1 画素あたり）')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_snr_optimal_vs_box', d[['night', 'file', 'snr_pix_box', 'snr_pix']])


def fig_resolution():
    """M2: 比較光の強い 3 本の FWHM（夜ごと）。"""
    rows = []
    for n in NIGHTS:
        c = load(n, 'comps.csv')
        c = c[c.ok]
        for col in ('fwhm_kms_6507', 'fwhm_kms_6533', 'fwhm_kms_6599'):
            rows += [dict(night=n, line=col[-4:], fwhm_kms=v) for v in c[col].dropna()]
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, n in enumerate(NIGHTS):
        g = d[d.night == n]
        if len(g):
            ax.scatter(g.fwhm_kms, j + np.random.default_rng(j).uniform(-0.18, 0.18, len(g)), s=10, color=COLOR[n], alpha=0.6)
            ax.plot([g.fwhm_kms.median()] * 2, [j - 0.3, j + 0.3], color='k', lw=2)
    ax.axvline(C_KMS / 19100, color='#d62728', ls='--', lw=1.2, label='R = 19100（卒論が引用する値、柳田 卒論）')
    night_axis(ax)
    ax.set_xlabel('比較光の Ne 線の FWHM [km/s]')
    ax.legend([plt.Line2D([], [], marker='o', ls='', color='#888', ms=4), plt.Line2D([], [], color='k', lw=2),
               plt.Line2D([], [], color='#d62728', ls='--')],
              ['線 1 本（使える比較光の強い 3 本）', '夜の中央値', 'R = 19100（卒論が引用する値、柳田 卒論）'],
              bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_resolution_per_night', d)


def fig_timing():
    """L1: 夜ごと・工程ごとの処理時間。"""
    rows = [dict(night=n, step=k, sec=v) for n in NIGHTS for k, v in summary(n)['timing_s'].items()]
    d = pd.DataFrame(rows)
    steps = list(dict.fromkeys(d.step))
    cmap = plt.get_cmap('tab10')
    fig, ax = plt.subplots(figsize=(8, 3.8))
    left = np.zeros(len(NIGHTS))
    for k, s in enumerate(steps):
        v = np.array([d[(d.night == n) & (d.step == s)].sec.sum() for n in NIGHTS])
        ax.barh(range(len(NIGHTS)), v, left=left, color=cmap(k), label=s)
        left += v
    for j, n in enumerate(NIGHTS):
        nobj = summary(n)['n_object']
        ax.text(left[j] + 0.1, j, f'{left[j]:.1f} s（ノートブックなら約 {1.8 * nobj + 0.65:.0f} s）', va='center', fontsize=8.5)
    night_axis(ax)
    ax.set_xlabel('処理時間 [s]（1 夜を 1 プロセスで）'); ax.set_xlim(0, 12)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_timing_per_night', d)


def fig_vbc():
    d = pd.concat([load(n, 'object_frames.csv').assign(night=n) for n in NIGHTS])
    d = d[d.status == 'ok']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, n in enumerate(NIGHTS):
        g = d[d.night == n]
        ax.scatter(g.v_bc_kms, np.full(len(g), j), color=COLOR[n], s=30, ec='k', lw=0.3, zorder=3)
    ax.axvline(0, color='#888', lw=0.8)
    ax.set_xlim(-35, 30)
    night_axis(ax)
    ax.set_xlabel('太陽系重心補正の速度 $v_{\\rm bc}$ [km/s]（露光中央の時刻で計算）')
    save(fig, 'fig_vbc_per_frame', d[['night', 'file', 't_mid_utc', 'v_bc_kms', 'jd_header_minus_true_h']])


# ------------------------------------------------------------------------------------------- 個票
def fig_night_wavecal(n):
    c = load(n, 'comps.csv')
    if not c.ok.any():
        return
    f = load(n, 'object_frames.csv')
    c['t'] = pd.to_datetime(c.t_mid_utc)
    ref = c[c.ok].pix_6507.median()
    c['shift_kms'] = (c.pix_6507 - ref) * 0.0593 / 6506.528 * C_KMS
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r in f[f.status == 'ok'].itertuples():
        t1, h = pd.to_datetime(r.t_mid_utc), pd.Timedelta(seconds=r.exptime_s / 2)
        ax.axvspan(t1 - h, t1 + h, color=COLOR[n], alpha=0.18, lw=0)
    ax.plot(c[c.ok].t, c[c.ok].shift_kms, 'o-', color='k', ms=4, lw=0.8, label='使える比較光')
    nolines = ~c.ok & c.reason.fillna('').str.contains('線が写っていない')
    ax.plot(c[nolines].t, np.zeros(nolines.sum()), 'x', color='#d62728', ms=8, mew=2, ls='', label='線が写っていない比較光（位置なし）')
    other = ~c.ok & ~nolines
    ax.plot(c[other].t, c[other].shift_kms, 's', mfc='none', color='#ff7f0e', ms=6, ls='', label='外した比較光')
    ax.axhline(0, color='#888', lw=0.6)
    ax.set_xlabel('時刻 [UT]'); ax.set_ylabel('Ne 6506.5 Å 線の位置の変化 [km/s]')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    h, lab = ax.get_legend_handles_labels()
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=COLOR[n], alpha=0.25)] + h, ['天体フレームの露光'] + lab,
              bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, f'fig_night_{n}_wavecal', c.drop(columns='t'))


def fig_halpha_per_night():
    rows = []
    bins = np.arange(6535, 6590.01, 0.5)
    for n in NIGHTS:
        s = load(n, 'stack_bary.csv')
        s = s[(s.lambda_bary_A > 6535) & (s.lambda_bary_A < 6590) & (s.n_frames > 0)]
        s = s.assign(norm=normalize(s.lambda_bary_A.values, s.flux_adu.values))
        b = s.groupby(np.digitize(s.lambda_bary_A, bins)).agg(lambda_bary_A=('lambda_bary_A', 'mean'), norm=('norm', 'mean'))
        rows.append(b.assign(night=n))
    d = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for n in NIGHTS:
        g = d[d.night == n]
        ax.plot(g.lambda_bary_A, g.norm, color=COLOR[n], lw=1.2, label=f"{LABEL[n]}（{summary(n)['n_object_ok']} 枚）")
    ax.axvline(HALPHA, color='k', ls=':', lw=1)
    ax.set_xlabel('波長（太陽系重心系、空気中）[Å]'); ax.set_ylabel('連続光で規格化した強度（0.5 Å 平均）')
    ax.set_xlim(6535, 6590)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
    save(fig, 'fig_halpha_per_night', d)


def fig_eqpeg(n='20221103'):
    f = load(n, 'object_frames.csv')
    f = f[f.status == 'ok'].sort_values('mjd_mid')
    grid = np.arange(6550, 6576, 0.25)
    rows, img = [], []
    for r in f.itertuples():
        s = load(n, f'spectra/{r.file.rsplit(".", 1)[0]}.csv')
        norm = normalize(s.lambda_bary_A.values, s.flux_adu.values)
        v = pd.Series(norm).groupby(np.digitize(s.lambda_bary_A, grid)).mean().reindex(range(1, len(grid))).values
        img.append(v)
        rows += [dict(file=r.file, t_mid_utc=r.t_mid_utc, lambda_bary_A=lam, norm=val) for lam, val in zip(grid[:-1] + 0.125, v)]
    img = np.array(img)
    t = pd.to_datetime(f.t_mid_utc)
    hrs = (t - t.iloc[0]).dt.total_seconds().values / 3600
    fig, ax = plt.subplots(figsize=(7.5, 5))
    pc = ax.pcolormesh((grid - HALPHA) / HALPHA * C_KMS, np.r_[hrs - 0.125, hrs[-1] + 0.125], np.clip(img, 0, None),
                       cmap='Reds', shading='flat', vmin=0.5, vmax=np.nanpercentile(img, 99))
    ax.set_xlabel('Hα からの速度（太陽系重心系）[km/s]')
    ax.set_ylabel(f'時間 [時]（{t.iloc[0]:%H:%M} UT から）')
    fig.colorbar(pc, ax=ax).set_label('連続光で規格化した強度（0.25 Å 平均）')
    save(fig, f'fig_eqpeg_{n}_dynamic', pd.DataFrame(rows))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(t, f.ew_emission_A, yerr=f.ew_emission_err_A, fmt='o', color=COLOR[n], ms=5, ecolor='#555', capsize=2)
    ax.set_xlabel('露光中央の時刻 [UT]'); ax.set_ylabel('Hα 輝線の等価幅 [Å]\n（±3 Å、輝線を正）')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    save(fig, f'fig_eqpeg_{n}_ew', f[['file', 't_mid_utc', 'ew_emission_A', 'ew_emission_err_A', 'v_centroid_kms', 'snr_pix']])


def main():
    fig_flow()
    fig_comps_per_night()
    fig_frames_wave_source()
    fig_calib_temperature()
    fig_wave_before_after()
    fig_telluric_zero_point()
    fig_telluric_fit()
    fig_snr_optimal_vs_box()
    fig_resolution()
    fig_timing()
    fig_vbc()
    for n in NIGHTS:
        fig_night_wavecal(n)
    fig_halpha_per_night()
    fig_eqpeg()


if __name__ == '__main__':
    main()
