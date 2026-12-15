"""1 夜を処理する。出力は products/<夜>/ に CSV と JSON（図は tools/make_qa.py が作る）。

  inventory.csv       夜の全 fits の台帳（種類・露光時間・CCD 温度・露光中央の時刻・ヘッダの誤り）
  calib.json          使ったダーク・フラット（借りた夜・温度差・日数）と、使わなかった理由
  comps.csv           比較光ごと: 線の中心・S/N・FWHM、波長解の係数、使える / 使えない とその理由
  object_frames.csv   天体フレームごと: 時刻、波長の決め方、ゼロ点の補正、v_bc、S/N、Hα の EW と重心速度
  spectra/<天体フレーム>.csv   列番号, λ_obs, λ_bary（どちらも大気線のゼロ点補正の後）, flux, err（最適抽出）, flux_box, err_box
  stack_bary.csv      太陽系重心系の共通格子に載せて足したスペクトル
  stack_obs.csv       観測系の共通格子に載せて足したスペクトル（テルル線の確認用）
  night_summary.json  分解能（M2）・テルル線によるゼロ点の測定と補正（L2）・工程ごとの処理時間（L1）
  telluric_chi2.csv / telluric_fit.csv   テルル線の当てはめの χ²(δ) と、規格化した夜の和とモデル（補正の前の波長）
  wave_median.json    夜の波長解の中央値（比較光が 1 枚も使えない夜が最後の手段として借りる）
"""
import json
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import bary, calib, extract, fitsio, halpha, inventory, telluric, trace, wavecal
from .config import C_KMS


class Timer:
    """工程ごとの処理時間 [s] を足し上げる（L1）。"""

    def __init__(self):
        self.sec = {}

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        yield
        self.sec[name] = self.sec.get(name, 0.0) + time.perf_counter() - t0


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


class CompSet:
    """夜の比較光。画像を 1 回だけ読み、行ごとの測定結果を覚えておく。"""

    def __init__(self, comps, flat, cfg):
        self.inv = comps.reset_index(drop=True)
        self.cfg = cfg
        self.images = {r.file: self._reduce(r.path, flat) for r in self.inv.itertuples()}
        self._cache = {}

    @staticmethod
    def _reduce(path, flat):
        img = fitsio.read_image(path)       # ダークは引かない（線の測定ではゆっくりした背景を引くので不要）
        return img / flat if flat is not None else img

    def measure(self, key, y_center):
        """key は比較光のファイル名、または 'stack'（夜の全部の和）。"""
        ck = (key, int(round(y_center)))
        if ck not in self._cache:
            wc = self.cfg.wavecal
            img = self.stack if key == 'stack' else self.images[key]
            prof, noise = wavecal.comp_profile(img, y_center, wc['profile_halfrows'], wc['bg_filter_cols'])
            fits, lag = wavecal.measure_lines(prof, noise, self.cfg.ne_lines, wc)
            self._cache[ck] = (fits, lag, wavecal.solve(fits, wc), noise)
        return self._cache[ck]

    @property
    def stack(self):
        if not hasattr(self, '_stack'):
            self._stack = np.nansum(np.stack(list(self.images.values())), axis=0)
        return self._stack

    def table(self, y_center):
        rows = []
        for r in self.inv.itertuples():
            fits, lag, sol, noise = self.measure(r.file, y_center)
            rec = dict(file=r.file, t_mid_utc=r.t_mid_utc, mjd_mid=r.mjd_mid, y_extract=y_center, lag_pix=lag,
                       noise_adu=noise, ok=sol.ok, method=sol.method, reason=sol.reason, n_lines=sol.n_lines,
                       rms_A=sol.rms_A)
            disp = sol.coef[1] if sol.coef is not None else 0.0593
            for lf, res in zip(fits, sol.resid_A):
                t = f'{lf.lambda_A:.0f}'
                rec.update({f'pix_{t}': lf.pix, f'pixerr_{t}': lf.pix_err, f'snr_{t}': lf.snr,
                            f'fwhm_kms_{t}': wavecal.fwhm_kms(lf, disp), f'resid_A_{t}': res})
            if sol.coef is not None:
                rec.update(c2=sol.coef[0], c1=sol.coef[1], c0=sol.coef[2])
            rows.append(rec)
        return pd.DataFrame(rows)


def wavelength_for_frame(comps, good, mjd, y_center, cfg, borrow):
    """天体フレーム 1 枚の波長解の係数と、決め方の記録。
    1) 前後 max_comp_gap_h 以内の使える比較光を、この星の行で測り直して時刻で内挿（片側だけならその 1 枚）
    2) 無ければ、夜の比較光を全部足して測る
    3) それも駄目なら、日付の近い夜の波長解の中央値を借りる（夜ごとに数十 pix ずれるので最後の手段）"""
    gap = cfg.wavecal['max_comp_gap_h'] / 24
    pair = []
    for side in (good[good.mjd_mid <= mjd].tail(1), good[good.mjd_mid > mjd].head(1)):
        if len(side) and abs(side.mjd_mid.iloc[0] - mjd) <= gap:
            sol = comps.measure(side.file.iloc[0], y_center)[2]
            if sol.ok:
                pair.append((side.file.iloc[0], float(side.mjd_mid.iloc[0]), sol))
    if len(pair) == 2:
        (fa, ta, sa), (fb, tb, sb) = pair
        return wavecal.interpolate(sa.coef, ta, sb.coef, tb, mjd), dict(
            wave_source='interp', comp_files=f'{fa} {fb}',
            comp_dt_min=f'{(ta - mjd) * 1440:.1f} {(tb - mjd) * 1440:.1f}',
            wave_rms_A=(sa.rms_A + sb.rms_A) / 2, wave_method=f'{sa.method} {sb.method}')
    if pair:
        f, t, s = pair[0]
        return np.asarray(s.coef), dict(wave_source='nearest', comp_files=f, comp_dt_min=f'{(t - mjd) * 1440:.1f}',
                                        wave_rms_A=s.rms_A, wave_method=s.method)
    if len(comps.inv):
        s = comps.measure('stack', y_center)[2]
        if s.ok:
            return np.asarray(s.coef), dict(wave_source='night_comp_stack', comp_files=' '.join(comps.inv.file),
                                            wave_rms_A=s.rms_A, wave_method=f'{s.method}（{len(comps.inv)} 枚の和）')
    if borrow is not None:
        return np.array([borrow['c2'], borrow['c1'], borrow['c0']]), dict(
            wave_source=f"borrowed:{borrow['night']}", wave_method='別の夜の中央値（夜ごとのずれは補えない）')
    return None, dict(status='使える比較光なし')


def stack(grid, items, name):
    """(波長, Spectrum1D) の組を共通の格子に載せて足す。誤差は二乗和。"""
    f = np.zeros_like(grid); v = np.zeros_like(grid); n = np.zeros_like(grid)
    for lam, sp in items:
        fi = np.interp(grid, lam, sp.flux, left=np.nan, right=np.nan)
        ei = np.interp(grid, lam, sp.err, left=np.nan, right=np.nan)
        ok = np.isfinite(fi) & np.isfinite(ei)
        f[ok] += fi[ok]; v[ok] += ei[ok] ** 2; n[ok] += 1
    return pd.DataFrame({f'lambda_{name}_A': grid, 'flux_adu': f, 'err_adu': np.sqrt(v), 'n_frames': n})


def run_night(night, cfg, lib, borrow=None, log=print):
    ncfg = cfg.nights[night]
    out = cfg.products_root / night
    (out / 'spectra').mkdir(parents=True, exist_ok=True)
    timer = Timer()

    with timer('台帳'):
        inv = inventory.build(cfg.data_root / night, ncfg['prefix'], cfg)
        inv.drop(columns='path').to_csv(out / 'inventory.csv', index=False)
    objs = inv[inv.kind == 'object']
    log(f'[{night}] 天体フレーム {len(objs)} 枚、比較光 {(inv.kind == "comp").sum()} 枚')

    with timer('ダーク・フラット'):
        t_obs = pd.to_datetime(objs.t_end_utc).iloc[0]
        maxdt = cfg.calib['dark_max_dtemp']
        dark, dark_info = calib.choose_dark(lib, float(objs.exptime_s.iloc[0]), float(objs.ccd_temp.mean()), t_obs, maxdt)
        flat, flat_info = calib.master_flat(lib, t_obs, cfg.calib['flat'], maxdt)
        _write_json(out / 'calib.json', dict(dark_object=dark_info, flat=flat_info))

    with timer('星の位置'):
        frames = []
        for r in objs.itertuples():
            img = fitsio.read_image(r.path)
            if dark is not None:
                img = img - dark
            if flat is not None:
                img = img / flat
            tr, why = trace.find(img, cfg.trace)
            frames.append((r, img, tr, why))
        ys = [tr.y(cfg.wavecal['x0']) for _, _, tr, _ in frames if tr is not None]
        y_night = float(np.median(ys)) if ys else float(np.mean(cfg.trace['search_rows']))

    with timer('比較光'):
        comps = CompSet(inv[inv.kind == 'comp'], flat, cfg)
        ctab = comps.table(y_night)
        ctab.to_csv(out / 'comps.csv', index=False)
        good = ctab[ctab.ok] if len(ctab) else ctab
        log(f'[{night}] 比較光 使える {len(good)} / {len(ctab)} 枚')
        if len(good):
            _write_json(out / 'wave_median.json', dict(night=night, n=len(good), x0=cfg.wavecal['x0'],
                                                       c2=good.c2.median(), c1=good.c1.median(), c0=good.c0.median()))

    loc = bary.site_location(cfg.site)
    x = np.arange(int(objs.nx.iloc[0]))
    rows, spectra = [], []
    for r, img, tr, why in frames:
        rec = dict(file=r.file, t_mid_utc=r.t_mid_utc, mjd_mid=r.mjd_mid, exptime_s=r.exptime_s, ccd_temp=r.ccd_temp,
                   jd_header_minus_true_h=r.jd_header_minus_true_h, object_header=r.object_header,
                   object_header_ok=r.object_header_ok)
        if tr is None:
            rows.append(dict(rec, status='星が見つからない', reason=why))
            continue
        y_c = tr.y(cfg.wavecal['x0'])
        rec.update(y_trace=y_c, fwhm_trace_pix=tr.fwhm, n_trace_blocks=tr.n_blocks)
        with timer('波長'):
            coef, winfo = wavelength_for_frame(comps, good, r.mjd_mid, y_c, cfg, borrow)
        rec.update(winfo)
        if coef is None:
            rows.append(rec)
            continue
        with timer('1 次元化'):
            sp = extract.extract(img, tr, cfg.extract, cfg.detector['gain_e_per_adu'])
        rec.update(sp.info)
        lam = np.polyval(coef, x - cfg.wavecal['x0'])
        with timer('重心補正'):
            co = bary.parse_radec(r.ra_header, r.dec_header)
            vbc = bary.v_bc_kms(co, r.t_mid_utc, loc)
        core = slice(*cfg.extract['snr_cols'])
        rec.update(status='ok', v_bc_kms=vbc, ra_deg=co.ra.deg, dec_deg=co.dec.deg,
                   snr_pix=float(np.nanmedian(sp.flux[core] / sp.err[core])),
                   snr_pix_box=float(np.nanmedian(sp.flux_box[core] / sp.err_box[core])))
        spectra.append((r.file, lam, vbc, sp, rec))
        rows.append(rec)

    # 分解能（M2）: 使える比較光の強い 3 本の FWHM の中央値
    fw = good[[c for c in good.columns if c.startswith('fwhm_kms_') and c[-4:] in ('6507', '6533', '6599')]] \
        if len(good) else pd.DataFrame()
    fwhm = float(np.nanmedian(fw.values)) if fw.size else float(cfg.resolution['fallback_fwhm_kms'])
    summary = dict(night=night, object=ncfg['object'], n_object=len(objs), n_object_ok=len(spectra),
                   n_comp=len(ctab), n_comp_ok=len(good),
                   resolution=dict(fwhm_kms=fwhm, R=C_KMS / fwhm, n_lines=int(np.isfinite(fw.values).sum()) if fw.size else 0,
                                   source='この夜の使える比較光の Ne 3 本の FWHM の中央値' if fw.size else '既定値（比較光なし）'))

    # テルル線によるゼロ点（L2）。比較光で決めた波長の夜の和（観測系）で δ を測り、検出できて誤差が小さければ
    # 夜の全フレームの波長を δ だけ戻す（SCAT の大気の吸収帯による補正と同じ考え方。1 枚では暗い星で測れないので夜ごと）
    tcfg = cfg.telluric
    grid = np.arange(cfg.grid['lambda_min'], cfg.grid['lambda_max'] + 1e-9, cfg.grid['step_A'])
    st = stack(grid, [(lam, sp) for _, lam, _, sp, _ in spectra], 'obs')
    summary['telluric'] = dict(stack_snr_per_pix=float(np.nanmedian((st.flux_adu / st.err_adu)[st.n_frames > 0])),
                               detected=False, applied=False, correction_kms=0.0)
    if spectra:
        with timer('テルル線'):
            res, curve, fit_tab = telluric.check_zero_point(st.lambda_obs_A.values, st.flux_adu.values, st.err_adu.values,
                                                            fwhm, tcfg, cfg.halpha['lambda_A'])
        res['detected'] = bool(res['dchi2_detect'] >= tcfg['min_dchi2_detect'] and not res['at_grid_edge'])
        res['applied'] = bool(tcfg['apply'] and res['detected'] and res['delta_err_kms'] <= tcfg['apply_max_err_kms'])
        res['correction_kms'] = -res['delta_kms'] if res['applied'] else 0.0
        summary['telluric'].update(res)
        curve.to_csv(out / 'telluric_chi2.csv', index=False)
        fit_tab[fit_tab.used].drop(columns='used').to_csv(out / 'telluric_fit.csv', index=False, float_format='%.5f')
    t = summary['telluric']
    zsrc = ('大気の H₂O 線（夜の和）' if t['applied'] else
            '補正なし（' + ('δ の誤差が大きい' if t['detected'] else '大気線が検出できない') + '）')
    k = 1 + t['correction_kms'] / C_KMS

    # 補正した波長で、重心系・Hα・スペクトルの書き出し・夜の和
    with timer('重心補正'):
        final = []
        for file, lam, vbc, sp, rec in spectra:
            lam_o = lam * k
            lam_b = lam_o * (1 + vbc / C_KMS)
            rec.update(wave_zero_kms=t['correction_kms'], wave_zero_source=zsrc,
                       **halpha.measure(lam_b, sp.flux, sp.err, cfg.halpha))
            pd.DataFrame(dict(pix=x, lambda_obs_A=lam_o, lambda_bary_A=lam_b, flux_adu=sp.flux, err_adu=sp.err,
                              flux_box_adu=sp.flux_box, err_box_adu=sp.err_box)).to_csv(
                out / 'spectra' / f'{file.rsplit(".", 1)[0]}.csv', index=False, float_format='%.5f')
            final.append((lam_o, lam_b, sp))
        stack(grid, [(lo, sp) for lo, _, sp in final], 'obs').to_csv(out / 'stack_obs.csv', index=False, float_format='%.5f')
        stack(grid, [(lb, sp) for _, lb, sp in final], 'bary').to_csv(out / 'stack_bary.csv', index=False, float_format='%.5f')
    ftab = pd.DataFrame(rows)
    ftab.to_csv(out / 'object_frames.csv', index=False)
    summary['timing_s'] = {k: round(v, 3) for k, v in timer.sec.items()}
    _write_json(out / 'night_summary.json', summary)
    log(f'[{night}] 天体フレーム ok {len(spectra)} / {len(objs)} 枚、{sum(timer.sec.values()):.1f} s')
    return ftab, ctab, summary
