"""1 夜を処理する。出力は products/<夜>/ に CSV と JSON（図は tools/make_qa.py が作る）。

  frames.csv       科学フレームごと: 時刻（露光中央）、使った比較光、波長解、重心補正、S/N、Hα の測定
  comps.csv        比較光ごと: 線の中心・S/N・FWHM、波長解の係数と良し悪し
  calib.json       使ったダーク・フラット
  spectra/<科学フレーム>.csv   列, λ_obs, λ_bary, flux, err
  stack_bary.csv   太陽系重心系の共通格子（0.06 Å）に載せて足したスペクトル
  wave_median.json 夜の波長解の中央値（比較光の無い夜が借りる）
"""
import json
import os

import numpy as np
import pandas as pd

from . import bary, calib, extract, io, wavecal

C_KMS = wavecal.C_KMS


def load_config(path):
    """設定を読む。data_root・products_root が相対パスなら、このリポジトリの最上位からの相対とみなす。"""
    with open(path) as f:
        cfg = json.load(f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    for k in ('data_root', 'products_root'):
        if not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(root, cfg[k]))
    return cfg


def _measure_comp(img, yc, cfg):
    wc, lines = cfg['wavecal'], cfg['ne_lines']
    prof, noise = wavecal.comp_profile(img, yc, wc['comp_extract_halfrows'])
    meas, lag = wavecal.measure_lines(prof, noise, lines, wc)
    sol = wavecal.solve(meas, wc)
    return meas, lag, sol, noise


def halpha(lam_bary, flux, err, ha):
    """Hα の簡単な測定（確認用）。連続光を 2 つの窓の 1 次式で決め、±window で
    ew_emission_A = ∫(F/Fc − 1) dλ（輝線なら正）と、F/Fc − 1 の重心の速度 v_centroid_kms を求める。"""
    ok = np.isfinite(lam_bary) & np.isfinite(flux)
    lam, f, e = lam_bary[ok], flux[ok], err[ok]
    cm = np.zeros_like(lam, bool)
    for a, b in ha['cont_A']:
        cm |= (lam > a) & (lam < b)
    if cm.sum() < 20:
        return {}
    c = np.polyfit(lam[cm], f[cm], 1)
    fc = np.polyval(c, lam)
    l0 = ha['lambda_A']
    w = (lam > l0 - ha['window_A']) & (lam < l0 + ha['window_A'])
    dl = np.gradient(lam)
    r = f / fc - 1
    ew = float(np.sum(r[w] * dl[w]))
    ew_err = float(np.sqrt(np.sum((e[w] / fc[w] * dl[w]) ** 2)))
    vc = float(np.sum(r[w] * (lam[w] - l0)) / np.sum(r[w]) / l0 * C_KMS) if np.sum(r[w]) > 0 else np.nan
    cont = float(np.median(f[cm]))
    noise = float(np.std(f[cm] - np.polyval(c, lam[cm])))
    return dict(ha_cont_adu=cont, ha_cont_snr_pix=cont / noise if noise > 0 else np.nan,
                ew_emission_A=ew, ew_emission_err_A=ew_err, v_centroid_kms=vc)


def run_night(night, cfg, borrow=None, log=print):
    """borrow: この夜に使える比較光が 1 枚も無いときに使う波長解 dict（wave_median.json の中身）。"""
    ncfg = cfg['nights'][night]
    ddir = os.path.join(cfg['data_root'], night)
    odir = os.path.join(cfg['products_root'], night)
    os.makedirs(os.path.join(odir, 'spectra'), exist_ok=True)
    wc, ex = cfg['wavecal'], cfg['extract']
    loc = bary.site_location(cfg['site'])

    inv = io.inventory(ddir, ncfg['prefix'], cfg['time']['write_time_utc_offset_h'])
    inv.drop(columns=['path']).to_csv(os.path.join(odir, 'inventory.csv'), index=False)
    sci = inv[inv.kind == 'science'].sort_values('mjd_mid')
    comps = inv[inv.kind == 'comp'].sort_values('mjd_mid')
    log(f'[{night}] 科学 {len(sci)} 枚、比較光 {len(comps)} 枚')

    # ---- 一次処理の材料
    flat, finfo = calib.master_flat(inv)
    exp = float(sci.exptime_s.iloc[0])
    dark, dinfo = calib.choose_dark(inv, exp, float(sci.ccd_temp.mean()), ex.get('dark_max_dtemp'))
    calinfo = dict(flat=finfo, dark_science=dinfo,
                   note='ダーク・フラットは夜のフォルダにあるものだけを使う。温度の合わないダークは引かない')
    json.dump(calinfo, open(os.path.join(odir, 'calib.json'), 'w'), ensure_ascii=False, indent=1, default=str)

    def reduce(path, with_dark=True):
        img, _ = io.read_image(path)
        if with_dark and dark is not None:
            img = img - dark
        if flat is not None:
            img = img / flat
        return img

    # ---- 科学フレーム: 星の位置
    frames = []
    for r in sci.itertuples():
        img = reduce(r.path)
        coef, sig, tinfo = extract.fit_trace(img, ex)
        frames.append(dict(r=r, img=img, coef=coef, sig=sig, tinfo=tinfo))
    ycs = [np.polyval(f['coef'], 1240) for f in frames if f['coef'] is not None]
    y_night = float(np.median(ycs)) if ycs else 1200.0

    # ---- 比較光（P2, P3）: 夜の星の行で測って良し悪しを決める
    crow, csol = [], {}
    cimg = {}
    for r in comps.itertuples():
        img = reduce(r.path, with_dark=False)   # 比較光は移動中央値で背景を引くのでダーク不要
        cimg[r.file] = img
        meas, lag, sol, noise = _measure_comp(img, y_night, cfg)
        rec = dict(file=r.file, t_mid_utc=r.t_mid_utc, mjd_mid=r.mjd_mid, y_extract=y_night, lag_pix=lag,
                   noise_adu=noise, ok=sol['ok'], method=sol['method'], reason=sol['reason'],
                   n_lines=sol['n_lines'], rms_A=sol['rms_A'], sig_lambda_Ha_A=sol['sig_lambda_Ha_A'])
        for m, res in zip(meas, sol['resid_A']):
            t = f"{m['lambda_A']:.0f}"
            rec.update({f'pix_{t}': m['pix'], f'pixerr_{t}': m['pixerr'], f'snr_{t}': m['snr'],
                        f'fwhm_kms_{t}': 2.355 * m['sigma_pix'] * 0.0593 / m['lambda_A'] * C_KMS,
                        f'resid_A_{t}': res})
        if sol['coef'] is not None:
            rec.update(c2=sol['coef'][0], c1=sol['coef'][1], c0=sol['coef'][2],
                       lambda_Ha_pix=None)
            csol[r.file] = sol
        crow.append(rec)
    cdf = pd.DataFrame(crow)
    good = cdf[cdf.ok] if len(cdf) else cdf
    log(f'[{night}] 比較光 使える {len(good)} / {len(cdf)} 枚')
    cdf.to_csv(os.path.join(odir, 'comps.csv'), index=False)
    if len(good):
        med = dict(night=night, c2=float(good.c2.median()), c1=float(good.c1.median()), c0=float(good.c0.median()),
                   n=len(good), x0=wc['x0'])
        json.dump(med, open(os.path.join(odir, 'wave_median.json'), 'w'), indent=1)

    # ---- 科学フレームごと（P3 の補い・P4・P5）
    g = cfg['grid']
    grid = np.arange(g['lambda_min'], g['lambda_max'] + 1e-9, g['step_native'])
    stack_f, stack_v = np.zeros_like(grid), np.zeros_like(grid)
    rows = []
    for f in frames:
        r = f['r']
        rec = dict(file=r.file, t_mid_utc=r.t_mid_utc, mjd_mid=r.mjd_mid, exptime_s=r.exptime_s,
                   ccd_temp=r.ccd_temp, jd_header_minus_true_h=r.jd_header_minus_true_h)
        if f['coef'] is None:
            rec.update(status='星が見つからない'); rows.append(rec); continue
        yc = float(np.polyval(f['coef'], 1240))
        flux, err, xinfo = extract.extract(f['img'], f['coef'], f['sig'], ex)
        rec.update(y_trace=yc, sigma_trace_pix=f['sig'], fwhm_trace_pix=2.355 * f['sig'], **xinfo)
        # 前後の使える比較光（時刻の差が max_comp_gap_h 以内）を、この星の行で測り直して内挿
        before = good[good.mjd_mid <= r.mjd_mid].tail(1)
        after = good[good.mjd_mid > r.mjd_mid].head(1)
        gap = wc['max_comp_gap_h'] / 24
        pair = []
        for side in (before, after):
            if len(side) and abs(side.mjd_mid.iloc[0] - r.mjd_mid) <= gap:
                fn = side.file.iloc[0]
                _, _, sol, _ = _measure_comp(cimg[fn], yc, cfg)
                if sol['ok']:
                    pair.append((fn, float(side.mjd_mid.iloc[0]), sol))
        if pair:
            if len(pair) == 2:
                coef = wavecal.interp_coef(pair[0][2]['coef'], pair[0][1], pair[1][2]['coef'], pair[1][1], r.mjd_mid)
                src = 'interp'
            else:
                coef = np.array(pair[0][2]['coef']); src = 'nearest'
            rec.update(wave_source=src, comp_files=' '.join(p[0] for p in pair),
                       comp_dt_min=' '.join(f'{(p[1] - r.mjd_mid) * 1440:.1f}' for p in pair),
                       wave_rms_A=float(np.mean([p[2]['rms_A'] for p in pair])),
                       wave_method=' '.join(p[2]['method'] for p in pair))
        elif len(cimg):
            # 1 枚では線が弱すぎる夜: その夜の比較光を全部足して測る（夜ごとに数十 pix ずれるので、別の夜の解より良い）
            stack = np.nansum([cimg[k] for k in cimg], axis=0)
            _, _, sol, _ = _measure_comp(stack, yc, cfg)
            if sol['ok']:
                coef = np.array(sol['coef']); src = 'night_comp_stack'
                rec.update(wave_source=src, comp_files=' '.join(cimg), wave_rms_A=sol['rms_A'],
                           wave_method=sol['method'] + f'（{len(cimg)} 枚を足した比較光）')
            elif borrow is not None:
                coef = np.array([borrow['c2'], borrow['c1'], borrow['c0']]); src = f"borrowed:{borrow['night']}"
                rec.update(wave_source=src, comp_files='', wave_method='夜の中央値を借用（夜ごとのずれは補えない）')
            else:
                rec.update(status='使える比較光なし'); rows.append(rec); continue
        elif borrow is not None:
            coef = np.array([borrow['c2'], borrow['c1'], borrow['c0']]); src = f"borrowed:{borrow['night']}"
            rec.update(wave_source=src, comp_files='', wave_method='夜の中央値を借用')
        else:
            rec.update(status='使える比較光なし'); rows.append(rec); continue
        lam = wavecal.wavelength(coef, wc['x0'], len(flux))
        # P4・P5: 露光中央の時刻で重心補正
        co = bary.parse_radec(r.ra_header, r.dec_header)
        vbc = bary.v_bc_kms(co, r.t_mid_utc, loc)
        lam_b = lam * (1 + vbc / C_KMS)
        rec.update(v_bc_kms=vbc, ra_deg=co.ra.deg, dec_deg=co.dec.deg,
                   lambda_obs_min=lam.min(), lambda_obs_max=lam.max(), status='ok')
        snr = np.median(flux[300:2400]) / (1.4826 * np.median(np.abs(np.diff(flux[300:2400]))) / np.sqrt(2))
        rec['snr_pix'] = float(snr)
        rec.update(halpha(lam_b, flux, err, cfg['halpha']))
        pd.DataFrame(dict(pix=np.arange(len(flux)), lambda_obs_A=lam, lambda_bary_A=lam_b, flux_adu=flux,
                          err_adu=err)).to_csv(os.path.join(odir, 'spectra', r.file.rsplit('.', 1)[0] + '.csv'),
                                               index=False, float_format='%.5f')
        fi = np.interp(grid, lam_b, flux, left=np.nan, right=np.nan)
        ei = np.interp(grid, lam_b, err, left=np.nan, right=np.nan)
        ok = np.isfinite(fi)
        stack_f[ok] += fi[ok]; stack_v[ok] += ei[ok] ** 2
        rows.append(rec)
    fdf = pd.DataFrame(rows)
    fdf.to_csv(os.path.join(odir, 'frames.csv'), index=False)
    pd.DataFrame(dict(lambda_bary_A=grid, flux_adu=stack_f, err_adu=np.sqrt(stack_v))).to_csv(
        os.path.join(odir, 'stack_bary.csv'), index=False, float_format='%.5f')
    log(f'[{night}] 科学フレーム ok {int((fdf.get("status") == "ok").sum())} / {len(fdf)} 枚')
    return fdf, cdf
