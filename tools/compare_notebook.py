"""改善前（ノートブックの波長較正）と改善後（このパイプライン）の波長を、科学フレームごとに比べる。

改善前の再現: 科学フレームの番号 − 1 の比較光を、星の行 ±10 行の中央値で 1 次元化し、
最大値を 3 回探して（±50 pix を消しながら）、消した後の Series を位置で切ってガウスを当て（= 実質は整数の最大位置）、
Ne 6506.528・6532.882・6598.953 Å に 1 次式を当てる（anaphast_20230724_impeg.ipynb の wave() と同じ手順）。
時刻はヘッダ JD を露光終了とみなし、重心補正なし。

    python tools/compare_notebook.py          # products/<夜>/compare_notebook.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anaphast import io, pipeline, wavecal  # noqa: E402
from anaphast.extract import gauss  # noqa: E402

C = wavecal.C_KMS
NB_LINES = np.array([6506.528, 6532.882, 6598.953])
HA = 6562.80


def notebook_solution(prof):
    s = pd.Series(prof)
    s2 = s.copy(); peaks = []
    for _ in range(3):
        pk = s2.idxmax(); peaks.append(pk)
        s2 = s2.mask(s2.index.isin(range(pk - 50, pk + 50, 1))).dropna()
    cen = []
    for x in sorted(peaks):
        d = s2.iloc[x - 50:x + 50]
        try:
            p, _ = curve_fit(gauss, d.index, d.values, p0=[max(d.values), x, 1, 10000])
            cen.append(p[1])
        except Exception:
            cen.append(np.nan)
    cen = np.array(cen)
    if not np.all(np.isfinite(cen)):
        return None
    return np.polyfit(cen, NB_LINES, 1)


def main():
    cfg = pipeline.load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'phast.json'))
    x0 = cfg['wavecal']['x0']
    for night, nc in cfg['nights'].items():
        odir = os.path.join(cfg['products_root'], night)
        fr = pd.read_csv(os.path.join(odir, 'frames.csv'))
        inv = io.inventory(os.path.join(cfg['data_root'], night), nc['prefix'])
        rows = []
        for r in fr[fr.status == 'ok'].itertuples():
            no = int(r.file.split('_')[-1][:3])
            cf = inv[(inv.kind == 'comp') & (inv.frame_no == no - 1)]
            sp = pd.read_csv(os.path.join(odir, 'spectra', r.file.rsplit('.', 1)[0] + '.csv'))
            # 改善後: Hα（静止波長 6562.80 Å）が来る列での、観測系と重心系の波長
            i_ha = int(np.argmin(np.abs(sp.lambda_obs_A - HA)))
            rec = dict(night=night, file=r.file, comp_notebook=cf.file.iloc[0] if len(cf) else None,
                       pix_Ha=i_ha, lambda_new_obs=sp.lambda_obs_A[i_ha], lambda_new_bary=sp.lambda_bary_A[i_ha],
                       v_bc_kms=r.v_bc_kms, jd_header_minus_true_h=r.jd_header_minus_true_h)
            if len(cf):
                img, _ = io.read_image(cf.path.iloc[0])
                prof, _ = wavecal.comp_profile(img, r.y_trace, cfg['wavecal']['comp_extract_halfrows'])
                c = notebook_solution(prof)
                if c is not None:
                    lam_old = np.polyval(c, i_ha)
                    rec.update(lambda_old=lam_old,
                               dv_wave_kms=(lam_old - rec['lambda_new_obs']) / HA * C,
                               dv_total_kms=(lam_old - rec['lambda_new_bary']) / HA * C)
            rows.append(rec)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(odir, 'compare_notebook.csv'), index=False)
        if len(df) and 'dv_wave_kms' in df:
            print(night, len(df), 'dv_wave median', round(df.dv_wave_kms.median(), 1),
                  'dv_total median', round(df.dv_total_kms.median(), 1))


if __name__ == '__main__':
    main()
