"""改善前（ノートブックの波長較正）と改善後（このパイプライン）の波長を、天体フレームごとに比べる。

改善前の手順（anaphast_20230724_impeg.ipynb の wave() と同じ）:
  天体フレームの番号 − 1 の比較光を、星の行 ±10 行の中央値で 1 次元にし、最大を 3 回探す（±50 pix を消しながら）。
  消した後の Series を位置で切ってガウスを当て（P2 の誤り。中心は実質、最大の整数位置）、
  Ne 6506.528・6532.882・6598.953 Å に 1 次式を当てる（P1 の誤り）。重心補正はしない。

    python tools/compare_notebook.py       # products/<夜>/compare_notebook.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anaphast import config, fitsio, inventory, wavecal  # noqa: E402
from anaphast.trace import gauss  # noqa: E402

NB_LINES = np.array([6506.528, 6532.882, 6598.953])
HALPHA = 6562.80


def notebook_solution(prof):
    """ノートブックの手順そのまま（誤りも含めて）。失敗したら None。"""
    s = pd.Series(prof)
    masked, peaks = s.copy(), []
    for _ in range(3):
        pk = masked.idxmax()
        peaks.append(pk)
        masked = masked.mask(masked.index.isin(range(pk - 50, pk + 50))).dropna()
    centers = []
    for pk in sorted(peaks):
        d = masked.iloc[pk - 50:pk + 50]                # 消した後の Series を位置で切る（P2 の誤り）
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                p, _ = curve_fit(gauss, d.index, d.values, p0=[max(d.values), pk, 1, 10000])
        except (RuntimeError, ValueError, TypeError):
            return None
        centers.append(p[1])
    return np.polyfit(centers, NB_LINES, 1)


def main():
    cfg = config.load()
    for night, ncfg in cfg.nights.items():
        out = cfg.products_root / night
        frames = pd.read_csv(out / 'object_frames.csv')
        inv = inventory.build(cfg.data_root / night, ncfg['prefix'], cfg)
        comps = inv[inv.kind == 'comp'].set_index('frame_no')
        rows = []
        for r in frames[frames.status == 'ok'].itertuples():
            sp = pd.read_csv(out / 'spectra' / f'{r.file.rsplit(".", 1)[0]}.csv')
            i_ha = int(np.argmin(np.abs(sp.lambda_obs_A - HALPHA)))   # 改善後に Hα（静止波長）が来る列
            rec = dict(night=night, file=r.file, pix_Ha=i_ha, lambda_new_obs=sp.lambda_obs_A[i_ha],
                       lambda_new_bary=sp.lambda_bary_A[i_ha], v_bc_kms=r.v_bc_kms)
            no = int(r.file.split('_')[-1][:3]) - 1
            if no in comps.index:
                rec['comp_notebook'] = comps.loc[no, 'file']
                img = fitsio.read_image(comps.loc[no, 'path'])
                prof, _ = wavecal.comp_profile(img, r.y_trace, 10, cfg.wavecal['bg_filter_cols'])
                coef = notebook_solution(prof)
                if coef is not None:
                    lam_old = np.polyval(coef, i_ha)
                    rec.update(lambda_old=lam_old,
                               dv_wave_kms=(lam_old - rec['lambda_new_obs']) / HALPHA * config.C_KMS,
                               dv_total_kms=(lam_old - rec['lambda_new_bary']) / HALPHA * config.C_KMS)
            rows.append(rec)
        df = pd.DataFrame(rows)
        df.to_csv(out / 'compare_notebook.csv', index=False)
        ok = df.dv_wave_kms.abs() < 60 if 'dv_wave_kms' in df else []
        print(night, f'{len(df)} 枚', 'Δv の中央値（|Δv| < 60 km/s）',
              round(df.dv_wave_kms[ok].median(), 1) if len(df) and ok.any() else None)


if __name__ == '__main__':
    main()
