"""ダーク・フラットの選択と平均（一次処理）。

選び方: 露光時間が一致するダークのうち、CCD 温度が科学フレームに最も近い組（±1 °C 以内）の中央値。
一致するものが無いか、温度の差が extract.dark_max_dtemp を超えるときはダークを引かない
（空を引くので一様な暗電流は消える）。選んだ結果は必ず calib.json に記録する。
"""
import numpy as np

from .io import read_image


def _median_stack(paths):
    return np.median(np.array([read_image(p)[0] for p in paths]), axis=0)


def choose_dark(inv, exptime_s, temp, max_dtemp=None):
    d = inv[(inv.kind == 'dark') & np.isclose(inv.exptime_s, exptime_s)]
    if not len(d):
        return None, dict(n=0, note=f'露光 {exptime_s:g} s のダークなし')
    if temp is not None and d.ccd_temp.notna().any():
        dt = (d.ccd_temp - temp).abs()
        d = d[dt <= dt.min() + 1.0]
    info = dict(n=len(d), files=' '.join(d.file), temp_mean=float(d.ccd_temp.mean()),
                temp_target=temp, t_end_min=d.t_end_utc.min())
    if max_dtemp is not None and temp is not None and abs(info['temp_mean'] - temp) > max_dtemp:
        # 温度の違うダークは暗電流の分布が違い、引くと星の行に偽の構造を作る（2022-11-03 で連続光が半分になった）
        info.update(n=0, used=False, note=f"CCD 温度の差 {abs(info['temp_mean'] - temp):.1f} °C > {max_dtemp} °C なので引かない（空を引くだけ）")
        return None, info
    info['used'] = True
    return _median_stack(d.path), info


def master_flat(inv):
    """フラット（5 s）の中央値から 5 s ダークを引き、中央部（行 900〜1500、列 200〜2550）の平均で割る。
    ノートブック itizi と同じく画像全体の規格化だけ（ランプのスペクトルの形は残る）。"""
    f = inv[inv.kind == 'flat']
    if not len(f):
        return None, dict(n=0, note='フラットなし')
    flat = _median_stack(f.path)
    dark, dinfo = choose_dark(inv, float(f.exptime_s.iloc[0]), float(f.ccd_temp.mean()))
    if dark is not None:
        flat = flat - dark
    norm = np.mean(flat[900:1500, 200:2550])
    flat = flat / norm
    flat[flat < 0.2] = np.nan        # 光の当たっていない画素は割らない
    return flat, dict(n=len(f), files=' '.join(f.file), t_end_min=f.t_end_utc.min(),
                      dark_used=dinfo.get('files', 'なし'))
