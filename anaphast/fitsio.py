"""PHAST の fits を読む。

取得ソフトには 2 種類ある。
  C# ソフト   : ヘッダ 1 行目（SIMPLE）の書式が崩れている。コメントに「ファイルを書いた時刻（JST）」が入り、
                これが露光終了時刻になる。EXPTIME は ms。ヘッダの JD は 2022-09 の夜で約 31 日ずれている（P4）。
  Artemis     : 普通の fits。DATE-OBS が露光開始、EXPTIME は s。
"""
import re

import numpy as np
from astropy.io import fits

_WRITE_TIME = re.compile(r'(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{2}):(\d{2})')


def read_header(path):
    return fits.getheader(path, ignore_missing_simple=True)


def read_image(path):
    """画像を float32 で読む（float64 の半分のメモリで、ADU の精度には十分）。"""
    with fits.open(path, ignore_missing_simple=True, memmap=False) as hdul:
        return hdul[0].data.astype(np.float32)


def is_csharp(header):
    return 'C#' in str(header.comments['SIMPLE'])


def write_time_jst(header):
    """C# ソフトが SIMPLE のコメントに書いた時刻を 'YYYY-MM-DDThh:mm:ss'（JST）で返す。無ければ None。"""
    m = _WRITE_TIME.search(str(header.comments['SIMPLE']))
    if not m:
        return None
    y, mo, d, h, mi, s = (int(v) for v in m.groups())
    return f'{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}'
