"""PHAST の夜を処理する。

    python run_phast.py                       # 設定ファイルの全夜
    python run_phast.py 20221103 20230724_IMPeg
    python run_phast.py --workers 4

比較光が 1 枚も使えず、その夜の比較光を全部足しても線が測れない夜は、日付の最も近い夜の波長解を借りる。
そのため、そういう夜は他の夜の後にもう一度処理する。
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anaphast import calib, config, pipeline  # noqa: E402


def _date(night):
    return datetime.strptime(night[:8], '%Y%m%d')


def _run(args):
    night, cfg, lib, borrow = args
    return night, pipeline.run_night(night, cfg, lib, borrow)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('nights', nargs='*', help='夜のフォルダ名（省略で全夜）')
    ap.add_argument('--config', default=config.DEFAULT_PATH)
    ap.add_argument('--workers', type=int, default=1, help='並列に処理する夜の数')
    a = ap.parse_args()
    t0 = time.perf_counter()
    cfg = config.load(a.config)
    lib = calib.library(cfg)                        # 全夜のダーク・フラットの一覧（1 回だけ作る）
    nights = a.nights or list(cfg.nights)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = dict(ex.map(_run, [(n, cfg, lib, None) for n in nights]))

    for night, (ftab, _, _) in results.items():
        if len(ftab) and (ftab.get('status') == '使える比較光なし').all():
            cands = sorted((abs((_date(m) - _date(night)).days), m) for m in cfg.nights
                           if m != night and (cfg.products_root / m / 'wave_median.json').exists())
            if not cands:
                print(f'[{night}] 借りられる波長解がありません')
                continue
            src = cands[0][1]
            print(f'[{night}] {src} の波長解を借りて処理し直します')
            pipeline.run_night(night, cfg, lib, json.loads((cfg.products_root / src / 'wave_median.json').read_text()))
    print(f'全体 {time.perf_counter() - t0:.1f} s')


if __name__ == '__main__':
    main()
