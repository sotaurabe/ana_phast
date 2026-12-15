"""PHAST の夜を処理する。

    python run_phast.py                    # 設定ファイルの全夜
    python run_phast.py 20221103 20230724_IMPeg
    python run_phast.py --config config/phast.json --workers 4

比較光が 1 枚も使えない夜は、日付の最も近い夜の波長解（wave_median.json）を借りる。
そのため、比較光のある夜を先に処理し、借りる夜は最後に回す。
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anaphast import pipeline  # noqa: E402


def _date(night):
    return datetime.strptime(night[:8], '%Y%m%d')


def _run(args):
    night, cfg = args
    return night, pipeline.run_night(night, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('nights', nargs='*')
    ap.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'phast.json'))
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    cfg = pipeline.load_config(a.config)
    nights = a.nights or list(cfg['nights'])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = dict(ex.map(_run, [(n, cfg) for n in nights]))
    # 比較光の無い夜: 近い夜の波長解を借りてやり直す
    for n, (fdf, cdf) in results.items():
        if len(fdf) and (fdf.get('status') == '使える比較光なし').all():
            cands = []
            for m in cfg['nights']:
                p = os.path.join(cfg['products_root'], m, 'wave_median.json')
                if m != n and os.path.exists(p):
                    cands.append((abs((_date(m) - _date(n)).days), m, p))
            if not cands:
                print(f'[{n}] 借りられる波長解がありません'); continue
            _, m, p = min(cands)
            print(f'[{n}] 使える比較光が無いので {m} の波長解を借ります')
            pipeline.run_night(n, cfg, borrow=json.load(open(p)))


if __name__ == '__main__':
    main()
