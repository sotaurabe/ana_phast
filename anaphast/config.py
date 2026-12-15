"""設定ファイル config/phast.json を読む。

決め打ちの値（行・列の範囲、閾値、線の波長など）はすべて設定ファイルに置き、コードには書かない（M3）。
data_root・products_root が相対パスなら、リポジトリの最上位からの相対とみなす。
"""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / 'config' / 'phast.json'
C_KMS = 299792.458


class Config(dict):
    """dict のまま、節を属性でも引けるようにしたもの（cfg.wavecal['x0'] のように使う）。"""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e


def load(path=DEFAULT_PATH):
    path = Path(path)
    cfg = Config(json.loads(path.read_text()))
    root = path.resolve().parent.parent
    for key in ('data_root', 'products_root'):
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else (root / p).resolve()
    return cfg
