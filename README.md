# ana_phast — PHAST 高分散分光の解析パイプライン

PHAST（GS-400RC ＋ LHIRES III ＋ ATIK 460EX、Hα 付近 6489〜6652 Å、0.0593 Å/pix）の
生 fits から、太陽系重心系に直した 1 次元スペクトルと Hα の測定値を出す。

これまで夜ごとにノートブック（`anaphast_*.ipynb`）を手で回していた処理をスクリプトにまとめ、
2026-12 の見直し（`review_202612/README.md`）で挙げた改善点 P1〜P5・M1〜M6・L1〜L2 を入れた。

## 用語

SCAT の分光解析（`ana_scat_improve`）と同じ呼び方にそろえる。

| 用語 | 指すもの | コード・出力での名前 |
|---|---|---|
| 天体フレーム | 目的星（解析したい星）を撮ったフレーム。ファイル名は「天体名の略_露光_番号」（例 `eqpeg_900s_020.fits`） | `kind = 'object'`、`object_frames.csv` |
| 比較光 | Ne ランプのスペクトルを撮ったフレーム。波長較正に使う（`comp_5s_*.fits`） | `kind = 'comp'`、`comps.csv` |
| フラット | ハロゲンランプを一様に当てたフレーム。画素ごとの感度差の補正に使う | `kind = 'flat'` |
| ダーク | シャッターを閉じたフレーム。暗電流とバイアスを引くのに使う | `kind = 'dark'` |
| 較正フレーム | 比較光・フラット・ダークの総称 | — |
| 夜の和 | 1 夜の天体フレームを共通の波長格子に載せて足したもの | `stack_bary.csv`（重心系）、`stack_obs.csv`（観測系） |

## 入れた改善点

| 記号 | 直したこと | どこで |
|---|---|---|
| P1 | 波長解を 3 本の 1 次式から、Ne 5 本の 2 次式に（弱い線が無ければ曲率を固定）。Hα で約 −15 km/s ずれていた | `wavecal.solve` |
| P2 | 比較光の線の中心を、正しい範囲にガウスを当てて測る | `wavecal.measure_lines` |
| P3 | 線の写っていない比較光を S/N で外し、前後の使える比較光を時刻で内挿。1 枚では線が弱い夜は夜の比較光を全部足して測る | `wavecal.solve`、`pipeline.wavelength_for_frame` |
| P4 | 時刻はヘッダ 1 行目の書き込み時刻（JST、露光終了）から露光中央を作る | `inventory.build` |
| P5 | 露光中央の時刻で太陽系重心補正 λ_bary = λ_obs (1 + v_bc / c) | `bary` |
| M1 | ダーク・フラットを全部の夜から選ぶ（同じ夜に無ければ近い夜から借りる）。ダークは CCD 温度の差 2 °C 以内だけ。フラットはランプとスリットの形を割り、画素ごとの感度差だけ残す。選んだものと理由を `calib.json` に記録 | `calib` |
| M2 | 比較光の Ne 線の FWHM を夜ごとに記録し、分解能の実測値とする（`night_summary.json` の `resolution`） | `wavecal.fwhm_kms` |
| M3 | 決め打ちの値（行・列の範囲、閾値、線の波長、ゲイン）を全部 `config/phast.json` に出す | `config` |
| M4 | 出力は生データと別のフォルダ（`products/`）。ファイル名は拡張子だけ外す | `pipeline` |
| M5 | 最適抽出（Horne 1986）。分散は空の実測のばらつき＋星の光子雑音（ゲインは実測 0.252 e⁻/ADU）。EW の誤差に連続光の誤差も入れる | `extract`、`halpha`、`tools/measure_detector.py` |
| M6 | フレームの種類はファイル名で決め、ヘッダの OBJECT・JD は使わない。ずれは記録する（比較光の OBJECT には `DARK`・`altair`・`arlac` などが入っている） | `inventory` |
| L1 | 画像は float32 で 1 回だけ読み、比較光の測定は覚えておき、夜ごとに並列。工程ごとの時間を記録 | `pipeline.Timer` |
| L2 | 夜の和（観測系）を大気の H₂O 線（ESO SkyCalc）と比べ、波長のゼロ点のずれ δ を測る。検出でき（Δχ² ≥ 25）誤差が 2 km/s 以下の夜は、夜の全フレームの波長を δ だけ戻す（SCAT の大気の吸収帯による補正と同じ考え方）。1 枚ごとの δ は夜の中で誤差以上に動かない（`tools/check_telluric_frames.py`）ので、夜の和の δ 1 つで補正する | `telluric`、`pipeline` |
| L3 | 強度較正は **未対応**。既存の 5 夜に標準星のフレームが無い（天体フレームは目的星だけ）。標準星を同じ夜に撮る観測手順が先に要る | — |

## 使い方

```bash
pip install -r requirements.txt
python tools/measure_detector.py              # ゲインと読み出し雑音（1 回だけ。結果は config に書き写す）
python run_phast.py --workers 4               # config/phast.json の全夜
python run_phast.py 20221103                  # 1 夜だけ
python tools/compare_notebook.py              # 改善前（ノートブックの手順）との波長の差
python tools/check_telluric_frames.py         # 大気線のずれを 1 枚ごとにも測り、夜の値と比べる
python tools/make_qa.py                       # 確認用の図（products/figs/）
```

`config/phast.json` の `data_root`（生データ）と `products_root`（出力）は、相対パスならこのリポジトリの最上位から
（既定は隣の `../data` と `../products`）。新しい夜は `nights` に「フォルダ名: 天体名と fits の頭の文字」を足す。

## 出力（`products/<夜>/`）

| ファイル | 中身 |
|---|---|
| `inventory.csv` | 夜の全 fits の種類・露光時間・CCD 温度・露光中央の時刻・ヘッダ JD とのずれ・OBJECT が合っているか |
| `calib.json` | 使ったダーク・フラット（借りた夜・日数・温度差）と、引かなかった理由 |
| `comps.csv` | 比較光ごとの Ne 線の中心・S/N・FWHM、波長解の係数、使える／使えない とその理由 |
| `object_frames.csv` | 天体フレームごとの露光中央時刻、波長の決め方、v_bc、S/N（最適抽出・ボックス）、Hα の EW と重心速度 |
| `spectra/<天体フレーム>.csv` | 列番号, λ_obs, λ_bary（どちらも大気線のゼロ点補正の後）, flux, err（最適抽出）, flux_box, err_box（ADU） |
| `stack_bary.csv` / `stack_obs.csv` | 夜の和（重心系・観測系、0.06 Å 格子） |
| `night_summary.json` | 分解能（M2）、大気線によるゼロ点のずれと補正量（`telluric.correction_kms`、L2）、工程ごとの処理時間（L1） |
| `telluric_chi2.csv` / `telluric_fit.csv` | 大気線の当てはめの χ²(δ) と、規格化した夜の和とモデル |
| `wave_median.json` | 夜の波長解の中央値（比較光が全く使えない夜が借りる最後の手段） |

## コードの構成

| モジュール | 役割 |
|---|---|
| `anaphast/config.py` | 設定の読み込み（相対パスの解決） |
| `anaphast/fitsio.py` | fits の読み込み（C# ソフトの崩れたヘッダ、書き込み時刻） |
| `anaphast/inventory.py` | 夜の台帳（種類・時刻・ヘッダの誤りの記録） |
| `anaphast/calib.py` | 全夜のダーク・フラットの一覧と選択 |
| `anaphast/trace.py` | 星の像の位置と幅 |
| `anaphast/extract.py` | 空の差し引き・宇宙線・最適抽出 |
| `anaphast/wavecal.py` | 比較光の線の測定と波長解 |
| `anaphast/bary.py` | 太陽系重心補正 |
| `anaphast/halpha.py` | Hα の等価幅と重心速度 |
| `anaphast/telluric.py` | 大気の H₂O 線による波長のゼロ点の確認 |
| `anaphast/pipeline.py` | 1 夜の処理の流れ |
| `run_phast.py` | コマンドライン（夜ごとに並列） |

## 文献・データの出典

- 最適抽出: Horne, K. 1986, PASP 98, 609
- フォトントランスファー法: Janesick, J. R. 2001, *Scientific Charge-Coupled Devices*（SPIE）
- 大気の透過率: ESO SkyCalc（Noll et al. 2012, A&A 543, A92; Jones et al. 2013, A&A 560, A91）。Paranal・エアマス 1・可降水量 10 mm で計算したものから PHAST の範囲（6470〜6670 Å）を `anaphast/data/` に置いた
- Ne 線の波長: ノートブックの値（出典の記載なし。NIST ASD との照合は未実施）
- R = 19100: 卒論が引用する柳田 卒論の値（本文 2019 年・参考文献 2018 年と食い違い、一次文献は未確認）。実測は R ≈ 13000
