# mynumber-donor-mask

マイナンバーカード**おもて面右下の臓器提供意思表示欄**を、AI・OCR・学習モデルなしで自動的に黒塗りします。
リポジトリのスクリプトを実行するだけで、撮影条件の違う不特定多数の写真に使えます（[license-donor-mask](https://github.com/michiomochi/license-donor-mask) と同じ方針）。

## 使い方

```
uv sync
uv run python -m mynumber_donor_mask run --in <入力dir> --out <出力dir>
uv run python -m mynumber_donor_mask aggregate --logs <出力dir>   # 件数・理由コードだけ（画像は出さない）
```

- `ok/<id>__masked.png`: 塗った画像（検証をすべて通ったものだけ）
- `review/<id>__review.jpg`: 人が見る画像（検出できた場合は塗る範囲を赤枠で描く。原本が写るので取り扱い注意）
- `logs/<id>.json`: 判定・理由コード・計測値
- 終了コード: 0=全部 ok / 3=review あり / 2=誤用。出力先を入力の中に置くとエラー

## 仕組み（毎回同じ・乱数なし）

1. 欄の印刷部分（`templates/strip_v1.png`。固定の印刷文言だけで個人情報なし）を SIFT + RANSAC で写真に当てる。回転・遠近・拡縮に対応
2. 当たった枠を上下に 1 段分ずつ、左右に少し広げて黒塗り（はみ出した筆記も覆う。塗りすぎは許容、塗り残しは不可）
3. 検証ゲート（1つでも落ちたら review）: インライア数 / 枠への広がり / 枠の形 / 画像内に全部写っているか / 位置合わせ後の ZNCC / 左右半分を別々に推定した枠の一致 / **塗った後の再検出で欄が残っていないか**

欄が写っていない・切れている・ぼけている・おもて面でない・欄が裏面にある新デザインのカードは review になります（黙って ok にしません）。

## 限界（未検証を含む）

- テストに使えた実写真は同一カード 1 枚の 5 枚だけ。他のカード・他の撮影環境での精度は未検証（本番で `run` → `aggregate` の集計だけ確認してください）
- 欄の中身（○や署名）が濃く書かれた場合の挙動は未検証。ZNCC が下がり review になる可能性があります
- 同じ写真に欄が 2 つ写る場合は、塗った後の再検出で review になります
- しきい値は `config.toml`（既定・fail-closed）。ゆるめた `config.tolerant.toml` は、片側の対応点が少なく左右別推定ができないとき、左右それぞれの位置合わせ後 ZNCC が 0.6 以上なら通す（差はこの 1 キーだけ。ずらした誤位置合わせの ZNCC は 0.25 以下で、正しい位置は 0.8 以上だった）。実カード 5 枚で既定 4 ok → tolerant 5 ok

## テスト

```
uv run pytest -q                                          # 合成画像のみ
uv run python tools/eval_variations.py --in <実写真dir>   # 回転・縮小・ぼかし等への耐性（集計のみ）
```
