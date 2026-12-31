# 将棋AIを作る

YouTube「マダナイ | 好奇心から始まる教養チャンネル」のシリーズ「将棋AIを作る」で使っているコードです。
将棋ウォーズ二級の黒猫が、将棋AIを1段階ずつ強くしながら、毎回対局していきます。

コードは、AI（Claude）に手伝ってもらいながら書いています。

| 回 | AI | コード |
|---|---|---|
| #1 | でたらめに指す | `01_random.py` |
| #1 | 価値の高い駒を取る | `02_capture.py` |
| #2 | 先を読む（ミニマックス法、アルファベータ法） | `03_minimax.py` |
| #3 | 棋譜から学ぶ（ディープラーニング） | `04_make_data.py` → `04_train.py`、本体は `04_policy.py` |
| #4 | 直感＋先読み（モンテカルロ木探索） | `05_make_result.py` → `05_train_value.py`、本体は `05_mcts.py` |
| #5 | 自分で強くなる（自己対局） | `06_train.py`（自己対局は `06_selfplay.py`）、本体は `06_self_ai.py` |
| #5 | 最終版（大きいモデル＋詰みチェック） | `07_train.py`、本体は `07_final_ai.py` |

`viewer.py` は、対局を1手ずつ見る画面を作る道具です。

## 準備
Mac と Python 3.12 で動かしています。ほかの環境では試していません。

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 動かす
#1 と #2 は、すぐに動きます。`01_random.py` と `02_capture.py` は、終わると対局の画面がブラウザで開きます。
`03_minimax.py` は、最初の局面の点数を表示するだけです。対局するときは、下の「自分で対局する」を見てください。

```sh
.venv/bin/python 01_random.py
.venv/bin/python 02_capture.py
.venv/bin/python 03_minimax.py
```

#3 から #5 は、先に学習が必要です。学習済みのモデルと棋譜は、このリポジトリには入れていません。

1. [floodgate](http://wdoor.c.u-tokyo.ac.jp/shogi/)（コンピュータ将棋の対局場）の2025年の棋譜（CSA形式）を用意して、`データ/floodgate/2025/` に置く
2. 順番に動かす

```sh
.venv/bin/python 04_make_data.py
.venv/bin/python 04_train.py
.venv/bin/python 05_make_result.py
.venv/bin/python 05_train_value.py
```

`04_train.py` は、こちらの Mac では1時間くらいかかりました。

#5 は、上の4つが終わったあとに動かします。

```sh
.venv/bin/python 06_train.py 20    # 自分と対局して学ぶ、を20世代。止めても続きから始まる
.venv/bin/python 07_train.py       # 大きいモデルを、#3・#4 と同じ棋譜で学習する
```

動画の最終版は、`07_train.py` と同じ大きさのモデルに、自己対局の棋譜も学ばせたものです。その分の効果は、800局の対戦（400勝372敗28引き分け）でははっきりしませんでした。その実験用のコードは、ここには入れていません。

## 自分で対局する
[ShogiHome](https://github.com/sunfish-shogi/shogihome) などの、USI に対応した将棋ソフトに、`.sh` のファイルをエンジンとして登録します（Mac 用）。

- `駒を取るAI.sh`（#1）
- `先を読むAI.sh`（#2）
- `棋譜から学ぶAI.sh`（#3、学習が必要）
- `直感と先読みのAI.sh`（#4、学習が必要）
- `自分で強くなるAI.sh`（#5、学習が必要）
- `自分で強くなるAI_最終版.sh`（#5、学習が必要）

## 使っているもの
- [cshogi](https://github.com/TadaoYamaoka/cshogi)：将棋のルールの部品（GPL-3.0）
- [PyTorch](https://pytorch.org/)：ディープラーニングの部品
- NumPy

## ライセンス
GPL-3.0（`LICENSE`）。cshogi が GPL-3.0 なので、合わせています。
