"""floodgate（将棋ソフト同士の対局場）の棋譜から、（盤, 次の一手）の組を作る。
使う対局：両者のレートが3000以上、投了か入玉宣言で終わり、60手以上。
12月の対局は、学習に使わず「試験」にする。1日おきに分けず月で分けるのは、同じ対局や似た対局が混ざらないように。
使い方：.venv/bin/python 04_make_data.py [使う対局の数]"""
import importlib
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cshogi
import numpy as np
from cshogi import CSA

p = importlib.import_module("04_policy")
DATA = Path(__file__).parent / "データ"


def read(path):
    try:
        g = CSA.Parser.parse_file(str(path))[0]
        if min(g.ratings) < 3000 or len(g.moves) < 60 or g.endgame not in ("%TORYO", "%KACHI"):
            return None
        board = cshogi.Board(g.sfen)
        xs, ys = [], []
        for move in g.moves:
            if not board.is_legal(move):
                return None
            xs.append(p.look(board))
            ys.append(p.move_number(move, board.turn))
            board.push(move)
        return np.array(xs), np.array(ys, dtype=np.int16)
    except Exception:
        return None  # こわれた棋譜は使わない


def month(path):
    return re.search(r"\+2025(\d\d)\d{8}\.csa$", path.name)


if __name__ == "__main__":
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    files = sorted(f for f in (DATA / "floodgate/2025").rglob("*.csa") if month(f))
    test = [f for f in files if month(f)[1] == "12"]
    train = [f for f in files if month(f)[1] != "12"]
    random.seed(20261229)
    random.shuffle(train)
    random.shuffle(test)
    print("棋譜", len(files), "（学習用の候補", len(train), "／試験用の候補", len(test), "）")
    for name, fs, n in (("train", train, want), ("test", test, max(want // 20, 50))):
        got = []
        with Pool(6) as pool:
            for r in pool.imap(read, fs, chunksize=50):
                if r is not None:
                    got.append(r)
                if len(got) == n:
                    pool.terminate()
                    break
        np.savez(DATA / f"{name}.npz", x=np.concatenate([a for a, _ in got]), y=np.concatenate([b for _, b in got]))
        print(name, len(got), "局", sum(len(b) for _, b in got), "局面")
