"""#3 で使ったのと同じ対局・同じ順番で、「その局面で次に指す側が、最後に勝ったか」を書き出す（train_win.npy / test_win.npy）。"""
import importlib
import random
from multiprocessing import Pool

import numpy as np
from cshogi import CSA

m = importlib.import_module("04_make_data")


def read(path):
    r = m.read(path)
    if r is None:
        return None
    n, win = len(r[1]), CSA.Parser.parse_file(str(path))[0].win  # win：1＝先手の勝ち、2＝後手の勝ち
    if win not in (1, 2):
        return np.full(n, -1, np.int8), r[1]
    return np.array([(i % 2 == 0) == (win == 1) for i in range(n)], np.int8), r[1]


if __name__ == "__main__":
    files = sorted(f for f in (m.DATA / "floodgate/2025").rglob("*.csa") if m.month(f))
    test = [f for f in files if m.month(f)[1] == "12"]
    train = [f for f in files if m.month(f)[1] != "12"]
    random.seed(20261229)
    random.shuffle(train)
    random.shuffle(test)
    for name, fs, n in (("train", train, 40000), ("test", test, 2000)):
        got = []
        with Pool(5) as pool:
            for r in pool.imap(read, fs, chunksize=50):
                if r is not None:
                    got.append(r)
                if len(got) == n:
                    pool.terminate()
                    break
        y = np.concatenate([b for _, b in got])
        assert np.array_equal(y, np.load(m.DATA / f"{name}.npz")["y"])  # #3 のデータと同じ並びか
        w = np.concatenate([a for a, _ in got])
        np.save(m.DATA / f"{name}_win.npy", w)
        np.save(m.DATA / f"{name}_game.npy", np.repeat(np.arange(len(got), dtype=np.int32), [len(b) for _, b in got]))
        print(name, len(got), "局", len(w), "局面、勝ちの割合", (w == 1).mean(), "不明", (w < 0).mean())
