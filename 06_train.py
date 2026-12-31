"""自分で強くなる：自分と対局 → その結果から学習 → 今の自分と対戦し、勝ち越したら入れかえる、をくり返す。
出発点は #4 の AI（policy.pt と value.pt）。ここから先は、棋譜を使わない。
使い方：.venv/bin/python 06_train.py 世代の数　（止めても、続きから始まる。電池の残りが50%を切ったら待つ）"""
import importlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

p, m, s = (importlib.import_module(x) for x in ("04_policy", "05_mcts", "06_selfplay"))
ROOT = Path(__file__).parent
GAMES, TIMES = 240, 100  # 1世代の自己対局の数、1手に読む回数
MATCH, PASS = 60, 0.55  # 対戦の始まりの局面の数（この2倍の局数）、入れかえに必要な勝率（引き分けは半分）
WINDOW, BATCH, LR = 8, 512, 5e-5  # 学習に使うのは最近の何世代か。学習率は、2e-4 で2周すると対局を丸暗記して弱くなった（世代1）ので下げた


def wait_power():
    """電池で動いていて、残りが50%より少ないときは、電源につながるまで待つ"""
    while True:
        t = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        left = re.search(r"(\d+)%", t)
        if "Battery Power" not in t or not left or int(left[1]) >= 50:
            return
        time.sleep(30)


def openings(brain, n, seed):
    """直感のくじで14手だけ指した、対戦の始まりの局面"""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        b, line = s.cshogi.Board(), []
        for _ in range(14):
            moves = list(b.legal_moves)
            o = brain([p.look(b)])[0][0][[p.move_number(x, b.turn) for x in moves]]
            c = np.exp(o - o.max())
            x = moves[rng.choice(len(moves), p=c / c.sum())]
            line.append(s.cshogi.move_to_usi(x))
            b.push(x)
        out.append(line)
    return out


def learn(files, policy, value, out, dev, seed):
    d = [np.load(f) for f in files]
    x, mv, ct, win = (torch.from_numpy(np.concatenate([a[k] for a in d]).astype(t)) for k, t in
                      (("x", np.uint8), ("move", np.int64), ("count", np.float32), ("win", np.float32)))
    torch.manual_seed(seed)
    nets = p.Policy(), m.Value()
    for net, f in zip(nets, (policy, value)):
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net.to(dev).eval()  # 正規化の平均は動かさない（対局が少ないと、かたよるため）
    steps = max(1, len(x) // BATCH)
    opt = torch.optim.AdamW([q for net in nets for q in net.parameters()], lr=LR, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    order, total = torch.randperm(len(x)), torch.zeros(2)
    for i in range(steps):
        k = order[i * BATCH:(i + 1) * BATCH]
        a, c = x[k].to(dev), ct[k].to(dev)
        c = c / c.sum(1, keepdim=True)  # お手本：読んだ回数の割合
        like = torch.log_softmax(nets[0](a), 1).gather(1, mv[k].clamp(min=0).to(dev))
        miss = -(c * like).sum(1).mean()
        judge = torch.nn.functional.binary_cross_entropy_with_logits(nets[1](a), (win[k].to(dev) + 1) / 2)
        opt.zero_grad()
        (miss + judge).backward()
        opt.step()
        plan.step()
        total += torch.tensor([miss.item(), judge.item()])
    for net, f in zip(nets, out):
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f)
    return len(x), steps, (total / steps).tolist()


def run(total, box, log):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    box.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(exist_ok=True)
    best, fresh = (box / "policy.pt", box / "value.pt"), (box / "policy_new.pt", box / "value_new.pt")
    if not best[0].exists():
        shutil.copy(m.VALUE, best[1])
        shutil.copy(p.MODEL, best[0])
    done = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    for g in range(len(done) + 1, total + 1):
        wait_power()
        t, f = time.time(), box / f"gen_{g:03d}.npz"
        if not f.exists():
            pos, res, evals, _ = s.make(*best, GAMES, g, TIMES, dev)
            np.savez_compressed(box / "tmp.npz", x=np.stack([o[0] for o in pos]), move=np.stack([o[1] for o in pos]),
                                count=np.stack([o[2] for o in pos]), win=np.array([o[3] for o in pos], np.float32),
                                game=np.array(res, np.float32))
            (box / "tmp.npz").rename(f)
        t1, res = time.time(), np.load(f)["game"]
        n, steps, miss = learn([box / f"gen_{i:03d}.npz" for i in range(max(1, g - WINDOW + 1), g + 1)], *best, fresh, dev, g)
        t2 = time.time()
        new, old = s.Brain(*fresh, dev), s.Brain(*best, dev)
        r = np.array(s.match(new, old, openings(old, MATCH, 10000 + g), TIMES))
        rate = float((r > 0).mean() + (r == 0).mean() / 2)
        if rate >= PASS:
            for a, b in zip(fresh, best):
                shutil.copy(a, b)
        done.append({"世代": g, "自己対局の引き分け": float((res[:, 0] == 0).mean()), "平均手数": float(res[:, 1].mean()),
                     "学習の局面": n, "歩み": steps, "まちがい（手・勝ち負け）": miss,
                     "対戦": [int((r > 0).sum()), int((r < 0).sum()), int((r == 0).sum())], "勝率": rate, "入れかえ": rate >= PASS,
                     "秒（対局・学習・対戦）": [round(t1 - t), round(t2 - t1), round(time.time() - t2)]})
        log.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"世代{g} おわり {round(time.time() - t)}秒", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), ROOT / "データ/自己対局", ROOT / "記録/06_学習.json")
