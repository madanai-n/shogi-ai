"""「この局面は、次に指す側が勝ちそうか」を当てる練習。体の部分は、#3 の直感のネットワークから始める。
同じ対局の局面は似ているので、4つに1つだけ使う。結果は 記録/05_学習.json"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

p, m = importlib.import_module("04_policy"), importlib.import_module("05_mcts")
ROOT = Path(__file__).parent
LOG = ROOT / "記録/05_学習.json"
BATCH = 1024
bce = torch.nn.functional.binary_cross_entropy_with_logits


def load(name, step, seed):
    x, w = np.load(ROOT / f"データ/{name}.npz")["x"], np.load(ROOT / f"データ/{name}_win.npy")
    k = np.arange(np.random.default_rng(seed).integers(step), len(w), step)
    k = k[w[k] >= 0]
    return torch.from_numpy(x[k]), torch.from_numpy(w[k].astype(np.float32))


def exam(net, x, w, dev):
    """試験：勝つ側を当てた割合と、まちがいの大きさ"""
    net.eval()
    with torch.no_grad():
        o = torch.cat([net(x[i:i + 4096].to(dev)).cpu() for i in range(0, len(w), 4096)])
    net.train()
    return ((o > 0) == (w > 0.5)).float().mean().item(), bce(o, w).item()


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None  # 小さく試すとき用
    LOG.parent.mkdir(exist_ok=True)
    torch.manual_seed(20261229)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    (x, w), (tx, tw) = load("train", 4, 1), load("test", 4, 2)
    net = m.Value()
    net.body.load_state_dict({k[4:]: v for k, v in torch.load(p.MODEL, map_location="cpu", weights_only=True).items()
                              if k.startswith("net.") and int(k.split(".")[1]) < 9})
    net = net.to(dev)
    steps = limit or len(w) // BATCH
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    order, t, total = torch.randperm(len(w)), time.time(), 0.0
    log = {"学習の局面": len(w), "試験の局面": len(tw), "記録": []}
    out = m.VALUE if not limit else m.VALUE.with_name("value_ためし.pt")
    for s in range(1, steps + 1):
        k = order[(s - 1) * BATCH:s * BATCH]
        loss = bce(net(x[k].to(dev)), w[k].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        total += loss.detach()
        if s % 200 == 0 or s == steps:
            hit, miss = exam(net, tx, tw, dev)
            log["記録"].append({"歩み": s, "秒": round(time.time() - t), "学習のまちがい": total.item() / (s % 200 or 200),
                              "試験で勝つ側を当てた割合": hit, "試験のまちがい": miss})
            total = 0.0
            torch.save(net.state_dict(), out)
            if not limit:
                LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
            print(log["記録"][-1], flush=True)
    print("学習おわり")
