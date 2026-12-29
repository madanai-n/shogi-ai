"""次の一手を当てる練習をさせる。使い方：.venv/bin/python 04_train.py [何周するか]
試験（学習に使っていない12月の対局）の結果は、画面には出さず 記録/04_学習.json に書く（先に予想するため）。"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

p = importlib.import_module("04_policy")
ROOT = Path(__file__).parent
LOG = ROOT / "記録/04_学習.json"
BATCH = 1024


def load(name):
    d = np.load(ROOT / f"データ/{name}.npz")
    return torch.from_numpy(d["x"]), torch.from_numpy(d["y"].astype(np.int64))


def exam(net, x, y, dev):
    """試験：いちばん指したい手が、実際の手と同じだった割合"""
    net.eval()
    hit = 0
    with torch.no_grad():
        for i in range(0, len(y), 4096):
            hit += (net(x[i:i + 4096].to(dev)).argmax(1) == y[i:i + 4096].to(dev)).sum().item()
    net.train()
    return hit / len(y)


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    LOG.parent.mkdir(exist_ok=True)
    torch.manual_seed(20261229)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    (x, y), (tx, ty) = load("train"), load("test")
    net = p.Policy().to(dev)
    steps = epochs * (len(y) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    pick = torch.randperm(len(ty))[:20000]  # 途中の試験は2万局面だけ。最後に全部で試験する
    log, t = {"学習の局面": len(y), "試験の局面": len(ty), "記録": []}, time.time()
    log["記録"].append({"歩み": 0, "試験の正解率": exam(net, tx[pick], ty[pick], dev)})
    step, total = 0, 0.0
    for epoch in range(epochs):
        order = torch.randperm(len(y))
        for i in range(0, len(y) - BATCH + 1, BATCH):
            k = order[i:i + BATCH]
            loss = torch.nn.functional.cross_entropy(net(x[k].to(dev)), y[k].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            step += 1
            total += loss.detach()
            if step % 500 == 0 or step == steps:
                n = step % 500 or 500
                log["記録"].append({"歩み": step, "秒": round(time.time() - t), "まちがいの大きさ": total.item() / n,
                                  "試験の正解率": exam(net, tx[pick], ty[pick], dev)})
                total = 0.0
                torch.save(net.state_dict(), p.MODEL)
                LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"{step}/{steps} 歩、{round(time.time() - t)}秒", flush=True)
    log["最後の試験の正解率（全局面）"] = exam(net, tx, ty, dev)
    LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("学習おわり")
