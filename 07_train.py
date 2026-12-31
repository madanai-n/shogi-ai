"""大きいモデル（幅128・8段）を、#3・#4 と同じ棋譜で学習する。使い方：.venv/bin/python 07_train.py [ためす歩数]
先に 04_make_data.py と 05_make_result.py が必要。できたモデルは データ/最終版/、記録は 記録/07_学習.json。
動画の最終版は、このあとに自己対局の棋譜も学ばせている（その分の効果は、800局の対戦でははっきりしなかった）。"""
import importlib
import json
import sys
import time

import torch

p, m, t4, t5, f7 = (importlib.import_module(x) for x in ("04_policy", "05_mcts", "04_train", "05_train_value", "07_final_ai"))
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None  # 小さく試すとき用
OUT = f7.MODELS if LIMIT is None else f7.MODELS.with_name("最終版_ためし")
LOG = f7.MODELS.parents[1] / ("記録/07_学習.json" if LIMIT is None else "記録/07_学習_ためし.json")
BATCH = 1024
log = {}


def learn(name, net, x, y, loss_of, test, lr, decay, dev, every=500):
    """全部の局面を1周する"""
    steps, t = LIMIT or len(y) // BATCH, time.time()
    order = torch.randperm(len(y))
    net.to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for s in range(1, steps + 1):
        k = order[(s - 1) * BATCH:s * BATCH]
        loss = loss_of(net(x[k].to(dev)), y[k].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if s % every == 0 or s == steps:
            log.setdefault(name, []).append({"歩み": s, "秒": round(time.time() - t), "試験": test(net)})
            LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
            torch.save({a: b.cpu() for a, b in net.state_dict().items()}, OUT / f"{name}.pt")
            print(name, f"{s}/{steps}", log[name][-1], flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(20261230)
    (x, y), (tx, ty) = t4.load("train"), t4.load("test")
    pick = torch.randperm(len(ty))[:20000]
    policy = p.Policy(*f7.SIZE)
    learn("policy", policy, x, y, torch.nn.functional.cross_entropy, lambda n: t4.exam(n, tx[pick], ty[pick], dev), 2e-3, 1e-4, dev)
    del x, y, tx, ty
    (x, w), (tx, tw) = t5.load("train", 4, 1), t5.load("test", 4, 2)
    value = m.Value(*f7.SIZE)  # 体の部分は、直感のネットワークから始める
    value.body.load_state_dict({k[4:]: v for k, v in policy.state_dict().items() if int(k.split(".")[1]) < f7.SIZE[1] + 3})
    learn("value", value, x, w, t5.bce, lambda n: t5.exam(n, tx, tw, dev), 1e-3, 1e-3, dev, 200)
    print("学習おわり")
