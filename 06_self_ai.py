"""自分で強くなった AI：手の選び方は 05_mcts.py とまったく同じ（1手200回）。ちがうのは、直感と「勝ちそうか」が自己対局で育ったものであること"""
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).parent
MODELS = ROOT / "データ/自己対局/policy.pt", ROOT / "データ/自己対局/value.pt"  # 06_train.py が作る、いちばん新しい「今の自分」
_spec = importlib.util.spec_from_file_location("mcts_for_06", ROOT / "05_mcts.py")  # #4 の AI とは別に読みこむ
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def self_ai(board):
    if m._nets is None:
        nets = m.p.Policy(), m.Value()
        for net, f in zip(nets, MODELS):
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            net.eval()
        m._nets = nets
    return m.mcts_ai(board)
