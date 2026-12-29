"""直感＋先読みの AI：#3 の直感で有望な手をしぼり、その先を読む（モンテカルロ木探索）"""
import importlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

p = importlib.import_module("04_policy")
VALUE = Path(__file__).parent / "データ/value.pt"
READ = 200  # 1手につき、何回先を読むか
CURIOUS = 1.5  # 大きいほど、まだ読んでいない手も試す


class Value(nn.Module):
    """盤の絵 → 次に指す側が勝ちそうか（−1：負けそう 〜 ＋1：勝ちそう）"""

    def __init__(self, c=96, blocks=6):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(42, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                  *[p.Block(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(c, 8, 1), nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(8 * 81, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.body(p.to_input(x)))[:, 0]  # 学習しやすいように、ここでは −1〜＋1 に直さない


_nets = None


def think(board):
    """直感（手ごとの確率）と、勝ちそうか（−1〜＋1）を答える"""
    global _nets
    if _nets is None:
        policy, value = p.Policy(), Value()
        policy.load_state_dict(torch.load(p.MODEL, map_location="cpu", weights_only=True))
        value.load_state_dict(torch.load(VALUE, map_location="cpu", weights_only=True))
        _nets = policy.eval(), value.eval()
    moves = list(board.legal_moves)
    x = torch.from_numpy(p.look(board))[None]
    with torch.no_grad():
        score = _nets[0](x)[0].numpy()[[p.move_number(m, board.turn) for m in moves]]
        value = math.tanh(_nets[1](x).item() / 2)
    chance = np.exp(score - score.max())
    return moves, chance / chance.sum(), value


class Node:
    """読んだ局面を1つ覚えておく"""

    def __init__(self, board):
        self.over = board.is_game_over()
        if self.over:
            self.value = -1.0  # 指せる手がない＝次に指す側の負け
            return
        self.moves, self.chance, self.value = think(board)
        self.count = np.zeros(len(self.moves))  # その手を何回読んだか
        self.total = np.zeros(len(self.moves))  # その手を読んだ結果の合計
        self.next = {}

    def pick(self):
        """「結果がよかった手」と「直感で有望なのに、まだ読んでいない手」の、つり合いで選ぶ"""
        done = self.count.sum()
        guess = (self.value + self.total.sum()) / (1 + done)  # まだ読んでいない手は、この局面の平均とみなす
        result = np.where(self.count > 0, self.total / np.maximum(self.count, 1), guess)
        hope = CURIOUS * self.chance * math.sqrt(done + 1) / (1 + self.count)
        return int(np.argmax(result + hope))


def read_once(board, node):
    """1回だけ先を読む。返すのは、次に指す側から見た結果"""
    if node.over:
        return node.value
    i = node.pick()
    board.push(node.moves[i])
    if i in node.next:
        result = -read_once(board, node.next[i])  # 相手から見た結果なので、裏返す
    else:
        node.next[i] = Node(board)
        result = -node.next[i].value
    board.pop()
    node.count[i] += 1
    node.total[i] += result
    return result


def search(board, times=READ):
    root = Node(board)
    for _ in range(times):
        read_once(board, root)
    return root


def mcts_ai(board):
    """いちばん多く読んだ手を選ぶ"""
    root = search(board)
    return root.moves[int(np.argmax(root.count))]
