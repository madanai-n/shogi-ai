"""自分で強くなる AI の最終版。#4 と同じ「直感＋先読み」（1手200回）に、2つを足したもの：大きくしたモデルと、9手詰めまでの詰み探索。
モデルは 07_train.py で作る（動画の最終版は、そのあとに自己対局の棋譜も学ばせたもの）"""
import importlib
from pathlib import Path

import cshogi
import torch

p, m, s = (importlib.import_module(x) for x in ("04_policy", "05_mcts", "06_selfplay"))
MODELS = Path(__file__).parent / "データ/最終版"
SIZE = 128, 8  # モデルの幅と段数（#4 は 96, 6）
MATE = 9  # 何手詰めまで探すか
_nets = None


def nets():
    global _nets
    if _nets is None:
        _nets = p.Policy(*SIZE), m.Value(*SIZE)
        for net, name in zip(_nets, ("policy", "value")):
            net.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu", weights_only=True))
            net.eval()
    return _nets


def mate(board):
    """次に指す側が相手を詰ませられるなら、その手。なければ None（王手されているときは探さない）"""
    move = None if board.is_check() else board.mate_move(MATE)
    return next((x for x in board.legal_moves if cshogi.move_to_usi(x) == cshogi.move_to_usi(move)), None) if move else None


def final_ai(board, times=m.READ):
    move = mate(board)
    if move is not None:
        return move
    game = s.Game(None, noise=False)
    game.board = board
    while game.root.moves is None or game.root.done < times:
        if not game.down():
            continue
        if game.path and mate(board) is not None:  # 読んだ先に詰みがあれば、そこは勝ち
            game.leaf.over = 1.0
            game.back(1.0)
            continue
        with torch.inference_mode():
            x = torch.from_numpy(p.look(board))[None]
            chance, value = nets()[0](x), torch.tanh(nets()[1](x) / 2)
        game.open(chance[0].numpy(), value.item())
    return game.root.moves[int(game.root.count.argmax())]
