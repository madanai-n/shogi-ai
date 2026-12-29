"""棋譜から学ぶ AI：盤を見て「次の一手」を当てるニューラルネットワーク（先読みはしない）"""
from pathlib import Path

import cshogi
import numpy as np
import torch
from torch import nn

MODEL = Path(__file__).parent / "データ/policy.pt"
KINDS = 27  # 手の種類：動く向き10 × 成る・成らない ＋ 持ち駒7
# 動く向き（筋の差, 段の差）。最後の2つは桂馬
WAYS = {(0, -1): 0, (-1, -1): 1, (1, -1): 2, (-1, 0): 3, (1, 0): 4,
        (0, 1): 5, (-1, 1): 6, (1, 1): 7, (-1, -2): 8, (1, -2): 9}


def look(board):
    """盤を、次に指す側から見た数字の列にする（盤81マス ＋ 持ち駒14）"""
    pieces = np.array(board.pieces, dtype=np.uint8)
    mine, yours = board.pieces_in_hand
    if board.turn == cshogi.WHITE:
        pieces = pieces[::-1]  # 後手番なら盤を180度回し、先手と後手の駒を入れかえる
        pieces = np.where(pieces == 0, 0, pieces ^ 16)
        mine, yours = yours, mine
    return np.concatenate([pieces, np.array(mine + yours if isinstance(mine, list) else [*mine, *yours])]).astype(np.uint8)


def move_number(move, turn):
    """手を 0〜2186 の番号にする（手の種類 × 行き先のマス）"""
    to = cshogi.move_to(move)
    if turn == cshogi.WHITE:
        to = 80 - to
    if cshogi.move_is_drop(move):
        return (20 + cshogi.move_drop_hand_piece(move)) * 81 + to
    start = cshogi.move_from(move)
    if turn == cshogi.WHITE:
        start = 80 - start
    df, dr = to // 9 - start // 9, to % 9 - start % 9
    if abs(dr) != 2 or abs(df) != 1:  # 桂馬でなければ、向きだけを見る
        df, dr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
    return (WAYS[df, dr] + 10 * bool(cshogi.move_is_promotion(move))) * 81 + to


def to_input(x):
    """数字の列（まとめて）を、ネットワークに入れる42枚の 9×9 の絵にする"""
    x = x.long()
    board, hand = x[:, :81], x[:, 81:]
    planes = nn.functional.one_hot(board, 32)[:, :, [*range(1, 15), *range(17, 31)]]  # 駒の種類ごとに1枚
    planes = planes.permute(0, 2, 1).reshape(-1, 28, 9, 9).float()
    most = torch.tensor([18, 4, 4, 4, 4, 2, 2] * 2, device=x.device)
    hands = (hand / most)[:, :, None, None].expand(-1, 14, 9, 9)  # 持ち駒は、枚数の割合で塗りつぶす
    return torch.cat([planes, hands], 1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.relu(x + self.net(x))


class Policy(nn.Module):
    """盤の絵 → 2187通りの手それぞれの「指したさ」"""

    def __init__(self, c=96, blocks=6):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(42, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                 *[Block(c) for _ in range(blocks)], nn.Conv2d(c, KINDS, 1), nn.Flatten())

    def forward(self, x):
        return self.net(to_input(x))


_net = None


def policy_ai(board):
    """指せる手の中で、いちばん「指したさ」が高い手を選ぶ"""
    global _net
    if _net is None:
        _net = Policy()
        _net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        _net.eval()
    with torch.no_grad():
        score = _net(torch.from_numpy(look(board))[None])[0]
    return max(board.legal_moves, key=lambda move: score[move_number(move, board.turn)].item())
