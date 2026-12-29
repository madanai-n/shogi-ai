import importlib
import random

import cshogi

# 駒の値段は、前の AI（価値の高い駒を取る AI）と同じものを使う
PRICE = importlib.import_module("02_capture").PRICE

# 持ち駒の並び順（board.pieces_in_hand の順番）
HAND = [cshogi.PAWN, cshogi.LANCE, cshogi.KNIGHT, cshogi.SILVER,
        cshogi.GOLD, cshogi.BISHOP, cshogi.ROOK]

MATE = 10000  # 詰ませたときの点数（駒をどれだけ取っても届かない大きさ）
INF = 99999   # どの点数よりも大きい数


def evaluate(board):
    """盤の点数。次に指す側から見て、得ならプラス、損ならマイナス"""
    score = 0  # まず、先手から見た点数を計算する

    # 1. 盤の上の駒
    for piece in board.pieces:
        if piece == 0:
            continue  # 空いているマス
        if piece < 16:
            score += PRICE.get(piece, 0)       # 先手の駒（玉は 0 点）
        else:
            score -= PRICE.get(piece - 16, 0)  # 後手の駒は、16 を引くと種類が分かる

    # 2. 持ち駒
    black_hand, white_hand = board.pieces_in_hand
    for kind, black_count, white_count in zip(HAND, black_hand, white_hand):
        score += PRICE[kind] * (black_count - white_count)

    # 3. 次に指す側から見た点数に直す
    return score if board.turn == cshogi.BLACK else -score


def one_move_scores(board):
    """指せる手を全部試して、（手, 自分から見た点数）のリストを返す"""
    scores = []
    for move in list(board.legal_moves):
        board.push(move)                # 1. 指してみる
        if board.is_game_over():
            score = MATE                # 相手の指せる手がない＝自分の勝ち
        else:
            score = -evaluate(board)    # 2. 相手から見た点数なので、符号を逆にする
        board.pop()                     # 3. 元に戻す
        scores.append((move, score))
    return scores


def one_move_ai(board):
    """1手読み：指した直後の点数が、一番高い手を選ぶ（同じ点数なら、でたらめ）"""
    scores = one_move_scores(board)
    best = max(score for move, score in scores)
    return random.choice([move for move, score in scores if score == best])


def search(board, depth):
    """depth 手先まで読んだときの点数（次に指す側から見て）"""
    if board.is_game_over():
        # 指せる手がない＝次に指す側の負け。早い詰みほど（depth が多く残るほど）大きい点数
        return -(MATE + depth)
    if depth == 0:
        return evaluate(board)  # 読み終わったら、盤の点数を見る

    best = -INF
    for move in list(board.legal_moves):
        board.push(move)
        score = -search(board, depth - 1)  # 相手も、相手にとって一番いい手を選ぶ
        board.pop()
        best = max(best, score)
    return best


def move_scores(board, depth):
    """指せる手を全部、depth 手先まで読んで、（手, 自分から見た点数）のリストを返す"""
    scores = []
    for move in list(board.legal_moves):
        board.push(move)
        scores.append((move, -search(board, depth - 1)))
        board.pop()
    return scores


def two_move_ai(board):
    """2手読み：相手に一番いい手を指されたあとの点数が、一番高い手を選ぶ"""
    scores = move_scores(board, 2)
    best = max(score for move, score in scores)
    return random.choice([move for move, score in scores if score == best])


def alphabeta(board, depth, alpha, beta):
    """search と同じ答えを、読まなくていい手を飛ばして速く出す

    alpha：自分がもう確保している点数
    beta ：相手が許してくれる上限（これ以上になる局面は、相手が避ける）
    """
    if board.is_game_over():
        return -(MATE + depth)
    if depth == 0:
        return evaluate(board)

    for move in list(board.legal_moves):
        board.push(move)
        score = -alphabeta(board, depth - 1, -beta, -alpha)  # 相手から見るので、入れかえて逆にする
        board.pop()
        alpha = max(alpha, score)
        if alpha >= beta:
            break  # 相手はこの局面を選ばない。残りの手は読まなくていい
    return alpha


def best_moves(board, depth):
    """depth 手先まで読んで、一番高い点数と、その点数の手を全部返す"""
    best, moves = -INF, []
    for move in list(board.legal_moves):
        board.push(move)
        # 「best と同じ点数」も正しく見分けたいので、1点だけ広げて読む
        score = -alphabeta(board, depth - 1, -INF, -(best - 1))
        board.pop()
        if score > best:
            best, moves = score, [move]
        elif score == best:
            moves.append(move)
    return best, moves


def three_move_ai(board):
    """3手読み：自分 → 相手 → 自分 と読む"""
    best, moves = best_moves(board, 3)
    return random.choice(moves)


if __name__ == "__main__":
    print("最初の局面:", evaluate(cshogi.Board()))
