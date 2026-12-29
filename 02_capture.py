import cshogi
import random
from collections import Counter
from viewer import show_game

# 駒の値段（高い駒ほど大きい数）
PRICE = {
    cshogi.PAWN: 1,         # 歩
    cshogi.LANCE: 3,        # 香
    cshogi.KNIGHT: 4,       # 桂
    cshogi.SILVER: 5,       # 銀
    cshogi.GOLD: 6,         # 金
    cshogi.BISHOP: 8,       # 角
    cshogi.ROOK: 10,        # 飛
    cshogi.PROM_PAWN: 7,    # と金
    cshogi.PROM_LANCE: 6,   # 成香
    cshogi.PROM_KNIGHT: 6,  # 成桂
    cshogi.PROM_SILVER: 6,  # 成銀
    cshogi.PROM_BISHOP: 10, # 馬
    cshogi.PROM_ROOK: 12,   # 龍
}


def random_ai(board):
    """でたらめに指す AI"""
    return random.choice(list(board.legal_moves))


def capture_price(board, move):
    """その手で取れる駒の値段（取れないなら 0）"""
    piece = board.piece_type(cshogi.move_to(move))
    return PRICE.get(piece, 0)


def capture_ai(board):
    """一番高い駒を取る AI（取れる駒がなければ、でたらめ）"""
    moves = list(board.legal_moves)
    best = max(capture_price(board, move) for move in moves)
    return random.choice([move for move in moves if capture_price(board, move) == best])


def play(black, white, max_moves=2000):
    """1局指す。勝った側（BLACK / WHITE）か、引き分けなら None を返す"""
    board = cshogi.Board()
    moves = []
    seen = Counter([board.zobrist_hash()])  # 同じ局面が何回出たか
    while not board.is_game_over():
        ai = black if board.turn == cshogi.BLACK else white
        move = ai(board)
        board.push(move)
        moves.append(move)
        seen[board.zobrist_hash()] += 1
        if seen[board.zobrist_hash()] == 4:
            return None, moves, "千日手"
        if len(moves) >= max_moves:
            return None, moves, "手数切れ"
    winner = cshogi.WHITE if board.turn == cshogi.BLACK else cshogi.BLACK
    return winner, moves, "詰み"


if __name__ == "__main__":
    win = lose = draw = 0
    for i in range(100):
        # 公平になるように、先手と後手を1局ごとに入れかえる
        if i % 2 == 0:
            winner, moves, reason = play(capture_ai, random_ai)
            me = cshogi.BLACK
        else:
            winner, moves, reason = play(random_ai, capture_ai)
            me = cshogi.WHITE

        if winner is None:
            draw += 1
        elif winner == me:
            win += 1
        else:
            lose += 1

    print("駒を取る AI から見て", win, "勝", lose, "敗", draw, "引き分け")
    show_game(moves, reason)  # 最後の1局を見る
