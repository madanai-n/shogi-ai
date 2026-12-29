import cshogi
import random
from viewer import show_game

board = cshogi.Board()
moves = []  # 指した手を順番にためておくリスト

# 対局が終わるまで「選ぶ → 指す」をくり返す
while not board.is_game_over():
    # 1. 指せる手から、ランダムに1つ選ぶ
    move = random.choice(list(board.legal_moves))

    # 2. 選んだ手を指す（盤の駒が動く）
    board.push(move)

    # 3. 指した手を記録する
    moves.append(move)

# 指せる手がなくなった側（次に指す番だった側）の負け
if board.turn == cshogi.BLACK:
    result = "後手の勝ち"
else:
    result = "先手の勝ち"

print(len(moves), "手で終わり")
print(result)

# 4. 対局を1手ずつ見る画面を、ブラウザで開く
show_game(moves, result)
