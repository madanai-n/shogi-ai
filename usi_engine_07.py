"""自作 AI を ShogiHome などの将棋ソフトから使えるようにする「つなぎ役」。

将棋ソフトとは USI という決まった言葉でやりとりする。
ShogiHome には、このファイルではなく「自分で強くなるAI_最終版.sh」を登録する。
"""
import importlib
import sys

import cshogi

NAME = "自分で強くなるAI（最終版）"
choose_move = importlib.import_module("07_final_ai").final_ai


def send(text):
    print(text, flush=True)


def read_position(words):
    """「position startpos moves 7g7f ...」を読んで、盤を作る"""
    if "moves" in words:
        i = words.index("moves")
        start, moves = words[1:i], words[i + 1:]
    else:
        start, moves = words[1:], []
    board = cshogi.Board() if start[0] == "startpos" else cshogi.Board(" ".join(start[1:]))
    for usi in moves:
        board.push_usi(usi)
    return board


def main():
    board = cshogi.Board()
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "usi":
            send(f"id name {NAME}")
            send("id author マダナイ")
            send("usiok")
        elif words[0] == "isready":
            send("readyok")
        elif words[0] == "position":
            board = read_position(words)
        elif words[0] == "go":
            if board.is_game_over():
                send("bestmove resign")  # 指せる手がない＝負け
            else:
                send("bestmove " + cshogi.move_to_usi(choose_move(board)))
        elif words[0] == "quit":
            break


if __name__ == "__main__":
    main()
