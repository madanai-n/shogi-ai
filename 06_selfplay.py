"""自分と対局して、学習の材料を作る。探索のしかたは 05_mcts.py と同じ。
たくさんの対局を同時に進め、局面をまとめてネットワークに見せるので速い。
05_mcts.py との違いは2つ：最初の30手は回数に比例したくじで手を選ぶ、読み始めに少しだけ手を散らす（同じ将棋ばかりにならないように）。
材料：盤、どの手を何回読んだか、最後に勝ったか。使い方：.venv/bin/python 06_selfplay.py 直感 勝ちそうか 出力.npz 局数 種 [読む回数]"""
import importlib
import math
import sys
import time

import cshogi
import numpy as np
import torch

p, m = importlib.import_module("04_policy"), importlib.import_module("05_mcts")
LONGEST = 320  # これより長い対局は引き分け
LOTTERY = 30
TOP = 16  # 覚えておく手の数（読んだ回数の多い順）


class Node:
    __slots__ = ("moves", "chance", "value", "count", "total", "next", "over", "sum", "done")

    def __init__(self):
        self.next, self.over, self.moves = {}, None, None


def ending(board):
    """対局が終わる局面なら、次に指す側から見た結果。終わらなければ None"""
    if board.is_game_over():
        return -1.0
    r = board.is_draw()
    if r == cshogi.REPETITION_DRAW:
        return 0.0
    if r == cshogi.REPETITION_WIN:
        return 1.0
    if r == cshogi.REPETITION_LOSE:
        return -1.0
    return None


class Brain:
    def __init__(self, policy, value, dev):
        self.dev = dev
        self.p, self.v = p.Policy(), m.Value()
        self.p.load_state_dict(torch.load(policy, map_location="cpu", weights_only=True))
        self.v.load_state_dict(torch.load(value, map_location="cpu", weights_only=True))
        self.p, self.v = self.p.eval().to(dev), self.v.eval().to(dev)

    @torch.inference_mode()
    def __call__(self, xs):
        x = torch.from_numpy(np.stack(xs)).to(self.dev)
        a, b = self.p(x), torch.tanh(self.v(x) / 2)
        return a.cpu().numpy(), b.cpu().numpy()


class Game:
    def __init__(self, rng, noise=True, start=()):
        self.board, self.rng, self.noise = cshogi.Board(), rng, noise
        for u in start:
            self.board.push_usi(u)
        self.root, self.path, self.log, self.ply, self.result = Node(), [], [], len(start), None
        self.fresh = True

    def down(self):
        """読む局面まで進む。ネットワークに見せる局面があれば True"""
        node, board = self.root, self.board
        while True:
            if node.over is not None:
                self.back(node.over)
                return False
            if node.moves is None:
                if self.path:
                    node.over = ending(board)
                    if node.over is not None:
                        self.back(node.over)
                        return False
                self.leaf = node
                return True
            done = node.done
            guess = (node.value + node.sum) / (1 + done)
            q = np.where(node.count > 0, node.total / np.maximum(node.count, 1), guess)
            i = int(np.argmax(q + m.CURIOUS * math.sqrt(done + 1) * node.chance / (1 + node.count)))
            self.path.append((node, i))
            board.push(node.moves[i])
            if i not in node.next:
                node.next[i] = Node()
            node = node.next[i]

    def open(self, score, value):
        """ネットワークの答えを、局面に書きこむ"""
        n, board = self.leaf, self.board
        n.moves = list(board.legal_moves)
        s = score[[p.move_number(x, board.turn) for x in n.moves]]
        c = np.exp(s - s.max())
        n.chance, n.value = c / c.sum(), float(value)
        n.count, n.total, n.sum, n.done = np.zeros(len(n.moves)), np.zeros(len(n.moves)), 0.0, 0
        self.back(n.value)

    def back(self, value):
        """結果を、来た道にもどしながら書く"""
        for node, i in reversed(self.path):
            value = -value
            self.board.pop()
            node.count[i] += 1
            node.total[i] += value
            node.sum += value
            node.done += 1
        self.path.clear()

    def scatter(self):
        r = self.root
        if self.noise and self.fresh and r.moves is not None:
            r.chance = 0.75 * r.chance + 0.25 * self.rng.dirichlet(np.full(len(r.moves), 10 / len(r.moves)))
        self.fresh = self.fresh and r.moves is None

    def play(self):
        """読み終わったので、1手指す"""
        r, b = self.root, self.board
        top = np.argsort(-r.count, kind="stable")[:TOP]
        if self.noise:
            num = np.full(TOP, -1, np.int16)
            cnt = np.zeros(TOP, np.uint16)
            num[:len(top)], cnt[:len(top)] = [p.move_number(r.moves[i], b.turn) for i in top], r.count[top]
            self.log.append((p.look(b), num, cnt, b.turn))
        i = int(self.rng.choice(len(r.moves), p=r.count / r.count.sum())) if self.noise and self.ply < LOTTERY else int(top[0])
        self.step(r.moves[i])
        return r.moves[i]

    def step(self, move):
        """盤を1手進め、読んだ結果のうち、その手の先だけを残す"""
        r, b = self.root, self.board
        i = r.moves.index(move) if r.moves is not None else None
        b.push(move)
        self.ply += 1
        self.root = r.next.get(i) or Node()
        self.root.over, self.fresh = None, True
        e = ending(b)
        if e is None and self.ply >= LONGEST:
            e = 0.0
        if e is not None:
            self.result = e if b.turn == cshogi.BLACK else -e  # 先手から見た結果


def make(policy, value, games, seed, times, dev="mps", together=128, limit=None):
    brain, rng = Brain(policy, value, dev), np.random.default_rng(seed)
    live, made, out, res, t, evals = [Game(rng) for _ in range(min(together, games))], min(together, games), [], [], time.time(), 0
    while live and (limit is None or time.time() - t < limit):
        for g in live:
            g.scatter()
        ask = []
        for g in live:
            if g.root.moves is not None and g.root.done >= times:
                g.play()
                if g.result is not None:
                    continue
            if g.down():
                ask.append(g)
        if ask:
            a, b = brain([p.look(g.board) for g in ask])
            for g, x, y in zip(ask, a, b):
                g.open(x, y)
            evals += len(ask)
        for k, g in enumerate(live):
            if g.result is not None:
                res.append((g.result, g.ply))
                out += [(x, n, c, g.result if turn == cshogi.BLACK else -g.result) for x, n, c, turn in g.log]
                live[k] = Game(rng) if made < games else None
                made += 1
        live = [g for g in live if g is not None]
    return out, res, evals, time.time() - t


def match(new, old, starts, times):
    """新しいAIと今のAIの対戦。始まりの局面ごとに、先手と後手を入れかえて2局。新しいAIから見た結果を返す"""
    games = [(Game(None, False, u), Game(None, False, u), side) for u in starts for side in (cshogi.BLACK, cshogi.WHITE)]
    out, live = [None] * len(games), list(range(len(games)))
    while live:
        ask = ([], [])
        for k in live:
            a, b, side = games[k]
            who = 0 if a.board.turn == side else 1
            me, you = (a, b) if who == 0 else (b, a)
            if me.root.moves is not None and me.root.done >= times:
                you.step(me.play())
                if me.result is not None:
                    out[k] = me.result if side == cshogi.BLACK else -me.result
            elif me.down():
                ask[who].append(me)
        for brain, gs in zip((new, old), ask):
            if gs:
                for g, x, y in zip(gs, *brain([p.look(g.board) for g in gs])):
                    g.open(x, y)
        live = [k for k in live if out[k] is None]
    return out


if __name__ == "__main__":
    pol, val, dst, games, seed = sys.argv[1:4] + [int(x) for x in sys.argv[4:6]]
    out, res, evals, sec = make(pol, val, games, seed, int(sys.argv[6]) if len(sys.argv) > 6 else 100)
    np.savez_compressed(dst, x=np.stack([o[0] for o in out]), move=np.stack([o[1] for o in out]), count=np.stack([o[2] for o in out]),
                        win=np.array([o[3] for o in out], np.float32), game=np.array(res, np.float32))
    r = np.array(res)
    print(f"{len(res)}局 {len(out)}局面 {sec:.0f}秒 先手の勝ち{(r[:, 0] > 0).mean():.2f} 引き分け{(r[:, 0] == 0).mean():.2f} 平均{r[:, 1].mean():.0f}手")
