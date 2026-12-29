"""対局を1手ずつ見る画面（kifu.html）を作る道具。

使い方:
    from viewer import show_game
    show_game(moves, "先手の勝ち")   # moves は指した手のリスト
"""
import json
import webbrowser
from pathlib import Path

import cshogi
from cshogi import KIF

PAGE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>1手ずつ見る</title>
<style>
  body { font-family: "Hiragino Sans", sans-serif; background: #f6f1e4; color: #222;
         text-align: center; margin: 0; padding: 16px; }
  #info { font-size: 24px; font-weight: bold; margin: 4px 0 12px; }
  #board svg { width: min(92vw, calc((100vh - 200px) * 1.2)); height: auto; }
  button { font-size: 18px; padding: 8px 16px; margin: 4px; cursor: pointer; }
  #bar { width: min(90vw, 680px); }
  #help { font-size: 14px; color: #666; }
</style>
</head>
<body>
<div id="info"></div>
<div id="board"></div>
<input id="bar" type="range" min="0" value="0" aria-label="手数">
<div>
  <button id="first">最初</button>
  <button id="prev">◀ 前</button>
  <button id="play">再生</button>
  <button id="next">次 ▶</button>
  <button id="last">最後</button>
  <select id="speed" aria-label="再生の速さ">
    <option value="1000">ゆっくり</option>
    <option value="400" selected>ふつう</option>
    <option value="80">はやい</option>
  </select>
</div>
<div id="help">キーボード：← → で1手ずつ、スペースで再生・停止</div>
<script>
const boards = __BOARDS__;
const labels = __LABELS__;
const $ = id => document.getElementById(id);
let now = 0, timer = null;
$("bar").max = boards.length - 1;

function show(n) {
  now = Math.max(0, Math.min(boards.length - 1, n));
  $("board").innerHTML = boards[now];
  $("info").textContent = labels[now];
  $("bar").value = now;
}
function stop() { clearInterval(timer); timer = null; $("play").textContent = "再生"; }
function start() {
  if (now === boards.length - 1) show(0);
  $("play").textContent = "停止";
  timer = setInterval(() => {
    show(now + 1);
    if (now === boards.length - 1) stop();
  }, Number($("speed").value));
}
function toggle() { timer ? stop() : start(); }

$("first").onclick = () => { stop(); show(0); };
$("prev").onclick = () => { stop(); show(now - 1); };
$("next").onclick = () => { stop(); show(now + 1); };
$("last").onclick = () => { stop(); show(boards.length - 1); };
$("play").onclick = toggle;
$("bar").oninput = e => { stop(); show(Number(e.target.value)); };
$("speed").onchange = () => { if (timer) { stop(); start(); } };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") { e.preventDefault(); stop(); show(now - 1); }
  if (e.key === "ArrowRight") { e.preventDefault(); stop(); show(now + 1); }
  if (e.key === " ") { e.preventDefault(); toggle(); }
});
// ボタンを押したあとにスペースを押しても、二重に動かないようにする
document.querySelectorAll("button").forEach(b => b.addEventListener("click", () => b.blur()));
show(Number(location.hash.slice(1)) || 0);  // kifu.html#20 で20手目から開く
</script>
</body>
</html>
"""


def show_game(moves, result="", path="kifu.html", open_browser=True):
    """初期局面から moves を順に指し、1手ずつ見られる画面を作って開く。"""
    board = cshogi.Board()
    boards = [str(board.to_svg())]
    labels = [f"対局開始（全{len(moves)}手）"]
    prev = None
    for i, move in enumerate(moves, 1):
        mark = "▲" if board.turn == cshogi.BLACK else "△"
        text = KIF.move_to_kif(move, prev).strip().replace("\u3000", "")
        board.push(move)
        boards.append(str(board.to_svg(lastmove=move)))
        labels.append(f"{i}手目　{mark}{text}")
        prev = move
    if result:
        labels[-1] += f"　{result}"

    def to_js(data):
        # HTML の中に安全に入れるため、「</」を分けておく
        return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")

    html = PAGE.replace("__LABELS__", to_js(labels)).replace("__BOARDS__", to_js(boards))
    out = Path(path).resolve()
    out.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(out.as_uri())
    return out
