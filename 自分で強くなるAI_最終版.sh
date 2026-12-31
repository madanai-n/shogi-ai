#!/bin/sh
# ShogiHome に登録するファイル （#5 の最終版）
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
exec .venv/bin/python usi_engine_07.py
