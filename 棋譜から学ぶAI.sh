#!/bin/sh
# ShogiHome に登録するファイル
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
exec .venv/bin/python usi_engine_04.py
