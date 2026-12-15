#!/bin/bash
cd "$(dirname "$0")"
APP=${1:-mark_ui_sharp.py}
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec $PY "$APP" --fullscreen
