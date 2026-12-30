#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Set up the Python environment following README.md, then reopen this launcher."
  exit 1
fi
exec .venv/bin/python -m ai_router.app
