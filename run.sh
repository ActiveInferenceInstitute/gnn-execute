#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python3}"
"$python_bin" -c 'import sys; (3, 14) <= sys.version_info < (3, 16) or sys.exit("select Python 3.14 or 3.15 through PYTHON")'
exec "$python_bin" -m unittest discover -s tests -v
