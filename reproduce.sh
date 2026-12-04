#!/usr/bin/env bash
# Runs the tests and every experiment at the configuration of src/config.py (about 35 minutes on 4 CPUs).
set -e
python -m pytest
for e in exp1 exp2 exp3 exp4 exp5 exp6; do
  python -m exp.$e
done
