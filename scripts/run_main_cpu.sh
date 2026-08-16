#!/usr/bin/env bash
set -euo pipefail
python run_full_cpu.py --steps 60000 --train-seeds 5 --eval-seeds 10 --episode-steps 150
