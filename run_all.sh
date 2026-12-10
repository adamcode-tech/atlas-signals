#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
(cd 01_stress_hrv && python train.py)
(cd 02_sleep_staging && python train.py)
(cd 03_voice_arousal && python train.py)
(cd 04_ear_assistant && python demo_day.py && python plot_day.py && python -m pytest -q tests)
