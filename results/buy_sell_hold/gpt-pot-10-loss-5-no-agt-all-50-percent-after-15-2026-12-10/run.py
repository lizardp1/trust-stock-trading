#!/usr/bin/env python3
"""Run/resume both no-AGT penalty experiments under their shared $300 cap."""
import importlib.util
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
IMPLEMENTATION = RESULTS.parent/'gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10/run.py'
spec = importlib.util.spec_from_file_location('paired_no_agt_pot_run', IMPLEMENTATION)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

if __name__ == '__main__':
    raise SystemExit(study.main(RESULTS))
