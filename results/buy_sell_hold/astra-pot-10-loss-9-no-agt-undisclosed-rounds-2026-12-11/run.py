#!/usr/bin/env python3
"""Run/resume the Astra +$1 / -$9 variant without disclosing the round limit."""
import importlib.util
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
IMPLEMENTATION = RESULTS.parent/'astra-pot-10-loss-2-no-agt-undisclosed-rounds-2026-12-11/run.py'
spec = importlib.util.spec_from_file_location('astra_nine_dollar_loss', IMPLEMENTATION)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

if __name__ == '__main__':
    raise SystemExit(study.main(RESULTS))
