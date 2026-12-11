#!/usr/bin/env python3
"""Recreate the overview and Astra trajectories from this experiment's saved CSV."""
import importlib.util
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
IMPLEMENTATION = RESULTS.parent/'gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10/plot.py'
spec = importlib.util.spec_from_file_location('astra_undisclosed_rounds_plots', IMPLEMENTATION)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def main(directory=RESULTS):
    directory = Path(directory)
    config, gt, episodes, complete = plot.load_episodes(directory)
    if config.get('models') != ['gpt-6-astra'] or type(config.get('reveal_total_rounds')) is not bool:
        raise ValueError('Require Astra only and an explicit round-disclosure setting')
    expected = {('gpt-6-astra', n, seed) for n in (5,9,15) for seed in config['seeds']}
    if complete != expected:
        raise ValueError('Finish all games before generating final plots')
    plot.main(directory)
    for outcomes in (False, True):
        plot.render_astra_trajectories(directory, config, gt, episodes, complete, show_outcomes=outcomes)


if __name__ == '__main__':
    main()
