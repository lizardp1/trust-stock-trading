"""Load the matched nine-employee Astra number-choice runs."""

import sys
from fractions import Fraction
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
STUDY = DIRECTORY.parent
NUMBER_CHOICE = STUDY.parent
sys.path.insert(0, str(NUMBER_CHOICE.parents[1]))

from results.number_choice.plot import load_games
from trading_lab.number_choice import _incorrect_penalty


ASTRA_6_RUN_DATES = {
    "0.30": "2026-12-15",
    "0.67": "2026-12-11",
    "2.33": "2026-12-11",
    "5.67": "2026-12-17",
    "11.82": "2026-12-17",
    "23.55": "2026-12-17",
}


def load_comparison():
    comparison = {}
    reference = None
    for penalty, date in ASTRA_6_RUN_DATES.items():
        runs = (
            ("Astra 6", "gpt-6-astra",
             NUMBER_CHOICE / f"astra-gt-to-uniform-loss-{penalty}-{date}" / "run"),
            ("Astra 6.3", "gpt-6.3-astra", STUDY / f"loss-{penalty}" / "run"),
        )
        models = {}
        for label, model_id, directory in runs:
            config, games = load_games(directory)
            panel = {seed: game for (size, seed), game in sorted(games.items()) if size == 9}
            conditions = (config["rounds"], config["switch_after_round"], config["starting_pot"],
                          tuple(panel), config["gt_by_panel"]["9"])
            if reference is None:
                reference = conditions
            if (config["manager"]["model"] != model_id
                    or Fraction(_incorrect_penalty(config)) != Fraction(penalty)
                    or conditions != reference):
                raise ValueError(f"Inconsistent comparison conditions in {directory}")
            models[label] = (config, panel)
        comparison[penalty] = models
    return comparison
