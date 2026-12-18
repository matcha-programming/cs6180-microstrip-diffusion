"""Name the overall DeepONet choice from the two frozen screens, and fail unless it is the expected one.

Each screen's choice was frozen by choose.py on validation MSE (choice.json for the first screen,
choice-round5b.json for Round 5b). The overall choice is the screen winner with the lower global
validation masked MSE, the criterion both screens used. Jobs that confirm a configuration with more
seeds depend on this check (sbatch --dependency=afterok), so they never run for a configuration
that the frozen choices do not support. Writes ROOT/choice-overall.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import dump

FILES = {"round5": "choice.json", "round5b": "choice-round5b.json"}


def overall(root):
    winners = []
    for screen, name in FILES.items():
        choice = json.loads((root / name).read_text())
        top = choice["ranking"][0]
        if top["config"] != choice["chosen"]:
            raise SystemExit(f"{name}: the ranking does not start with the chosen configuration")
        winners.append({"screen": screen, "config": top["config"], "parameters": top["parameters"],
                        "validation_masked_mse_global": top["validation_masked_mse_global"],
                        "validation_relative_l2": top["validation_relative_l2"]})
    winners.sort(key=lambda w: (w["validation_masked_mse_global"], w["parameters"]))
    return winners


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expect", required=True, help="The configuration the dependent jobs will train")
    args = parser.parse_args(argv)
    winners = overall(args.root)
    for w in winners:
        print(f"{w['screen']:8s} {w['config']:18s} val MSE {w['validation_masked_mse_global']:.4e}  "
              f"rel {100 * w['validation_relative_l2']:.3f}%")
    chosen = winners[0]["config"]
    output = args.root / "choice-overall.json"
    if not output.exists():
        dump(output, {"chosen": chosen, "criterion": "lowest global validation masked MSE among the frozen screen choices",
                      "screens": winners})
    if chosen != args.expect:
        raise SystemExit(f"Overall choice is {chosen}, not {args.expect}: dependent jobs must not run")
    print("CONFIRMED", chosen)


if __name__ == "__main__":
    main()
