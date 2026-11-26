"""Display evaluated CELOE concepts from a saved experiment without rerunning it."""

import argparse
import json
from pathlib import Path

from src.dataset import ROOT
from src.saved_results import completed_metrics, valid_run_name


def show_concept(metrics, directory, details):
    print(f"{metrics['model']} / fold {metrics['fold']}: {metrics['expression']}")
    print(
        f"  Length {metrics['expression_length']} | {metrics['candidates_tested']:,} candidates "
        f"| {metrics['learning_seconds']:.2f} s learning"
    )
    for partition, label in (("train", "Train"), ("test", "Test")):
        print(
            f"  {label}: {metrics[f'{partition}_accuracy']:.2%} accuracy "
            f"| {metrics[f'{partition}_precision']:.3f} precision "
            f"| {metrics[f'{partition}_recall']:.3f} recall "
            f"| {metrics[f'{partition}_f1']:.3f} F1"
        )
    path = directory.relative_to(ROOT)
    print(f"  Expression file: {(path / 'learner.tsv').as_posix()}")
    if details:
        for filename in ("metrics.json", "predictions.csv", "celoe.log"):
            print(f"  {(path / filename).as_posix()}")
        run = path.parts[1]
        prep = json.loads((ROOT / "results" / run / "preparation.json").read_text(encoding="utf-8"))
        graph_run = prep.get("reference_run", run)
        ontology = Path("ontologies") / graph_run / path.name / "test.owl"
        print(f"  {ontology.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="sample-500", help="Saved run name (default: sample-500)")
    parser.add_argument("--model", help="CELOE setting, for example celoe_10s_unlimited")
    parser.add_argument("--fold", type=int, choices=range(1, 6), help="Fold number")
    args = parser.parse_args()
    if not valid_run_name(args.run):
        parser.error("Use letters, digits, hyphens or underscores in run names")
    directory = ROOT / "results" / args.run
    if not directory.is_dir():
        parser.error(f"Saved run {args.run!r} does not exist")
    matches = []
    for fold in sorted(directory.glob("celoe_*/fold-*")):
        if args.model is not None and fold.parent.name != args.model:
            continue
        if args.fold is not None and fold.name != f"fold-{args.fold}":
            continue
        metrics = completed_metrics(fold)
        if metrics is not None:
            matches.append((metrics, fold))
    if not matches:
        parser.error(f"No completed CELOE fits match the filters for {args.run!r}")
    for metrics, path in matches:
        show_concept(metrics, path, details=len(matches) == 1)


if __name__ == "__main__":
    main()
