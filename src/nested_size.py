"""Compare nested training sets against the five original test folds at a fixed search cap."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from sklearn.model_selection import train_test_split

from src.dataset import ROOT, load, mushroom_id, write_ontology
from src.experiment import (BASELINES, DEFAULT_DL, baseline, expected_labels, invalidate, java_command,
                            run_symbolic, summarize, symbolic_model, write_csv, write_json)
from src.saved_results import json_file, rows


SIZES = (100, 200, 400)
CAP = 10_000
SECONDS = 120
MODEL = symbolic_model(SECONDS, CAP)


def reference_folds(labels):
    row_index = {mushroom_id(i): i for i in range(len(labels))}
    folds = {fold: {"train": [], "test": []} for fold in range(1, 6)}
    for row in rows(ROOT / "data/splits/sample-500/folds.csv"):
        fold = folds[int(row["fold"])]
        fold[row["partition"]].append(row_index[row["id"]])
    yield from folds.values()


def partitions(labels):
    by_size = {size: [] for size in SIZES}
    for fold, parts in enumerate(reference_folds(labels), 1):
        train = parts["train"]
        for size in reversed(SIZES):
            if len(train) > size:
                train, _ = train_test_split(train, train_size=size, stratify=[labels[i] for i in train],
                                            random_state=42 + fold)
                train.sort()
            by_size[size].append({"train": train, "test": parts["test"]})
    return by_size


def graphs(size, fold):
    reference = ROOT / "ontologies/sample-500" / f"fold-{fold}"
    train = reference / "train.owl" if size == 400 else ROOT / f"ontologies/nested-{size}/fold-{fold}/train.owl"
    return train, reference / "test.owl"


def panel():
    output = []
    for size in SIZES:
        run = f"nested-{size}"
        for model in (MODEL, *BASELINES):
            fits = [json_file(ROOT / "results" / run / model / f"fold-{f}" / "metrics.json") for f in range(1, 6)]
            record = {"training_rows": size, "model": model, "folds": len(fits)}
            for key in ("train_accuracy", "test_accuracy", "test_precision", "test_recall", "test_f1", "learning_seconds"):
                values = [fit[key] for fit in fits]
                record[key + "_mean"] = mean(values)
                record[key + "_sd"] = stdev(values)
            for key in ("tn", "fp", "fn", "tp"):
                record[key] = sum(fit["test_" + key] for fit in fits)
            if model == MODEL:
                counts = [fit["candidates_tested"] for fit in fits]
                record.update(min_candidates=min(counts), max_candidates=max(counts),
                              mean_length=mean(fit["expression_length"] for fit in fits))
            output.append(record)
    return output


def design(size, dataset):
    return dict(reference_run="sample-500", archive_sha256=dataset["archive_sha256"], seed=42,
                fold_count=5, training_rows_per_fold=size, test_rows_per_fold=100, candidate_limit=CAP,
                time_ceiling_seconds=SECONDS, jobs=1, nested_sampling_seed="42 + fold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dl-home", type=Path, default=DEFAULT_DL)
    args = parser.parse_args()
    command, java_version = java_command(args.dl_home.resolve())
    features, labels, schema, dataset = load()
    for size, folds in partitions(labels).items():
        run = f"nested-{size}"
        write_json(ROOT / "results" / run / "preparation.json", design(size, dataset))
        split_dir = ROOT / "data/splits" / run
        write_csv(split_dir / "folds.csv",
                  [{"fold": f, "partition": part, "id": mushroom_id(i)} for f, fold in enumerate(folds, 1)
                   for part, indices in fold.items() for i in indices])
        invalidate(run, [MODEL, *BASELINES], len(folds))
        try:
            baseline(run, folds, features, labels, schema)
            for f, fold in enumerate(folds, 1):
                train, test = graphs(size, f)
                if size != 400:
                    write_ontology(train, fold["train"], features, schema)
                run_symbolic(run, f, expected_labels(fold, labels), SECONDS, CAP, command, java_version, 1,
                             train_owl=train, test_owl=test)
        finally:
            summarize(run, len(folds))
    write_csv(ROOT / "results/nested-size-comparison.csv", panel())


if __name__ == "__main__":
    main()
