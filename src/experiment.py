"""Prepare common folds, run models, and write reproducible results."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from string import Template
from time import perf_counter

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from src.dataset import NS, ROOT, load, mushroom_id, write_ontology
from src.saved_results import completed_metrics, valid_run_name

RELEASE = "1.5.0"
DEFAULT_DL = ROOT / ".tools" / f"dllearner-{RELEASE}"
MATRIX = ((10, 2_000), (10, 0), (60, 2_000), (60, 0))
SEED = 42
BASELINES = ("decision_tree", "majority")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_folds(features, labels, size, smoke, seed):
    indices = np.arange(len(labels))
    labels = np.asarray(labels)
    if size == len(indices) - 1:
        # sklearn's stratified split requires both classes in the unused partition.
        # Omitting one row of the larger class most closely preserves the class ratio.
        majority = Counter(labels).most_common(1)[0][0]
        omitted = np.random.default_rng(seed).choice(indices[labels == majority])
        indices = indices[indices != omitted]
    elif size < len(indices):
        indices, _ = train_test_split(indices, train_size=size, random_state=seed, stratify=labels)
        indices.sort()
    groups = np.array(["".join(features[i]) for i in indices])
    n_splits = 5
    has_duplicates = len(set(groups)) != len(groups)
    if has_duplicates:
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = []
    for train, test in splitter.split(indices, labels[indices], groups if has_duplicates else None):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Duplicate predictors cross a fold boundary")
        train, test = indices[train].tolist(), indices[test].tolist()
        if any(len(set(labels[part])) < 2 for part in (train, test)):
            raise ValueError("Each partition requires both target classes")
        folds.append({"train": train, "test": test})
        if smoke:
            break
    return indices.tolist(), folds


def prepare(run, features, labels, schema, summary, size, smoke, seed):
    start = perf_counter()
    ids, folds = make_folds(features, labels, size, smoke, seed)
    split_dir = ROOT / "data/splits" / run
    ontology_dir = ROOT / "ontologies" / run
    directory = ROOT / "results" / run
    preparation = directory / "preparation.json"
    label_rows = [{"id": mushroom_id(i), "label": labels[i]} for i in ids]
    fold_rows = [
        {"fold": fold, "partition": partition, "id": mushroom_id(i)}
        for fold, parts in enumerate(folds, 1) for partition, indices in parts.items() for i in indices
    ]
    identity = {
        "seed": seed, "sample_size": size, "fold_count": len(folds), "smoke": smoke,
        "archive_sha256": summary["archive_sha256"],
    }
    if preparation.exists():
        prior = json.loads(preparation.read_text(encoding="utf-8"))
        mismatch = any(prior.get(key) != value for key, value in identity.items())
        for filename, expected in (("labels.csv", label_rows), ("folds.csv", fold_rows)):
            path = split_dir / filename
            if not path.is_file():
                mismatch = True
                continue
            with path.open(encoding="utf-8", newline="") as stream:
                actual = list(csv.DictReader(stream))
            if actual != [{key: str(value) for key, value in row.items()} for row in expected]:
                mismatch = True
        if mismatch:
            raise ValueError(f"Run {run!r} uses a different dataset, seed, or split. Choose a fresh --run name.")
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Run {run!r} has results without preparation metadata. Choose a fresh --run name.")

    write_json(ROOT / "data/dataset_summary.json", summary)
    write_csv(split_dir / "labels.csv", label_rows)
    write_csv(split_dir / "folds.csv", fold_rows)
    for fold, parts in enumerate(folds, 1):
        for partition, indices in parts.items():
            write_ontology(ontology_dir / f"fold-{fold}" / f"{partition}.owl", indices, features, schema)
    write_json(preparation, {
        **identity,
        "sample_class_distribution": Counter(labels[i] for i in ids),
        "preparation_seconds": perf_counter() - start,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    })
    return folds


def score(run, model, fold, expected, predictions, information):
    directory = ROOT / "results" / run / model / f"fold-{fold}"
    rows = []
    result = {"model": model, "fold": fold, **information}
    for partition, labels in expected.items():
        predicted = predictions[partition]
        if labels.keys() != predicted.keys() or set(predicted.values()) - {"e", "p"}:
            raise ValueError(f"Incomplete or invalid predictions for {model}, fold {fold}, {partition}")
        truth = list(labels.values())
        values = [predicted[i] for i in labels]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, values, average="binary", pos_label="p", zero_division=0,
        )
        tn, fp, fn, tp = confusion_matrix(truth, values, labels=["e", "p"]).ravel().tolist()
        for name, value in {
            "accuracy": accuracy_score(truth, values), "precision": precision, "recall": recall,
            "f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        }.items():
            result[f"{partition}_{name}"] = value
        rows.extend({"partition": partition, "id": i, "label": labels[i], "prediction": predicted[i]} for i in labels)
    write_csv(directory / "predictions.csv", rows)
    write_json(directory / "metrics.json", result)
    return result


def expected_labels(parts, labels):
    return {partition: {mushroom_id(i): labels[i] for i in indices} for partition, indices in parts.items()}


def baseline(run, folds, features, labels, schema):
    for fold, parts in enumerate(folds, 1):
        expected = expected_labels(parts, labels)
        for model, estimator in (
            ("decision_tree", DecisionTreeClassifier(random_state=SEED)),
            ("majority", DummyClassifier(strategy="most_frequent")),
        ):
            status = ROOT / "results" / run / model / f"fold-{fold}" / "status.json"
            write_json(status, {"state": "running"})
            try:
                fit_baseline(run, fold, model, estimator, expected, parts, features, schema)
            except Exception as error:
                write_json(status, {"state": "failed", "error": str(error)})
                raise
            write_json(status, {"state": "complete"})


def fit_baseline(run, fold, model, estimator, expected, parts, features, schema):
    start = perf_counter()
    vectorizer = DictVectorizer()
    encoded = {partition: category_records(features, schema, indices) for partition, indices in parts.items()}
    train_x = vectorizer.fit_transform(encoded["train"])
    test_x = vectorizer.transform(encoded["test"])
    initialization = perf_counter() - start
    start = perf_counter()
    estimator.fit(train_x, list(expected["train"].values()))
    learning = perf_counter() - start
    start = perf_counter()
    predictions = {
        partition: dict(zip(expected[partition], estimator.predict(matrix).tolist()))
        for partition, matrix in (("train", train_x), ("test", test_x))
    }
    metrics = {
        "initialization_seconds": initialization,
        "learning_seconds": learning,
        "evaluation_seconds": perf_counter() - start,
    }
    if model == "decision_tree":
        metrics.update(tree_depth=int(estimator.get_depth()), tree_leaves=int(estimator.get_n_leaves()))
    score(run, model, fold, expected, predictions, metrics)
    if model == "decision_tree":
        path = ROOT / "results" / run / model / f"fold-{fold}" / "tree.txt"
        path.write_text(render_tree(estimator, vectorizer, schema), encoding="utf-8")


def category_records(features, schema, indices):
    return [
        {feature: code for feature, code in zip(schema, features[i]) if code != "?"}
        for i in indices
    ]


def render_tree(estimator, vectorizer, schema):
    feature_names = [
        f"{feature}={schema[feature][code]}"
        for feature, code in (name.split("=", 1) for name in vectorizer.get_feature_names_out())
    ]
    return export_text(estimator, feature_names=feature_names, max_depth=estimator.get_depth())


def java_command(home, driver="RunCeloe"):
    binaries = {name: shutil.which(name) for name in ("java", "javac")}
    if not all(binaries.values()):
        raise RuntimeError("Both java and javac must be on PATH")
    if not list((home / "lib").glob("interfaces-1.5.0.jar")):
        raise RuntimeError(f"Extract DL-Learner {RELEASE} and use --dl-home to point to it: {home}")
    classes = ROOT / ".tools/classes"
    classes.mkdir(parents=True, exist_ok=True)
    libraries = str(home / "lib" / "*")
    subprocess.run([binaries["javac"], "-cp", libraries, "-d", str(classes), str(ROOT / "src" / f"{driver}.java")], check=True)
    java_properties = subprocess.check_output(
        [binaries["java"], "-XshowSettings:properties", "-version"], stderr=subprocess.STDOUT, text=True,
    ).splitlines()
    java_home = next(line.partition("=")[2].strip() for line in java_properties if line.strip().startswith("java.home ="))
    java = Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java")
    version = next(line for line in java_properties if 'version "' in line)
    command = [
        str(java), "--add-opens=java.base/java.lang=ALL-UNNAMED",
        "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED", "-Xmx768m", "-cp",
        os.pathsep.join((str(classes), str(home / "etc"), libraries)), driver,
    ]
    return command, version


def symbolic_model(seconds, limit):
    return f"celoe_{seconds}s_{limit if limit else 'unlimited'}"


def run_symbolic(run, fold, expected, seconds, limit, command, java_version, jobs, *, train_owl=None, test_owl=None):
    model = symbolic_model(seconds, limit)
    destination = ROOT / "results" / run / model / f"fold-{fold}"
    config = ROOT / "config/runs" / run / model / f"fold-{fold}.conf"
    ontology = ROOT / "ontologies" / run / f"fold-{fold}"
    train_owl = train_owl or ontology / "train.owl"
    test_owl = test_owl or ontology / "test.owl"
    destination.mkdir(parents=True, exist_ok=True)
    config.parent.mkdir(parents=True, exist_ok=True)
    template = Template((ROOT / "config/celoe.conf.template").read_text(encoding="utf-8"))
    examples = {label: ", ".join(f'"{NS}{i}"' for i, value in expected["train"].items() if value == label) for label in ("p", "e")}
    config.write_text(template.substitute(
        ontology=Path(os.path.relpath(train_owl, config.parent)).as_posix(),
        positive=examples["p"], negative=examples["e"], seconds=seconds, candidate_limit=limit,
    ), encoding="utf-8")
    status = destination / "status.json"
    write_json(status, {"state": "running"})
    start = perf_counter()
    try:
        with (destination / "celoe.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [*command, str(config), str(train_owl), str(test_owl), str(destination)],
                cwd=destination, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=seconds + 120,
            )
        metadata = dict(line.split("\t", 1) for line in (destination / "learner.tsv").read_text(encoding="utf-8").splitlines())
        predictions = {"train": {}, "test": {}}
        with (destination / "inferred.tsv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                partition, key = row["partition"], row["id"]
                if key in predictions[partition]:
                    raise ValueError(f"Duplicate prediction for {key}")
                predictions[partition][key] = row["prediction"]
        result = score(run, model, fold, expected, predictions, {
            "dl_learner": RELEASE, "java": java_version, "runtime_budget_seconds": seconds, "candidate_limit": limit,
            "jobs": jobs,
            "expression": metadata["expression"], "expression_length": int(metadata["expression_length"]),
            "candidates_tested": int(metadata["candidates_tested"]),
            **{key: float(metadata[key]) for key in ("initialization_seconds", "learning_seconds", "evaluation_seconds")},
            "process_seconds": perf_counter() - start,
        })
    except Exception as error:
        write_json(status, {"state": "failed", "error": str(error)})
        raise RuntimeError(f"{model} fold {fold} failed. See {destination / 'celoe.log'}") from error
    write_json(status, {"state": "complete"})
    print(f"{model} fold {fold}: test F1 {result['test_f1']:.3f}", flush=True)


def invalidate(run, models, fold_count):
    directory = ROOT / "results" / run
    for filename in ("fold_metrics.csv", "summary.csv"):
        (directory / filename).unlink(missing_ok=True)
    for model in models:
        for fold in range(1, fold_count + 1):
            path = directory / model / f"fold-{fold}"
            write_json(path / "status.json", {"state": "pending"})
            for filename in ("metrics.json", "predictions.csv", "inferred.tsv", "learner.tsv", "tree.txt"):
                (path / filename).unlink(missing_ok=True)


def summarize(run, fold_count):
    directory = ROOT / "results" / run
    models = {}
    for file in sorted(directory.glob("*/fold-*/metrics.json")):
        result = completed_metrics(file.parent)
        if result is not None:
            models.setdefault(result["model"], []).append(result)
    if not models:
        return
    write_csv(directory / "fold_metrics.csv", [row for rows in models.values() for row in rows])
    aggregate = []
    for model, rows in models.items():
        if {row["fold"] for row in rows} != set(range(1, fold_count + 1)):
            continue
        for key, value in rows[0].items():
            if isinstance(value, (float, int)) and key not in {"fold", "runtime_budget_seconds", "candidate_limit", "jobs"}:
                values = [row[key] for row in rows]
                aggregate.append({
                    "model": model, "metric": key, "folds": len(values), "mean": mean(values),
                    "sample_sd": stdev(values) if len(values) > 1 else "",
                })
    if aggregate:
        write_csv(directory / "summary.csv", aggregate)


def parse_setting(value):
    try:
        seconds, cap = map(int, value.split(":"))
        if 0 < seconds <= 2**31 - 1 and 0 <= cap <= 2**31 - 1:
            return seconds, cap
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use SECONDS:CAP with positive seconds and a nonnegative cap (0 is unlimited)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "baseline", "symbolic", "all"))
    parser.add_argument("--size", type=int, help="Subset size; use 8124 for the full dataset")
    parser.add_argument("--run", help="Output directory name")
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent Java processes")
    parser.add_argument("--seed", type=int, default=SEED, help="Sample and fold seed (default: 42)")
    parser.add_argument("--celoe-setting", type=parse_setting, action="append", metavar="SECONDS:CAP",
                        help="Run this CELOE setting instead of the default matrix. May be repeated.")
    parser.add_argument("--dl-home", type=Path, default=DEFAULT_DL)
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    size = args.size if args.size is not None else (80 if smoke else 500)
    if not 20 <= size <= 8124 or args.jobs < 1:
        parser.error("Use a sample size between 20 and 8124 and at least one job")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("Seed must be an integer from 0 through 4294967295")
    if args.celoe_setting and args.stage not in {"symbolic", "all"}:
        parser.error("--celoe-setting requires the symbolic or all stage")
    run = args.run or (f"smoke-{size}" if smoke else f"sample-{size}")
    if not valid_run_name(run):
        parser.error("Use letters, digits, hyphens or underscores in run names")
    settings = ((3, 2_000),) if smoke else tuple(dict.fromkeys(args.celoe_setting or MATRIX))
    has_baseline = args.stage in {"baseline", "all"}
    has_symbolic = args.stage in {"smoke", "symbolic", "all"}
    selected = list(BASELINES) if has_baseline else []
    if has_symbolic:
        selected.extend(symbolic_model(*setting) for setting in settings)
        command, version = java_command(args.dl_home.resolve())
    features, labels, schema, summary = load()
    try:
        folds = prepare(run, features, labels, schema, summary, size, smoke, args.seed)
    except ValueError as error:
        parser.error(str(error))
    invalidate(run, selected, len(folds))
    try:
        if has_baseline:
            baseline(run, folds, features, labels, schema)
        if has_symbolic:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                pending = [pool.submit(run_symbolic, run, fold, expected_labels(parts, labels), seconds, limit,
                                       command, version, args.jobs)
                           for seconds, limit in settings for fold, parts in enumerate(folds, 1)]
                for future in pending:
                    future.result()
    finally:
        summarize(run, len(folds))


if __name__ == "__main__":
    main()
