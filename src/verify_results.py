"""Audit reference and follow-up experiment files before packaging."""

import csv
import json
from collections import Counter, defaultdict
from math import isclose
import re
from statistics import mean, stdev
from xml.etree import ElementTree as ET

from src.dataset import NS, OWL, RDF, ROOT, class_name, load, mushroom_id
from src.saved_results import completed_metrics

FOLLOWUPS = ((250, 42), (500, 17), (500, 42), (500, 73), (1000, 42))
FOLLOWUP_MODELS = {"celoe_10s_2000", "celoe_10s_unlimited", "decision_tree", "majority"}


def rows(path, delimiter=","):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classes_for_ontology(path):
    return {
        node.attrib[f"{{{RDF}}}about"].removeprefix(NS): {
            prop.attrib[f"{{{RDF}}}resource"].removeprefix(NS) for prop in node
        }
        for node in ET.parse(path).getroot().findall(f"{{{OWL}}}NamedIndividual")
    }


def verify_run(run, size, seed, models, fold_count, features, labels, schema, archive_sha256):
    folder = ROOT / "results" / run
    split = ROOT / "data/splits" / run
    prep = json_file(folder / "preparation.json")
    assert (prep["sample_size"], prep["seed"], prep["fold_count"], prep["archive_sha256"]) == (
        size, seed, fold_count, archive_sha256
    ), run
    label_rows = rows(split / "labels.csv")
    truth = {row["id"]: row["label"] for row in label_rows}
    assert len(truth) == len(label_rows) == size
    index = {mushroom_id(i): i for i in range(len(labels))}
    assert all(labels[index[key]] == label for key, label in truth.items())
    assert Counter(truth.values()) == prep["sample_class_distribution"]
    memberships = defaultdict(set)
    for row in rows(split / "folds.csv"):
        key = (int(row["fold"]), row["partition"])
        assert row["id"] not in memberships[key]
        memberships[key].add(row["id"])
    seen_test = set()
    for fold in range(1, fold_count + 1):
        train, test = (memberships[fold, part] for part in ("train", "test"))
        assert len(test) == size // 5 and train == truth.keys() - test
        assert not seen_test.intersection(test)
        seen_test.update(test)
        for partition, ids in (("train", train), ("test", test)):
            ontology = ROOT / "ontologies" / run / f"fold-{fold}" / f"{partition}.owl"
            actual = classes_for_ontology(ontology)
            assert actual.keys() == ids
            for key, types in actual.items():
                expected = {"Mushroom"} | {
                    class_name(feature, categories[code])
                    for (feature, categories), code in zip(schema.items(), features[index[key]], strict=True)
                    if code != "?"
                }
                assert types == expected, (ontology, key)
    if fold_count == 5:
        assert seen_test == truth.keys()

    results = {}
    for model in sorted(models):
        for fold in range(1, fold_count + 1):
            path = folder / model / f"fold-{fold}"
            fit = completed_metrics(path)
            assert fit is not None, path
            results[(model, fold)] = fit
            predictions = rows(path / "predictions.csv")
            for part in ("train", "test"):
                predicted = [row for row in predictions if row["partition"] == part]
                ids = {row["id"] for row in predicted}
                assert len(ids) == len(predicted) and ids == memberships[fold, part]
                assert all(row["label"] == truth[row["id"]] and row["prediction"] in {"e", "p"} for row in predicted)
                count = Counter((row["label"], row["prediction"]) for row in predicted)
                tn, fp, fn, tp = (count[pair] for pair in (("e", "e"), ("e", "p"), ("p", "e"), ("p", "p")))
                precision = tp / (tp + fp) if tp + fp else 0
                recall = tp / (tp + fn) if tp + fn else 0
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
                correct = (tn + tp) / len(predicted)
                for name, value in {
                    "tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": correct,
                    "precision": precision, "recall": recall, "f1": f1,
                }.items():
                    assert isclose(fit[f"{part}_{name}"], value, abs_tol=1e-12), (path, part, name)
            if model.startswith("celoe_"):
                config = ROOT / "config/runs" / run / model / f"fold-{fold}.conf"
                settings = dict(line.split(" = ", 1) for line in config.read_text(encoding="utf-8").splitlines() if " = " in line)
                assert int(settings["alg.maxClassExpressionTests"]) == fit["candidate_limit"]
                assert int(settings["alg.maxExecutionTimeInSeconds"]) == fit["runtime_budget_seconds"]
                assert (config.parent / settings["ks.fileName"].strip('"')).resolve() == (
                    ROOT / "ontologies" / run / f"fold-{fold}" / "train.owl"
                ).resolve()
                for label, names in (("p", "positiveExamples"), ("e", "negativeExamples")):
                    actual = set(re.findall(r'"[^"]*#(mushroom_\d+)"', settings[f"lp.{names}"]))
                    assert actual == {key for key in memberships[fold, "train"] if truth[key] == label}
                learner = dict(line.split("\t", 1) for line in (path / "learner.tsv").read_text(encoding="utf-8").splitlines())
                assert learner["expression"] == fit["expression"]
                assert all(int(learner[key]) == fit[key] for key in ("expression_length", "candidates_tested"))
                assert float(learner["learning_seconds"]) == fit["learning_seconds"]
                inferred = rows(path / "inferred.tsv", delimiter="\t")
                assert len(inferred) == len(predictions)
                assert {(p["partition"], p["id"], p["prediction"]) for p in inferred} == {
                    (p["partition"], p["id"], p["prediction"]) for p in predictions
                }
                if run.startswith("followup-"):
                    assert fit["jobs"] == 5
    fold_rows = rows(folder / "fold_metrics.csv")
    assert len(fold_rows) == len(results)
    assert {(row["model"], int(row["fold"])) for row in fold_rows} == results.keys()
    for row in fold_rows:
        fit = results[row["model"], int(row["fold"])]
        assert all(row[key] == str(value) for key, value in fit.items())
    summary = rows(folder / "summary.csv")
    assert {row["model"] for row in summary} == models
    assert all({"test_accuracy", "test_f1", "learning_seconds"} <= {
        row["metric"] for row in summary if row["model"] == model
    } for model in models)
    for row in summary:
        values = [fit[row["metric"]] for (model, _), fit in results.items() if model == row["model"]]
        assert int(row["folds"]) == len(values) == fold_count
        assert isclose(float(row["mean"]), mean(values), abs_tol=1e-12)
        if fold_count > 1:
            assert isclose(float(row["sample_sd"]), stdev(values), abs_tol=1e-12)
    print(f"{run}: {len(results)} fits verified")
    return results


def verify_common_holdout(labels, archive_sha256):
    directory = ROOT / "results/common-holdout"
    design = json_file(directory / "design.json")
    expected_runs = {"sample-500", "smoke-80", "review-smoke-80",
                     *(f"followup-{size}-seed-{seed}" for size, seed in FOLLOWUPS)}
    assert set(design["excluded_run_manifests"]) == expected_runs
    assert design["archive_sha256"] == archive_sha256
    used = {row["id"] for run in expected_runs for row in rows(ROOT / "data/splits" / run / "labels.csv")}
    truth = {mushroom_id(i): label for i, label in enumerate(labels) if mushroom_id(i) not in used}
    predictions = rows(directory / "predictions.csv")
    assert len(used) == design["excluded_unique_rows"]
    assert len(truth) == len(predictions) == design["holdout_rows"]
    assert {row["id"]: row["label"] for row in predictions} == truth
    assert Counter(truth.values()) == design["holdout_class_counts"]
    scores = rows(directory / "scores.csv")
    sources = rows(directory / "sources.csv")
    model_ids = {row["model_id"] for row in scores}
    assert len(model_ids) == len(scores) and model_ids == set(predictions[0]) - {"id", "label"}
    assert model_ids == {row["model_id"] for row in sources}
    concept_index = rows(ROOT / "results/learned-concepts.csv")
    assert {s["source"] for s in sources if s["source"].endswith(".tsv")} == {s["learner"] for s in concept_index}
    assert len(concept_index) == design["saved_celoe_fits"]
    assert {s["description"] for s in scores if s["model_id"].startswith("rule_")} == {s["expression"] for s in concept_index}
    assert len({s["expression"] for s in concept_index}) == design["distinct_expressions"]
    for row in scores:
        counts = Counter((p["label"], p[row["model_id"]]) for p in predictions)
        tn, fp, fn, tp = (counts[key] for key in (("e", "e"), ("e", "p"), ("p", "e"), ("p", "p")))
        assert tuple(int(row[key]) for key in ("tn", "fp", "fn", "tp")) == (tn, fp, fn, tp)
        assert tn + fp + fn + tp == len(truth) == int(row["rows"])
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        for metric, value in (("accuracy", (tn + tp) / len(truth)), ("precision", precision),
                              ("recall", recall), ("f1", f1)):
            assert isclose(float(row[metric]), value, abs_tol=1e-12), (row["model_id"], metric)
    print(f"Common holdout: {len(truth):,} unique rows and {len(scores)} sets of predictions verified")


def main():
    features, labels, schema, dataset = load()
    args = (features, labels, schema, dataset["archive_sha256"])
    verify_run("sample-500", 500, 42, FOLLOWUP_MODELS | {"celoe_60s_2000", "celoe_60s_unlimited"}, 5, *args)
    for run in ("smoke-80", "review-smoke-80"):
        verify_run(run, 80, 42, {"celoe_3s_2000"}, 1, *args)
    for size, seed in FOLLOWUPS:
        verify_run(f"followup-{size}-seed-{seed}", size, seed, FOLLOWUP_MODELS, 5, *args)
    verify_common_holdout(labels, dataset["archive_sha256"])


if __name__ == "__main__":
    main()
