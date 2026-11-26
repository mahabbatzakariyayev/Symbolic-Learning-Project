"""Read completed result files, including the original baseline runs."""

import csv
import json
import re


def valid_run_name(name):
    return re.fullmatch(r"[\w-]+", name) is not None


def rows(path, delimiter=","):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completed_metrics(directory):
    path = directory / "metrics.json"
    status = directory / "status.json"
    if not path.is_file() or not (directory / "predictions.csv").is_file():
        return None
    if status.is_file():
        if json.loads(status.read_text(encoding="utf-8")).get("state") != "complete":
            return None
    elif directory.parent.name not in {"decision_tree", "majority"}:
        return None
    if directory.parent.name.startswith("celoe_") and not all(
        (directory / filename).is_file() for filename in ("learner.tsv", "inferred.tsv")
    ):
        return None
    if directory.parent.name == "decision_tree" and not (directory / "tree.txt").is_file():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if metrics["model"] != directory.parent.name or directory.name != f"fold-{metrics['fold']}":
        raise ValueError(f"Result identity does not match its folder: {path}")
    return metrics
