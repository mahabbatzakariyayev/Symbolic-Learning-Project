"""Evaluate published concepts on rows outside all eight documented sample manifests."""

import ast
from collections import Counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

from src.dataset import ROOT, class_name, load, mushroom_id
from src.experiment import SEED, category_records, render_tree, write_csv, write_json
from src.verify_results import FOLLOWUPS, rows


# Matched comparisons for the two rules discussed in the original report.
TREE_FOLDS = (("sample-500", 5), ("followup-500-seed-73", 1))


def coverage(node, memberships):
    """Evaluate named classes and positive Boolean operators on this unary ontology."""
    if isinstance(node, ast.Name) and node.id in memberships:
        return memberships[node.id]
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        operands = [coverage(child, memberships) for child in node.values]
        return set.intersection(*operands) if isinstance(node.op, ast.And) else set.union(*operands)
    raise ValueError(f"Unsupported expression or unknown class: {ast.dump(node)}")


def check_replay(original, positive_ids):
    for row in original:
        predicted = "p" if row["id"] in positive_ids else "e"
        if predicted != row["prediction"]:
            raise ValueError(f"Replay disagreed with saved prediction for {row['id']}")


def main():
    features, labels, schema, dataset = load()
    if dataset["duplicate_groups"]:
        raise ValueError("Holdout membership needs group-level exclusion for duplicate predictors.")
    ids = [mushroom_id(i) for i in range(len(labels))]
    index = {key: i for i, key in enumerate(ids)}
    runs = ["sample-500", "smoke-80", "review-smoke-80",
            *(f"followup-{size}-seed-{seed}" for size, seed in FOLLOWUPS)]
    excluded = {row["id"] for run in runs for row in rows(ROOT / "data/splits" / run / "labels.csv")}
    if excluded - index.keys():
        raise ValueError("A documented split contains an unknown row ID.")
    holdout = [key for key in ids if key not in excluded]
    if not holdout:
        raise ValueError("No unused individuals remain.")

    memberships = {"Mushroom": set(ids)}
    for column, (feature, categories) in enumerate(schema.items()):
        codes = {code: set() for code in categories if code != "?"}
        for key, record in zip(ids, features, strict=True):
            if record[column] != "?":
                codes[record[column]].add(key)
        memberships.update({class_name(feature, categories[code]): group for code, group in codes.items()})

    scores, sources = [], []
    positive_sets, expressions = {}, {}
    concept_index = rows(ROOT / "results/learned-concepts.csv")
    for fit in concept_index:
        learner = dict(line.split("\t", 1) for line in (ROOT / fit["learner"]).read_text(encoding="utf-8").splitlines())
        expression = learner["expression"]
        if expression != fit["expression"]:
            raise ValueError(f"Concept index disagrees with {fit['learner']}")
        if expression not in expressions:
            rule = f"rule_{len(expressions) + 1:02d}"
            expressions[expression] = rule
            positive_sets[rule] = coverage(ast.parse(expression, mode="eval").body, memberships)
        rule = expressions[expression]
        original = rows((ROOT / fit["learner"]).with_name("inferred.tsv"), delimiter="\t")
        check_replay(original, positive_sets[rule])
        sources.append({"model_id": rule, "run": fit["run"], "fold": fit["fold"],
                        "source": fit["learner"], "replayed_predictions": len(original)})

    descriptions = {rule: expression for expression, rule in expressions.items()}
    for run, fold in TREE_FOLDS:
        path = ROOT / "results" / run / "decision_tree" / f"fold-{fold}"
        original = rows(path / "predictions.csv")
        train = [index[row["id"]] for row in original if row["partition"] == "train"]
        vectorizer = DictVectorizer()
        train_x = vectorizer.fit_transform(category_records(features, schema, train))
        tree = DecisionTreeClassifier(random_state=SEED).fit(train_x, [labels[i] for i in train])
        if render_tree(tree, vectorizer, schema) != (path / "tree.txt").read_text(encoding="utf-8"):
            raise ValueError(f"Reconstructed tree differs from saved tree in {path}")
        all_x = vectorizer.transform(category_records(features, schema, range(len(ids))))
        model = f"tree_{run}_fold{fold}"
        positive_sets[model] = {key for key, value in zip(ids, tree.predict(all_x), strict=True) if value == "p"}
        check_replay(original, positive_sets[model])
        descriptions[model] = f"Decision tree from {run}, fold {fold}"
        sources.append({"model_id": model, "run": run, "fold": fold,
                        "source": (path / "tree.txt").relative_to(ROOT).as_posix(), "replayed_predictions": len(original)})

    predictions = [{"id": key, "label": labels[index[key]],
                    **{model: "p" if key in positives else "e" for model, positives in positive_sets.items()}}
                   for key in holdout]
    for model, description in descriptions.items():
        counts = Counter((row["label"], row[model]) for row in predictions)
        tn, fp, fn, tp = (counts[pair] for pair in (("e", "e"), ("e", "p"), ("p", "e"), ("p", "p")))
        scores.append({"model_id": model, "description": description, "rows": len(holdout),
                       "tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": (tp + tn) / len(holdout),
                       "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0,
                       "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0})
    output = ROOT / "results/common-holdout"
    write_csv(output / "scores.csv", scores)
    write_csv(output / "sources.csv", sources)
    write_csv(output / "predictions.csv", predictions)
    design = {"archive_sha256": dataset["archive_sha256"], "excluded_run_manifests": runs,
              "excluded_unique_rows": len(excluded), "holdout_rows": len(holdout),
              "holdout_class_counts": dict(Counter(row["label"] for row in predictions)),
              "saved_celoe_fits": len(concept_index), "distinct_expressions": len(expressions),
              "matched_tree_fits": len(TREE_FOLDS)}
    write_json(output / "design.json", design)
    print(f"{len(holdout):,} unused rows, {len(expressions)} distinct rules, {len(TREE_FOLDS)} matched trees.")


if __name__ == "__main__":
    main()
