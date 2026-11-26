"""Fit a positive disjunction over one categorical feature in each reference training fold."""

from collections import Counter
from statistics import mean, stdev
from time import perf_counter

from src.dataset import ROOT, class_name, load, mushroom_id
from src.experiment import expected_labels, score, write_csv
from src.nested_size import reference_folds


def select_feature(train_features, train_labels, schema):
    candidates = []
    for column, categories in enumerate(schema.values()):
        counts = Counter(
            (row[column], label) for row, label in zip(train_features, train_labels, strict=True)
        )
        accepted = {
            code for code in categories if code != "?" and counts[code, "p"] > counts[code, "e"]
        }
        errors = sum(
            count for (code, label), count in counts.items() if (code in accepted) != (label == "p")
        )
        candidates.append((errors, len(accepted), column, accepted))
    # Among equally accurate features, prefer the shorter rule, then the first feature in the schema.
    _, _, column, accepted = min(candidates, key=lambda entry: entry[:3])
    feature = list(schema)[column]
    names = sorted(class_name(feature, schema[feature][code]) for code in accepted)
    return column, accepted, " or ".join(names) or "owl:Nothing"


def main():
    features, labels, schema, _ = load()
    fits = []
    for fold, parts in enumerate(reference_folds(labels), 1):
        train = parts["train"]
        start = perf_counter()
        column, accepted, expression = select_feature(
            [features[i] for i in train], [labels[i] for i in train], schema
        )
        learn_seconds = perf_counter() - start
        predictions = {
            part: {mushroom_id(i): "p" if features[i][column] in accepted else "e" for i in indices}
            for part, indices in parts.items()
        }
        rule = {
            "feature": list(schema)[column],
            "expression": expression,
            "expression_length": max(1, 2 * len(accepted) - 1),
            "learning_seconds": learn_seconds,
        }
        fit = score("feature-rule", "single_feature", fold, expected_labels(parts, labels), predictions, rule)
        fits.append(fit)
    output = ROOT / "results/feature-rule"
    write_csv(output / "fold_metrics.csv", fits)
    summary = []
    for key, value in fits[0].items():
        if key != "fold" and isinstance(value, (float, int)):
            values = [fit[key] for fit in fits]
            summary.append({"metric": key, "folds": len(fits), "mean": mean(values), "sample_sd": stdev(values)})
    write_csv(output / "summary.csv", summary)
    print(f"Selected features: {[fit['feature'] for fit in fits]}; mean test F1 {mean(fit['test_f1'] for fit in fits):.3f}")


if __name__ == "__main__":
    main()
