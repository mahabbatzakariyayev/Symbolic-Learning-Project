"""Fit a positive disjunction over one categorical feature in each reference training fold."""

from collections import Counter
from statistics import mean, stdev
from time import perf_counter

from src.dataset import ROOT, class_name, load, mushroom_id
from src.experiment import expected_labels, score, write_csv
from src.nested_size import reference_folds


def select_feature(train_features, train_labels, schema):
    candidates = []
    for column, (feature, categories) in enumerate(schema.items()):
        counts = Counter((row[column], label) for row, label in zip(train_features, train_labels, strict=True))
        accepted = {code for code in categories if code != "?" and counts[code, "p"] > counts[code, "e"]}
        errors = sum(n for (code, label), n in counts.items() if (code in accepted) != (label == "p"))
        candidates.append((errors, len(accepted), column, accepted))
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
        column, accepted, expression = select_feature([features[i] for i in train], [labels[i] for i in train], schema)
        learn_seconds = perf_counter() - start
        predictions = {part: {mushroom_id(i): "p" if features[i][column] in accepted else "e" for i in idx}
                       for part, idx in parts.items()}
        fit = score("feature-rule", "single_feature", fold, expected_labels(parts, labels), predictions,
                    dict(feature=list(schema)[column], expression=expression,
                         expression_length=max(1, 2*len(accepted)-1), learning_seconds=learn_seconds))
        fits.append(fit)
    output = ROOT / "results/feature-rule"
    write_csv(output / "fold_metrics.csv", fits)
    write_csv(output / "summary.csv", [
        {"metric": key, "folds": len(fits), "mean": mean(fit[key] for fit in fits),
         "sample_sd": stdev(fit[key] for fit in fits)}
        for key in fits[0] if key != "fold" and isinstance(fits[0][key], (float, int))
    ])
    print(f"Selected features: {[fit['feature'] for fit in fits]}; mean test F1 {mean(fit['test_f1'] for fit in fits):.3f}")


if __name__ == "__main__":
    main()
