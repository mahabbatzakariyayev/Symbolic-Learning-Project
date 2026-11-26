"""Export comparison and concept indexes from the documented result files."""

from collections import defaultdict
import csv

from src.verify_results import FOLLOWUPS, ROOT, rows


def export(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    result_dir = ROOT / "results"
    runs = [("sample-500", 500, 42)]
    runs.extend((f"followup-{size}-seed-{seed}", size, seed) for size, seed in FOLLOWUPS)
    comparisons, concepts = [], []
    for run, size, seed in runs:
        summary = rows(result_dir / run / "summary.csv")
        fold_rows = rows(result_dir / run / "fold_metrics.csv")
        counts = defaultdict(list)
        for fit in fold_rows:
            model = fit["model"]
            counts[model].append(fit)
            if model.startswith("celoe_"):
                fold = fit["fold"]
                directory = f"results/{run}/{model}/fold-{fold}"
                concepts.append({
                    "run": run, "sample_size": size, "seed": seed, "model": model, "fold": fold,
                    **{key: fit[key] for key in (
                        "expression", "expression_length", "candidates_tested", "learning_seconds",
                        "train_accuracy", "train_f1", "test_accuracy", "test_precision", "test_recall",
                        "test_f1", "test_tn", "test_fp", "test_fn", "test_tp",
                    )},
                    "learner": f"{directory}/learner.tsv",
                    "metrics": f"{directory}/metrics.json",
                    "predictions": f"{directory}/predictions.csv",
                    "test_ontology": f"ontologies/{run}/fold-{fold}/test.owl",
                })
        by_metric = {(row["model"], row["metric"]): row for row in summary}
        for model, fits in sorted(counts.items()):
            assert len(fits) == 5
            record = {"run": run, "sample_size": size, "seed": seed, "model": model, "folds": len(fits)}
            for name in ("train_accuracy", "train_f1", "test_accuracy", "test_precision",
                         "test_recall", "test_f1", "learning_seconds", "expression_length", "candidates_tested"):
                metric = by_metric.get((model, name), {})
                record[f"{name}_mean"] = metric.get("mean", "")
                record[f"{name}_sd"] = metric.get("sample_sd", "")
            for cell in ("test_tn", "test_fp", "test_fn", "test_tp"):
                record[f"pooled_{cell}"] = sum(int(fit[cell]) for fit in fits)
            comparisons.append(record)
    assert len(comparisons) == 26 and len(concepts) == 70
    export(result_dir / "experiment-comparison.csv", comparisons)
    export(result_dir / "learned-concepts.csv", concepts)
    print(f"Exported {len(comparisons)} model comparisons and {len(concepts)} learned concepts.")


if __name__ == "__main__":
    main()
