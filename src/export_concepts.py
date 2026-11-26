"""Export saved CELOE descriptions as OWL definitions and replay two examples with native HermiT."""

import argparse
import ast
from pathlib import Path
import subprocess
import tempfile

from src.dataset import NS, ROOT, class_name, load
from src.experiment import DEFAULT_DL, java_command, write_csv
from src.nested_size import SIZES, MODEL
from src.saved_results import rows


LEARNED = "https://example.org/symbolic-learning/learned#"
EXAMPLES = (("sample-500", 5), ("followup-500-seed-73", 1))


def functional(node, vocabulary):
    if isinstance(node, ast.Name) and node.id in vocabulary:
        return ":" + node.id
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        operator = "ObjectIntersectionOf" if isinstance(node.op, ast.And) else "ObjectUnionOf"
        return operator + "(" + " ".join(functional(child, vocabulary) for child in node.values) + ")"
    raise ValueError(f"Unsupported concept syntax: {ast.dump(node)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dl-home", type=Path, default=DEFAULT_DL)
    args = parser.parse_args()
    command, _ = java_command(args.dl_home.resolve(), "CheckDefinition")
    _, _, schema, _ = load()
    vocabulary = {"Mushroom"} | {class_name(f, text) for f, codes in schema.items()
                                 for code, text in codes.items() if code != "?"}
    fits = [(r["run"], r["model"], int(r["fold"])) for r in rows(ROOT / "results/learned-concepts.csv")]
    fits.extend((f"nested-{size}", MODEL, fold) for size in SIZES for fold in range(1, 6))
    by_expression, sources = {}, []
    for run, model, fold in fits:
        source = Path("results") / run / model / f"fold-{fold}" / "learner.tsv"
        saved = dict(line.split("\t", 1) for line in (ROOT / source).read_text(encoding="utf-8").splitlines())
        expression = saved["expression"]
        name = by_expression.setdefault(expression, f"Rule{len(by_expression)+1:02d}")
        sources.append(dict(run=run, model=model, fold=fold, owl_class=name, expression=expression, source=source.as_posix()))
    statements = [f"Prefix(:=<{NS}>)", f"Prefix(learned:=<{LEARNED}>)", f"Ontology(<{LEARNED[:-1]}>"]
    for name in sorted(vocabulary):
        statements.append(f"Declaration(Class(:{name}))")
    for expression, name in by_expression.items():
        body = functional(ast.parse(expression, mode="eval").body, vocabulary)
        statements.extend([f"Declaration(Class(learned:{name}))", f"EquivalentClasses(learned:{name} {body})"])
    library = ROOT / "ontologies/learned/concepts.owl"
    directory = ROOT / "results/ontology-check"
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        candidate = temp / "concepts.owl"
        candidate.write_text("\n".join([*statements, ")", ""]), encoding="utf-8")
        replay = []
        for run, fold in EXAMPLES:
            fit = next(r for r in sources if (r["run"], r["model"], r["fold"]) == (run, "celoe_10s_unlimited", fold))
            test = ROOT / "ontologies" / run / f"fold-{fold}/test.owl"
            output = temp / "native.csv"
            query = [str(test), str(candidate), LEARNED + fit["owl_class"], str(output)]
            if run == "sample-500":
                query.extend([NS + "StalkRootBulbous", str(temp / "open-world.csv"),
                             *(NS + "mushroom_" + key for key in ("003086", "005529", "007387"))])
            subprocess.run([*command, *query], check=True, timeout=120)
            native = {r["id"]: r["prediction"] for r in rows(output)}
            original = rows((ROOT / fit["source"]).with_name("predictions.csv"))
            expected = {r["id"]: r["prediction"] for r in original if r["partition"] == "test"}
            if native != expected:
                raise ValueError(f"Native OWL entailment disagrees with the saved predictions for {run}, fold {fold}")
            replay.extend(dict(run=run, fold=fold, owl_class=fit["owl_class"], id=i, native=native[i], saved=expected[i])
                          for i in sorted(expected))
        probes = rows(temp / "open-world.csv")
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(candidate.read_bytes())
        write_csv(directory / "definitions.csv", sources)
        write_csv(directory / "native-replay.csv", replay)
        write_csv(directory / "open-world.csv", probes)
    print(f"{len(sources)} fold selections, {len(by_expression)} OWL definitions, {len(replay)} native test predictions matched.")


if __name__ == "__main__":
    main()
