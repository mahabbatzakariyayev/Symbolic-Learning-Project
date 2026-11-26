# Symbolic Learning on the UCI Mushroom dataset

Can a short rule distinguish mushrooms labeled poisonous from those labeled edible? We used DL-Learner’s CELOE algorithm to learn rules from cap, gill, stalk and other recorded features. We compared those rules with a decision tree and a model that always predicts the most common training label. UCI groups mushrooms of unknown edibility under the poisonous label (`p`). [UCI Mushroom dataset](https://archive.ics.uci.edu/dataset/73/mushroom)

## Report and learned rules

In reference fold 5, CELOE learned `GillSizeNarrow or StalkRootBulbous`. Either observation was enough to predict the poisonous label. The rule caught 48 of 49 positive cases in the test fold, but it also flagged 25 edible mushrooms. Page 4 traces three individual predictions. Page 5 compares the rule with a more specific expression on 6,293 previously unused UCI rows. [Report in Word](<submission/Mushroom Concept Induction Report.docx>) · [Report in PDF](<submission/Mushroom Concept Induction Report.pdf>)

The OWL library names this rule `Rule05`. Its index shows which fold and search settings produced each definition. [OWL definitions](ontologies/learned/concepts.owl) · [Index by fold](results/ontology-check/definitions.csv)

## Reproduce the experiment

Use Python 3.14 and a JDK with `java` and `javac` on `PATH`. The reference runs used Python 3.14.8, Oracle JDK 27 and the official DL-Learner 1.5.0 binary ZIP. The Python environment is pinned in `requirements.txt`. [DL-Learner 1.5.0 release](https://github.com/SmartDataAnalytics/DL-Learner/releases/tag/1.5.0)

Run these commands from the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force .tools | Out-Null
curl.exe --fail --location https://github.com/SmartDataAnalytics/DL-Learner/releases/download/1.5.0/dllearner-1.5.0.zip -o .tools/dllearner-1.5.0.zip
$expectedDlHash = 'DCC3F61600709895EC56011A0247A90EA1F3A5B42F5ED7B249A3C12A5E6BACFB'
if ((Get-FileHash .tools/dllearner-1.5.0.zip).Hash -ne $expectedDlHash) { throw 'DL-Learner ZIP checksum mismatch' }
tar -xf .tools/dllearner-1.5.0.zip -C .tools
.\.venv\Scripts\python.exe -m src.experiment smoke --run replica-smoke
.\.venv\Scripts\python.exe -m src.experiment baseline --run replica-500
.\.venv\Scripts\python.exe -m src.experiment symbolic --jobs 5 --run replica-500
```

The first run downloads and preserves the official UCI archive if it is absent. To use a separately extracted DL-Learner installation, supply `--dl-home PATH`. `all` runs both baselines and the full symbolic matrix in one invocation. To run a different sample or the complete data, supply `--size N`, for example `python -m src.experiment all --size 8124 --jobs 1`. The full-data experiment has a larger ontology and can require more resources. Use `--run NAME` to keep a replication separate. Reusing a run name refreshes the selected stage’s outputs.

`--seed` controls stratified sampling and fold assignment. The decision tree keeps seed 42 in every experiment. A repeated `--celoe-setting SECONDS:CAP` selects specific CELOE configurations. A cap of 0 removes the candidate limit. For example, this command runs the two 10-second settings and both baselines on the 500-row sample drawn with seed 17.

```powershell
.\.venv\Scripts\python.exe -m src.experiment all --size 500 --seed 17 --run replica-500-seed-17 --jobs 5 --celoe-setting 10:2000 --celoe-setting 10:0
```

Use a fresh run name when the dataset, seed or folds change. Run one experiment command at a time and use `--jobs` for parallel CELOE fits within that command. A rerun replaces results for the selected models and settings. The per-fold CSV includes completed fits, and the aggregate CSV includes models with every expected fold complete. Each fit's `status.json` records its progress.

## Find the actual concepts

```powershell
python -m src.concepts
python -m src.concepts --run sample-500 --model celoe_10s_unlimited --fold 5
```

The second command prints the fold-5 rule and its scores. In that fold’s directory, open `learner.tsv` for the selected expression and candidate count, `celoe.log` for the ranked training solutions, and `metrics.json` for the training and test scores. At the run level, `summary.csv` gives the mean and standard deviation across folds.

## Data, ontology and evaluation

The data has 8,124 rows and 22 categorical predictors. There are 4,208 edible and 3,916 poisonous-label rows. The raw data has 2,480 `?` markers, all in stalk root, one constant predictor (`veil-type`), and zero duplicate predictor rows. The default sample preserves the class ratio using seed 42. Both baselines and CELOE use the same five stratified folds, with 400 training and 100 test individuals per fold. The split code checks for duplicate leakage and switches to grouped stratification when any sampled predictors repeat.

Every row becomes a named `Mushroom` individual. For example, `mushroom_000001` has `CapColorBrown`, `OdorPungent` and `HabitatUrban` assertions. Each feature-value class is a subclass of `Mushroom`. The vocabularies come from the UCI schema, which is fixed before splitting. Python’s XML standard library emits the RDF/XML, and the Java runner reads it back through OWLAPI. Labels are in `data/splits/` and only training labels are copied into each learner configuration. The learning ontology contains only training individuals. Each test ontology is separately evaluated after CELOE returns its expression.

Unknown values have no feature-value assertion. The ontology has no feature closure or disjointness axioms. CELOE uses DL-Learner’s closed-world reasoner with Pellet over the training graph. Negation, existential restrictions, universal restrictions and cardinality are disabled. On each graph, HermiT infers membership in named classes. The evaluator follows the actual `OWLClassExpression` and combines those sets by intersection and union. Named assertions and subclass axioms have a least model, so these operations give exact entailment for the supported positive fragment. The evaluator rejects other hypothesis constructors and ontology axioms. A positive prediction means the expression is entailed. A negative prediction means the expression was not entailed under this binary scoring rule. The decision tree sees the same known feature values as one-hot columns. Missing values omit the corresponding entry, and categories unseen at fit time yield zero in the corresponding feature’s trained columns. A tree branch can use the absence of a value, which gives the tree a different hypothesis language.

## Search settings and metrics

| CELOE setting | Values |
| --- | --- |
| `alg.maxExecutionTimeInSeconds` | 10, 60 |
| `alg.maxClassExpressionTests` | 2,000, 0 (unlimited) |

We varied search time and the candidate limit. Both AND and OR were available in every run. DL-Learner 1.5.0’s RhoDRDown operator has no switch for turning off OR. CELOE checks its stopping conditions periodically, so a search can exceed the candidate limit. For each setting we evaluated the expression CELOE ranked first on the training examples. The preliminary smoke test used one split from an 80-row sample, a 3-second budget and a 2,000-candidate limit. [CELOE implementation](https://github.com/SmartDataAnalytics/DL-Learner/blob/1.5.0/components-core/src/main/java/org/dllearner/algorithms/celoe/CELOE.java) · [Refinement operator](https://github.com/SmartDataAnalytics/DL-Learner/blob/1.5.0/components-core/src/main/java/org/dllearner/refinementoperators/RhoDRDown.java)

Precision, recall and F1 use `p` as positive. `tn`, `fp`, `fn`, and `tp` give the four confusion-matrix cells. Expression length counts atomic class occurrences (including `owl:Thing` or `owl:Nothing`, if returned) and the number of binary Boolean operators needed to write the expression. An `n`-ary conjunction or disjunction contributes `n - 1` operators. Tree complexity is depth and leaf count. Fold summaries use the sample standard deviation, so the single-fold smoke test has no standard deviation. Times separate data preparation, model initialization, learning, and evaluation. The reference symbolic run allows up to five simultaneous Java processes, so machine load and the number of candidates reached within a time budget can vary across repetitions.

## Outputs

| Location | Contents |
| --- | --- |
| `data/raw/` and `data/dataset_summary.json` | Official data, checksum, counts and category inventory |
| `data/splits/` | Fold membership and separate benchmark labels |
| `ontologies/` | Training and test OWL files for each fold |
| `config/runs/` | Actual DL-Learner configurations used |
| `results/smoke-80/` | Smoke test results and raw log |
| `results/sample-500/fold_metrics.csv` | Per-fold scores, times, complexity, expressions and candidate counts |
| `results/sample-500/summary.csv` | Means and sample standard deviations |
| `results/experiment-comparison.csv` | Side-by-side comparison of 26 model and run combinations, with means, standard deviations and pooled test counts |
| `results/learned-concepts.csv` | 70 selected CELOE expressions from the full experiments, with metrics and paths to the source files |
| `results/common-holdout/` | Shared evaluation of 11 distinct saved expressions and two matched trees on 6,293 unused benchmark rows. Includes every prediction and expression source. |
| `results/sample-500/<model>/<fold>/` | Individual predictions, tree rules or raw learner log, and run status |

A failed learner process keeps its log and records a failure status. Each run has a subprocess timeout of the configured CELOE budget plus 120 seconds to account for JVM startup, initialization, and evaluation. Check the `folds` column in the summary before comparing models. A completed main experiment has five folds per model.

## Verify the published results

From the unpacked project root, run these with the Python environment above. Verification reads the recorded predictions, checks the OWL assertions and configurations, and independently recalculates scores. The last two commands regenerate the pooled indexes and common-holdout outputs from the published inputs.

```powershell
python -m src.verify_results
python -m src.build_indexes
python -m src.holdout
```

- [Verified results and interpretation](docs/results.md)
- [Follow-up experiments on sample seed and size](docs/follow-up-results.md)
- [Frozen concepts and trees on a common holdout](docs/common-holdout.md)
- [Controlled experiments and native OWL checks](docs/controlled-experiments.md)

The additional experiments and OWL exports can be reproduced with `python -m src.nested_size`, `python -m src.feature_rule` and `python -m src.export_concepts`, in that order. The first command trains 15 CELOE models and 30 baseline models on nested subsets of the original reference folds. The second fits a supplemental positive-OR classifier five times. The third regenerates the OWL library, uses native HermiT queries on two test graphs and compares their predictions with the original outputs. These commands regenerate their named outputs. Run them in a fresh checkout to preserve the measured runtime files in an existing copy.

The original data archive is redistributed under CC BY 4.0. This project converts the feature rows to OWL and generates splits and predictions. [UCI dataset and citation](https://doi.org/10.24432/C5959T) · [License](https://creativecommons.org/licenses/by/4.0/)
