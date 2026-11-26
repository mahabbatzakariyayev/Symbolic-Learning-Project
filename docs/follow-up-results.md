# Follow-up experiments on concept stability and sample size

Five runs tested the same two 10-second CELOE settings, a decision tree, and a majority baseline. Each run has five stratified folds, for **50 CELOE fits and 50 baseline fits**. A 2,000-candidate cap or no candidate cap is the only CELOE setting that changes within a run. Every model uses the same training and test splits within that run. Each symbolic expression is selected on training examples and evaluated on a separate test ontology. All five runs used five concurrent Java workers and the same DL-Learner 1.5.0 setup.

The 500-row seed-42 follow-up reproduces the original sample and folds exactly. The original results remain a separate reference. The new runs at 250 and 1,000 rows independently sample at the same seed and use 200 and 800 training rows per fold, respectively.

## Held-out performance

Each accuracy and F1 value is a mean ± sample standard deviation across the five held-out folds. F1 treats `p` as positive.

| Rows | Seed | Capped CELOE accuracy | Capped F1 | Uncapped CELOE accuracy | Uncapped F1 | Tree accuracy | Tree F1 | Majority accuracy | Majority F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 42 | .516 ± .026 | .665 ± .018 | .732 ± .073 | .784 ± .046 | .992 ± .018 | .991 ± .019 | .516 ± .009 | .000 ± .000 |
| 500 | 17 | .556 ± .029 | .685 ± .014 | .738 ± .145 | .797 ± .106 | .994 ± .013 | .994 ± .014 | .518 ± .004 | .000 ± .000 |
| 500 | 42 | .520 ± .034 | .667 ± .014 | .716 ± .137 | .781 ± .101 | .998 ± .004 | .998 ± .005 | .518 ± .004 | .000 ± .000 |
| 500 | 73 | .538 ± .013 | .676 ± .007 | .966 ± .017 | .966 ± .016 | .992 ± .008 | .992 ± .009 | .518 ± .004 | .000 ± .000 |
| 1,000 | 42 | .518 ± .024 | .666 ± .010 | .686 ± .024 | .754 ± .014 | .998 ± .004 | .998 ± .005 | .518 ± .003 | .000 ± .000 |

The uncapped setting improved held-out F1 and reduced false positives in every run. The tree had the highest mean test F1 in all five runs. The majority baseline predicted `e` throughout.

## Pooled errors and search cost

Each tuple lists **true negatives, false positives, false negatives, true positives**, summed across the disjoint test folds in one run. Learning times are means across folds and exclude initialization, test evaluation and process startup.

| Rows / seed | Capped counts | Uncapped counts | Tree counts | Majority counts | Mean CELOE learning seconds, capped / uncapped | Mean expression length, capped / uncapped | Mean uncapped candidates |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 250 / 42 | 9, 120, 1, 120 | 64, 65, 2, 119 | 129, 0, 2, 119 | 129, 0, 121, 0 | 1.12 / 10.01 | 1.4 / 6.2 | 66,795 |
| 500 / 17 | 37, 222, 0, 241 | 129, 130, 1, 240 | 257, 2, 1, 240 | 259, 0, 241, 0 | 1.13 / 10.04 | 3.0 / 5.8 | 34,703 |
| 500 / 42 | 20, 239, 1, 240 | 118, 141, 1, 240 | 259, 0, 1, 240 | 259, 0, 241, 0 | 1.44 / 10.02 | 1.4 / 5.4 | 36,893 |
| 500 / 73 | 28, 231, 0, 241 | 242, 17, 0, 241 | 258, 1, 3, 238 | 259, 0, 241, 0 | 1.32 / 10.03 | 3.0 / 9.0 | 31,217 |
| 1,000 / 42 | 37, 481, 1, 481 | 204, 314, 0, 482 | 517, 1, 1, 481 | 518, 0, 482, 0 | 1.88 / 10.06 | 1.4 / 5.0 | 18,813 |

Every capped fit hit 2,000 candidates. The complete fold summaries also record precision, recall, initialization, evaluation, candidate counts and complexity with their standard deviations.

## Which expressions came back?

Counts below compare the same saved expression text across folds. They do not establish logical equivalence between differently written expressions.

| Rows / seed | Most frequent capped expression | Most frequent uncapped expression |
| --- | --- | --- |
| 250 / 42 | `GillAttachmentFree` (4/5) | `StalkColorBelowRingWhite or (BruisesNo and GillAttachmentFree)` (2/5) |
| 500 / 17 | `GillSpacingClose or StalkSurfaceBelowRingSmooth` (4/5) | `OdorCreosote or (GillSpacingClose and VeilColorWhite)` (4/5) |
| 500 / 42 | `GillAttachmentFree` (4/5) | `BruisesNo or (StalkColorAboveRingWhite and StalkColorBelowRingWhite)` (3/5) |
| 500 / 73 | `GillSpacingClose or StalkSurfaceAboveRingSmooth` (4/5) | `(GillSizeNarrow and GillSpacingClose) or (StalkRootBulbous and (SporePrintColorChocolate or StalkShapeEnlarging))` (5/5) |
| 1,000 / 42 | `GillAttachmentFree` (4/5) | `BruisesNo or (StalkColorAboveRingWhite and StalkColorBelowRingWhite)` (5/5) |

At 500 rows, the most frequent uncapped expression changed with each seed. The seed-73 expression appeared in every fold of its run and in one uncapped fold each at 500 rows with seed 17 and 250 rows with seed 42. It covers narrow, closely spaced gills or a bulbous stalk root accompanied by either a chocolate spore print or an enlarging stalk. Its length is nine. The 500-row seed-73 CELOE setting found every positive-label row and flagged 17 edible rows. Its mean F1 of .966 describes this sample.

With seed 42, uncapped F1 went from .784 to .781 to .754 as the sample grew. Mean uncapped candidate counts fell from 66,795 to 36,893 to 18,813 under the same nominal search budget. Both the rows and the effective search changed with sample size, so this experiment does not isolate the effect of more training data. Cross-validation folds and samples may share training observations.

The same-fold repeat also shows why search counts matter. In fold 5, the original 500-row seed-42 uncapped run tested 11,201 candidates and selected `GillSizeNarrow or StalkRootBulbous` (test F1 .787). The repeat tested 33,934 and selected `GillSizeNarrow or (StalkRootBulbous and (SporePrintColorChocolate or SporePrintColorGreen))` (test F1 .960). The extra conditions narrowed the bulbous-root branch. We observed different candidate counts under the same time limit and did not measure the cause of that timing difference.

## Evidence and reproduction

Open each run's `summary.csv` for aggregate metrics, `fold_metrics.csv` for all five folds, or use `python -m src.concepts --run RUN_NAME` to display its exact expressions.

The [experiment comparison CSV](../results/experiment-comparison.csv) combines all 26 model and run summaries. The [learned concepts CSV](../results/learned-concepts.csv) indexes all 70 selected reference and follow-up expressions and points to their evidence files.

| Rows | Seed | Run summary |
| ---: | ---: | --- |
| 250 | 42 | [followup-250-seed-42](../results/followup-250-seed-42/summary.csv) |
| 500 | 17 | [followup-500-seed-17](../results/followup-500-seed-17/summary.csv) |
| 500 | 42 | [followup-500-seed-42](../results/followup-500-seed-42/summary.csv) |
| 500 | 73 | [followup-500-seed-73](../results/followup-500-seed-73/summary.csv) |
| 1,000 | 42 | [followup-1000-seed-42](../results/followup-1000-seed-42/summary.csv) |

```powershell
python -m src.experiment all --size 500 --seed 73 --run replica-500-seed-73 --jobs 5 --celoe-setting 10:2000 --celoe-setting 10:0
python -m src.concepts --run followup-500-seed-73 --model celoe_10s_unlimited
```

The lookup above shows the published run. To inspect your replication, pass its new run name to the same lookup. Use the corresponding sample size and seed from the table for each evaluation.
