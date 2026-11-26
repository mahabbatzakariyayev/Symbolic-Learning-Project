# Do the same rules work on other UCI Mushroom rows?

The reference fold-5 rule had test F1 0.787. The more specific expression learned in all five seed-73 folds averaged 0.966. Those figures came from different test rows. We froze both rules and evaluated them on the same 6,293 previously unused rows. Their F1 scores were **0.786 and 0.963**, respectively.

## Which rows and models?

The later nested-size and single-feature diagnostics reused only the original 500 reference rows. They add no new IDs to the exclusion set.

We excluded the union of all row IDs in the reference experiment, the five follow-ups and both smoke runs. Those eight manifests contain 1,831 distinct rows. We used every remaining row from the 8,124-row archive, giving 3,031 positive and 3,262 edible-label cases. The full dataset contains zero duplicate predictor rows. The common set covers additional observations from the same benchmark and gives no estimate of performance on a new species or data source.

There were 70 selected CELOE results across the six five-fold experiments and 11 distinct expression texts. We evaluated every distinct text once. The table highlights the two expressions discussed in the earlier experiments and the tree from the same training fold as each example. The seed-73 tree comes from fold 1, the first fold in which that run returned its repeated expression. No tree was trained on a common-holdout row.

| Fixed model | Accuracy | Precision | Recall | F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference fold-5 expression | .740 | .652 | .989 | .786 | 1,603 | 32 |
| Reference fold-5 tree | .994 | 1.000 | .988 | .994 | 0 | 37 |
| Seed-73 expression | .964 | .941 | .987 | .963 | 189 | 39 |
| Seed-73 fold-1 tree | .992 | .996 | .987 | .992 | 13 | 38 |

The reference expression is `GillSizeNarrow or StalkRootBulbous`. The seed-73 expression is `(GillSizeNarrow and GillSpacingClose) or (StalkRootBulbous and (SporePrintColorChocolate or StalkShapeEnlarging))`. Every individual satisfying the second expression also satisfies the first. Adding conditions to both branches removed 1,421 positive predictions. Of those, 1,414 were false alarms and seven were correct positive predictions. This explains how precision rose from .652 to .941 with a small loss of recall. Both matched trees still had higher F1. A single holdout produces one score per model. The five-fold standard deviations in the earlier experiments answer a different question.

## Reproduction and checks

```powershell
python -m src.holdout
```

The Python replay maps each recorded feature value to the same named class as the OWL generator. It interprets named memberships, AND as intersection, and OR as union. This is exact for the project's named-subclass ontology and these positive expressions. It rejects other syntax and unknown classes. Before scoring, it reproduced all 37,500 original training and test predictions stored by the Java evaluator across the 70 fits. The two trees were reconstructed from their original training rows with the original encoding and seed. Their full exported trees and all 1,000 original row predictions matched the saved records.

The [design](../results/common-holdout/design.json) lists the excluded runs and class counts. The [score table](../results/common-holdout/scores.csv) includes every expression text. The [source map](../results/common-holdout/sources.csv) connects each model to its original fold. The [prediction matrix](../results/common-holdout/predictions.csv) gives the true label and every prediction for each common row.
