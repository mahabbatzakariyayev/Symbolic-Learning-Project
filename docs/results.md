# Experimental results

The main evaluation uses 500 rows, with 259 edible and 241 poisonous labels. All models use the same five folds. Reported means and sample standard deviations are across folds. Confusion counts can also be summed across the five disjoint test sets, where each sampled individual receives one held-out prediction per model.

| Model | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 | Learning time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CELOE, 10 s, 2,000 candidates | .5145 ± .015 | .520 ± .034 | .502 ± .018 | .996 ± .009 | .667 ± .014 | 5.37 ± 1.07 |
| CELOE, 60 s, 2,000 candidates | .5145 ± .015 | .520 ± .034 | .502 ± .018 | .996 ± .009 | .667 ± .014 | 11.66 ± 2.43 |
| CELOE, 10 s, unlimited | .694 ± .042 | .672 ± .041 | .597 ± .035 | .996 ± .009 | .746 ± .024 | 10.05 ± .02 |
| CELOE, 60 s, unlimited | .696 ± .047 | .674 ± .045 | .599 ± .039 | .996 ± .009 | .747 ± .027 | 60.10 ± .13 |
| Decision tree | 1.000 ± .000 | .998 ± .004 | 1.000 ± .000 | .996 ± .009 | .998 ± .005 | .009 ± .007 |
| Majority | .518 ± .001 | .518 ± .004 | .000 ± .000 | .000 ± .000 | .000 ± .000 | .0006 ± .0001 |

| Model | Test TN | Test FP | Test FN | Test TP |
| --- | ---: | ---: | ---: | ---: |
| CELOE, either capped setting | 20 | 239 | 1 | 240 |
| CELOE, 10 s, unlimited | 96 | 163 | 1 | 240 |
| CELOE, 60 s, unlimited | 97 | 162 | 1 | 240 |
| Decision tree | 259 | 0 | 1 | 240 |
| Majority | 259 | 0 | 241 | 0 |

The [fold metrics](../results/sample-500/fold_metrics.csv) and [aggregate metrics](../results/sample-500/summary.csv) include training precision, recall, F1 and confusion counts, along with initialization and evaluation times and each expression. The 80-row smoke test learned `GillSpacingClose or StalkSurfaceAboveRingSmooth` and scored .609 test F1 on its one 16-row test partition. It served as a pipeline check.

## What the search learned

Both capped settings stopped after 2,000 candidates and produced identical fold predictions. Four folds returned `GillAttachmentFree`, which classifies a mushroom as poisonous if its gills are free from the stalk. In fold 1, every held-out row had this category, including edible `mushroom_000023`. Across all five folds the capped settings recovered 240 of 241 poisonous labels but also predicted poisonous for 239 of 259 edible labels. This illustrates why the high recall and an F1 of about 0.67 do not imply a discriminating concept.

Without the cap, the 10-second runs tested about 11,735 candidates on average and learned descriptions averaging 4.6 symbols. Three folds repeated `BruisesNo or (StalkColorAboveRingWhite and StalkColorBelowRingWhite)`. It covers a mushroom when it has the explicit no-bruises category or when the stalk is white both above and below the ring. Fold 2 had 37 false positives and no false negatives for this expression. On the full sampled test sets, removing the cap at 10 seconds cut false positives from 239 to 163 with the same total number of false negatives.

The uncapped 60-second runs tested about 21,007 candidates on average. Mean expression length rose to 5.4 symbols, and just one additional test row was classified correctly. In fold 5, CELOE learned `StalkRootBulbous or (GillSizeNarrow and (OdorPungent or SporePrintColorWhite))`. It covers a mushroom with a known bulbous stalk root, or one with narrow gills and either a pungent odor or a white spore print. An individual with unknown stalk root can still satisfy the second part. Odor appears in this expression, while gill traits, bruises and stalk traits appear repeatedly across the CELOE folds. Odor had the more consistent role in the decision trees, where every root split used `odor=none`.

Wall-clock learning time varied with the concurrent workload. The capped runs hit the same candidate limit and returned the same concepts even though their measured times differed. In the uncapped settings, the longer budget yielded more candidates and a modest increase in length, with little improvement in held-out scores. The roughly two-percentage-point train–test accuracy gap in both uncapped settings provides limited evidence about overfitting on this sample.

## Decision-tree comparison

The decision tree averaged 100.0% training accuracy and 99.8% test accuracy, with mean test F1 of 99.8%. It made one held-out error. Fold 2 predicted edible for `mushroom_005169`, a poisonous-label row with no odor, a brown cap, a white spore print and an unknown stalk root. The tree’s no-odor branch used green spore prints and yellow caps as evidence for the poisonous label. The root was `odor=none` in all five trees. The trees averaged depth 4.2 and 8.4 leaves.

The majority classifier predicted edible throughout. Its mean test accuracy was 51.8%, and its poisonous-class F1 was zero. This makes it useful as a reference for accuracy and for seeing how the positive-class scores behave when a model never predicts `p`.

## What concept induction adds on this dataset

An OWL class expression gives a single description for the positive class. Its named classes can be queried or reused in another ontology with the same vocabulary and compatible semantics. A decision tree partitions examples into both classes with separate paths. Its branches can exploit a zero in a one-hot column even when that zero comes from an unrecorded value. The positive logic used here requires evidence for the asserted categories in a learned expression. Unknown stalk root therefore supplies no positive evidence for a stalk-root condition. The benchmark contains no relations between specimens, so this experiment cannot show benefits from learning restrictions over relationships.

All results describe generalization to rows from the same benchmark, in this reference experiment. The follow-up experiments and common holdout are documented separately. The source describes hypothetical specimens tied to 23 species and combines unknown edibility with the poisonous label. Random row folds do not measure transfer to unseen species, and this project does not assess safe identification of real mushrooms. [UCI dataset description](https://archive.ics.uci.edu/dataset/73/mushroom)
