# What explains the differences between models?

## Fixed test folds and search count

The original size comparison changed three things together: training rows, test rows, and the number of descriptions visited before a time limit. The paired experiment reuses each original 100-row test fold. Within its original 400 training rows, stratified draws select 200 and then 100 rows with seed 42 plus the fold number. Each smaller set is a subset of the larger one. All 15 CELOE fits ran sequentially, reached 10,000 tested candidates, and finished before the 120-second ceiling. The tree and majority baselines received the same rows as CELOE at each size.

| Train rows per fold | CELOE test F1, mean ± SD | Tree test F1, mean ± SD | CELOE false positives | CELOE false negatives |
| ---: | ---: | ---: | ---: | ---: |
| 100 | .897 ± .072 | .974 ± .028 | 52 | 5 |
| 200 | .749 ± .025 | .994 ± .009 | 159 | 2 |
| 400 | .746 ± .024 | .998 ± .005 | 163 | 1 |

The F1 decline persisted on these particular nested draws. The number of candidates alone does not fix the descriptions explored or how each candidate scores on different training examples. The five test folds partition one sample and the training folds overlap. These comparisons are descriptive and cannot establish a universal learning curve. The majority model returned zero positive-class F1 at all sizes. [Complete table with runtime, precision, recall and error counts](../results/nested-size-comparison.csv)

## Can the positive hypothesis language express a better classifier?

We fitted a single-feature learner on the original five reference folds. For each of the 22 features, the learner accepts each observed category with more positive than negative training labels. This minimizes training classification errors for a disjunction of that feature’s categories. Missing and tied categories supply no positive evidence. It selects the feature with fewest training errors, breaking ties by fewer accepted categories and then schema order. Each fold uses its own training observations. This diagnostic was added after examining the reference results.

Every fold selected odor. In four folds the expression contained six odor classes. The fifth training set had no musty example and returned five classes. Mean test accuracy was .986, precision 1.000, recall .971 and F1 .985 (SD .012). The model made zero false positives and seven false negatives. It used the same positive named-class vocabulary available in the CELOE experiment. That demonstrates representational capacity. It does not prove that any one heuristic or pruning choice explains why CELOE missed this solution. The original UCI dictionary also discusses odor rules in its historical benchmarks. [Per-fold expressions and metrics](../results/feature-rule/fold_metrics.csv)

## Can an OWL reasoner use the learned concepts?

The [OWL 2 Functional Syntax library](../ontologies/learned/concepts.owl) contains equivalent-class axioms and no individuals. The [index](../results/ontology-check/definitions.csv) maps 85 non-smoke CELOE selections to 15 distinct expression texts. The Java checker adds a selected definition to the test graph in memory only after learning. It asks HermiT for instances of that named class directly. The 100 predictions for reference fold 5 (Rule05) and 100 for seed-73 fold 1 (Rule08) matched their saved predictions individually. [Native entailment results](../results/ontology-check/native-replay.csv)

On reference individual 005529, HermiT entails neither bulbous root nor its complement. Narrow gills still entail Rule05. On 007387, the graph records a club-shaped root. Because the vocabulary contains no disjointness axioms, even that explicit alternative does not entail the logical complement of bulbous root. A closed-world absence test returns true for both rows. It is a decision convention, separate from OWL negation. [Native open-world queries](../results/ontology-check/open-world.csv)
