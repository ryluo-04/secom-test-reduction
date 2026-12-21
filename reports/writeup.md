# Can a few fab measurements replace hundreds?

## Problem

Measurements cost time on a production line. I looked for the fewest measurements that still flag failing runs about as well as a model that uses all of them. Escape rate is the share of fails called a pass. Overkill rate is the share of passes called a fail.

## Data

SECOM is a public fab dataset from UCI: 1,567 runs, 590 measurements, and 104 fails. I trained on the first 75% of runs by time (1,175 runs, 80 fails) and tested on the last 25% (392 runs, 24 fails).

## Method

I dropped unusable and near-duplicate measurements, ranked the rest with an L1 logistic regression, and kept the top k for a second logistic regression. I compared seven values of k with 5-fold cross-validation, and every step refit inside each fold. The rule was to take the smallest k with a PR AUC no more than 1 standard deviation below the full model's. I locked k and both cutoffs, then scored each model once on the test runs.

## Results

![k vs. PR AUC](figures/k_vs_prauc.png)

In cross-validation, 5 measurements scored a PR AUC of 0.167, against 0.141 for the full model and 0.068 for calling every run a pass. The final test did not confirm this:

| Model | Measurements | PR AUC | Escape | Overkill | Fails missed |
|---|---|---|---|---|---|
| Full | 272 | 0.080 | 79.2% | 18.5% | 19 of 24 |
| Top 5 | 5 | 0.063 | 100% | 1.4% | 24 of 24 |
| All-pass | 0 | 0.061 | 100% | 0% | 24 of 24 |

The later fails didn't look like the earlier ones. Measurement 59 ran high in the training fails, but in the test period fails and passes read about the same. Shuffled cross-validation folds mix early and late runs, so they couldn't show this. Next time I would validate in time order.

## Limitations

- SECOM holds in-line fab process measurements, not final ATE electrical tests.
- Measurement count stands in for test time. SECOM has no per-test times.
- The signal is weak: the full model's cross-validated PR AUC is only about 2x the all-pass baseline.
- With only 24 test fails, each missed part moves the escape rate by about 4 points.

## What I would do with real ATE data

- Use the real time of each test, and pick the set that saves the most time at a fixed escape limit.
- Validate across lots and dates in time order, so the scores reflect future parts.
- Use far more fails, and set the escape limit from what a missed part costs.
- Keep running the full test list on a sample of parts, to catch new failure types and to know when to refit.
