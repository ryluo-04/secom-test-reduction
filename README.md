# secom-test-reduction

How few of SECOM's 590 fab measurements can you keep and still catch about as many failures as a model that uses all of them?

In cross-validation, 5 measurements did about as well as the full model. On later runs held out for the final test, that result did not hold up: the 5-measurement model missed all 24 fails, and the full model missed 19 of 24.

## Problem

Every measurement in a fab takes time. If a few of them carry most of the information about which runs fail, the rest could be skipped. This project looks for the smallest number of measurements, k, that keeps a failure model close to one that uses every usable measurement.

Two kinds of error matter:

- Escape rate: the share of failing runs the model calls a pass.
- Overkill rate: the share of passing runs the model calls a fail.

Models are ranked by PR AUC, which measures how well the model puts fails ahead of passes. It suits data where fails are rare. A model with no skill scores about the same as the fail rate.

## Data and how to download it

SECOM is a public fab dataset from UCI with 1,567 runs and 590 measurements per run. Of those runs, 104 failed (6.6%).

1. Download the zip from https://archive.ics.uci.edu/dataset/179/secom.
2. Put `secom.data` and `secom_labels.data` in `data/raw/`. Git ignores the `data/` folder.

Runs are sorted by time. The first 75% are for training (1,175 runs, 80 fails) and the last 25% are for the final test (392 runs, 24 fails).

## Method in 5 steps

1. Clean the data. Drop measurements that are constant or more than 50% missing, fill gaps with the median, drop any measurement with a correlation above 0.95 to an earlier one, and scale the rest.
2. Rank the measurements by the size of their coefficients in an L1 logistic regression, and keep the top k.
3. Compare k = 5, 10, 20, 40, 80, 150, and all with 5-fold cross-validation on the training runs. Steps 1 and 2 refit inside every fold, so the validation runs never affect the cleaning or the ranking.
4. Lock the choices. k is the smallest value whose mean PR AUC is no more than 1 standard deviation below the full model's. Each model's cutoff is the one that gives a cross-validated escape rate closest to 50% without going above it.
5. Fit both models on all the training runs and score each once on the test runs.

The final model is a logistic regression with balanced class weights.

## Results

### Cross-validation on the training runs

![k vs. PR AUC](reports/figures/k_vs_prauc.png)

Mean ± standard deviation over 5 folds, at the default 0.5 cutoff:

| k | PR AUC | Escape | Overkill |
|---|---|---|---|
| 5 (chosen) | 0.167 ± 0.030 | 45.0% ± 10.3 | 23.4% ± 0.8 |
| 10 | 0.167 ± 0.040 | 43.8% ± 14.7 | 26.7% ± 4.9 |
| 20 | 0.146 ± 0.032 | 45.0% ± 19.5 | 25.8% ± 5.2 |
| 40 | 0.207 ± 0.081 | 55.0% ± 9.3 | 18.2% ± 2.1 |
| 80 | 0.150 ± 0.060 | 71.3% ± 19.1 | 13.4% ± 2.8 |
| 150 | 0.139 ± 0.038 | 77.5% ± 12.2 | 11.2% ± 2.6 |
| all (about 272) | 0.141 ± 0.036 | 77.5% ± 9.5 | 11.5% ± 2.6 |

The all-pass baseline, which calls every run a pass, has a PR AUC of 0.068. Every k passed the rule in step 4, so the rule picked the smallest one tested.

At the locked cutoffs, both models had a 50% escape rate in cross-validation. The full model had 32.7% overkill and the top-5 model had 20.4%.

### Final test on later runs

| Model | Measurements | PR AUC | Escape | Overkill | Fails missed |
|---|---|---|---|---|---|
| Full | 272 | 0.080 | 79.2% | 18.5% | 19 of 24 |
| Top 5 | 5 | 0.063 | 100% | 1.4% | 24 of 24 |
| All-pass | 0 | 0.061 | 100% | 0% | 24 of 24 |

Neither model is useful on the later runs. The top-5 model's PR AUC is almost the same as calling everything a pass, so a lower cutoff would catch more fails mainly by flagging more good runs.

The five final measurements are 56, 59, 67, 205, and 251. These are column numbers in `secom.data`, starting from 0. SECOM doesn't say what they measure.

The fails looked different in the later period. In training, failing runs averaged 0.68 standard deviations above the training mean on measurement 59. In the test period they averaged 0.46 below, about the same as the passing runs (0.44 below). This comparison was made after the final test and changed nothing in the models.

## Limitations

- SECOM holds in-line fab process measurements, not final ATE electrical tests.
- Measurement count stands in for test time. SECOM has no per-test times, so these results don't show any time saved.
- The signal is weak. In cross-validation, the full model's PR AUC is only about 2x the all-pass baseline.
- The test set has only 24 fails, so each missed part moves the escape rate by about 4 points.
- Cross-validation used shuffled folds, which mix early and late runs. It could not show how a model does on runs from a later period.
- k and the cutoffs were chosen on the same folds that produced the cross-validation scores, so those scores are somewhat optimistic.
- The chosen measurements vary with the data. Across the 5 folds, only 2 measurements made the top 5 every time, and 9 made it at least once.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Then run the notebooks in order from the `notebooks/` folder:

1. `01_eda.ipynb`: fail rates, the split, and the cleaning steps
2. `02_baseline.ipynb`: the full model with cross-validation
3. `03_selection.ipynb`: picks k and the cutoffs, and writes `reports/locked_choices.json`
4. `04_final_test.ipynb`: the final test, and writes `reports/test_results.csv`

`reports/writeup.md` is a one-page summary.

## Next steps

- Cross-validate in time order, so each fold trains on earlier runs and validates on later ones. This would show the drop over time before the final test.
- Refit on a rolling window of recent runs and see whether that helps with later ones.
- Get new data for any new final test. These 392 runs have been used, so tuning against them would make their scores meaningless.
- Try the same method on data with real test times, and choose tests by time saved instead of by count.
