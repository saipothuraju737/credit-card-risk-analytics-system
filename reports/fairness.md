# Fairness report

Model: Random Forest (1.0.0-20261020023227), threshold 0.33, held-out test set of 6000 customers.
This describes differences between groups. It does not show that the model is fair.

## By SEX

| Group | Customers | Actual default | Flagged | Recall | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| Female | 3598 | 21.3% | 18.3% | 49.6% | 9.9% | 0.780 |
| Male | 2402 | 23.4% | 22.1% | 52.2% | 12.9% | 0.771 |

## By EDUCATION

| Group | Customers | Actual default | Flagged | Recall | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| Graduate school | 2130 | 19.0% | 15.1% | 46.2% | 7.8% | 0.796 |
| High school | 1014 | 25.7% | 23.6% | 49.0% | 14.7% | 0.734 |
| Other (small group) | 82 | 6.1% | 7.3% | 20.0% | 6.5% | 0.621 |
| University | 2774 | 23.6% | 22.5% | 54.4% | 12.6% | 0.775 |

## By MARRIAGE

| Group | Customers | Actual default | Flagged | Recall | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| Married | 2767 | 24.1% | 20.4% | 50.3% | 10.9% | 0.782 |
| Other (small group) | 75 | 16.0% | 17.3% | 33.3% | 14.3% | 0.690 |
| Single | 3158 | 20.5% | 19.4% | 51.5% | 11.1% | 0.774 |

## By age

| Group | Customers | Actual default | Flagged | Recall | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| under 30 | 1912 | 22.3% | 21.3% | 53.6% | 12.1% | 0.783 |
| 30-39 | 2198 | 20.6% | 17.7% | 48.1% | 9.9% | 0.779 |
| 40-49 | 1341 | 23.3% | 19.5% | 49.4% | 10.5% | 0.764 |
| 50 and over | 549 | 24.6% | 23.7% | 53.3% | 14.0% | 0.775 |

## Removing sensitive features

Same model settings, 5-fold cross-validation on the training split.

| Features removed | CV ROC-AUC |
|---|---|
| none | 0.7832 ± 0.0043 |
| SEX | 0.7837 ± 0.0043 |
| SEX, EDUCATION, MARRIAGE, AGE | 0.7824 ± 0.0048 |

Removing a feature does not remove bias that other features carry indirectly.
