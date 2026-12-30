# RetentionLab

Which customers are likely to leave, and how would the cost of a retention offer change whom you contact? RetentionLab explores both questions with a synthetic subscription dataset. It generates the data, introduces known defects and produces an HTML report with model comparisons and a profit curve.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Run the study

Use Python 3.10 or newer. From the repository root, create a virtual environment and activate it using the commands for your shell.

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the full set of models and run the study with a fixed seed.

```sh
python -m pip install -e ".[full]"
python -m retentionlab pipeline --n 6000 --seed 42
```

Open **`outputs/report.html`** for the complete study or **`outputs/summary.txt`** for the headline results. The full install includes SciPy and scikit-learn. For the NumPy models and baseline alone, install `python -m pip install -e .` in a fresh environment.

> **Using your own data?**
>
> `pipeline` begins by generating a new `data/raw_customers.csv`. Use the individual stages below to keep an existing input file.

## Read the results

In the 6,000-customer example, [the generator](retentionlab/datagen.py) adds 15 duplicates. Cleaning removes those and nine invalid records, leaving **5,991 rows**. The [cleaner](retentionlab/clean.py) also caps 56 extreme watch-time values, fills 716 missing entries and normalizes 1,224 labels.

The crucial check is `risk_score`. It was generated using the churn label, so it reveals information you would lack when making a prediction. In `outputs/02_cleaning_report.txt`, look for its removal at an absolute correlation of 0.89 with the target. The 0.60 threshold is a screening rule. A strong correlation alone cannot establish leakage.

### Compare the models

[Model selection](retentionlab/models.py) ranks out-of-fold predictions by ROC AUC across five stratified folds of the training data. Higher AUC means better ranking of churners above non-churners.

| Model | Cross-validation ROC AUC |
| --- | ---: |
| Logistic regression (scikit-learn) | **0.746** |
| Random forest (scikit-learn) | 0.733 |
| Gradient boosting (scikit-learn) | 0.732 |
| Gaussian naive Bayes (NumPy) | 0.712 |
| k-nearest neighbors (NumPy) | 0.694 |
| Logistic regression (NumPy) | 0.640 |
| Dummy baseline | 0.500 |

With seed 42 and the full dependencies, scikit-learn logistic regression scored **0.777 ROC AUC** on 1,198 held-out rows. The table reflects one synthetic run. Model availability and package versions can change the ranking.

### Choose a threshold

At the Youden threshold of **0.301**, the model identified 78.7% of churners with 51.2% precision. The [profit calculation](retentionlab/evaluate.py) asks a different question. It credits $120 for every correctly targeted churner and charges $15 for every offer, including offers to customers who would stay.

Under those assumptions, the highest simulated profit was **$27.07 per customer at a threshold of 0.19**. This assumes every targeted churner can be retained. Estimating the actual effect of an offer requires intervention data.

![Simulated profit peaks at $27.07 per customer near a decision threshold of 0.19 and falls toward zero at 1.0](docs/profit-curve.png)

*At low thresholds, more customers receive an offer. At high thresholds, the model misses more churners. The orange point marks the best trade-off for this simulation.*

The pipeline saves this figure as `outputs/fig_12_profit.png`. To explore a different offer cost with the same model selection, change `COST_OF_RETENTION_OFFER` or `VALUE_OF_RETAINED_CUSTOMER` in [config.py](retentionlab/config.py) and run the following commands after the initial pipeline.

```sh
python -m retentionlab evaluate --seed 42
python -m retentionlab report --seed 42
```

## Find the outputs

| Path | What to inspect |
| --- | --- |
| `data/raw_customers.csv`, `data/customers_clean.csv` | Rows before and after cleaning |
| `outputs/01_profile.txt`, `outputs/02_cleaning_report.txt` | Missing values, invalid records and dropped columns |
| `outputs/05_effect_sizes.csv` | Numeric and categorical associations with churn |
| `outputs/04_model_comparison.csv` | Cross-validation scores and fit times |
| `outputs/evaluation.json` | Holdout metrics, curves and thresholds |
| `outputs/report.html` | A self-contained report with 12 figures |

## Use a compatible CSV

Work on a copy in `data/raw_customers.csv`. Review the [schema and label sets](retentionlab/config.py) first. Include the following columns and encode `churned` as 0 or 1.

```text
customer_id,age,region,signup_channel,plan,tenure_months,monthly_charge,discount_rate,logins_last_month,support_tickets,watch_hours,churned
```

Run the stages in order. Inspect the cleaning report before modeling. Constant columns or highly correlated numeric columns may be removed even when [feature engineering](retentionlab/features.py) expects them.

```sh
python -m retentionlab profile
python -m retentionlab clean
python -m retentionlab eda
python -m retentionlab features
python -m retentionlab models
python -m retentionlab evaluate
python -m retentionlab report
```

Every stage accepts `--data-dir`, `--outputs` and `--seed`. Keep these settings consistent across stages. For a separate experiment, choose new directories to preserve earlier results.

## Evaluation limits

Scaling uses the training split, but cleaning, correlation screening and the engagement principal component use the whole dataset before splitting. The evaluation also chooses thresholds on the holdout. For an independent estimate, fit preprocessing within each training fold, select a threshold on validation data and evaluate once on untouched test data.

## Tests and license

Run `python -m unittest discover -s tests -v` for [tests](tests/) covering the generator, cleaning, statistics, feature construction, models and report pipeline.

[MIT](LICENSE)
