# AI-Powered Credit Card Delinquency Prediction and Risk Analytics Platform
*Full-Stack Machine Learning Application for Predictive Financial Risk Analysis*

## 1. Project overview
A Flask web application with a real scikit-learn pipeline behind it. It profiles the UCI "Default of Credit Card Clients" dataset, trains and compares seven models, saves the selected pipeline, and serves single and bulk predictions with explanations, charts and a SQLite prediction history. **It is a decision-support prototype, not an automated credit or collections system.**
live demo of this :https://credit-card-risk-analysis1-1.onrender.com

## 2. Business problem
In the Tata iQ / Geldium job-simulation case, a lender sees rising card delinquency and wants to understand repayment behaviour, spot risk patterns, estimate the likelihood of default and prioritise (human-reviewed) follow-up.

## 3. Internship context and scope
This is a **personal, independent extension** inspired by that case. The Kaggle/UCI data is **not** Geldium's data, and the app was **not** built, delivered, used or endorsed by TCS, Tata iQ or Geldium.

## 4. Dataset
Kaggle: <https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset> · UCI: <https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients>.
Put the CSV at `data/UCI_Credit_Card.csv` (unzip `UCI_Credit_Card_csv.zip` into `data/`). The file is git-ignored.

**Inspected facts about the file used to build this project** (also recomputed on every training run): 30,000 rows × 25 columns, comma-separated, ASCII, no missing values, no fully duplicated rows (35 rows duplicate another apart from `ID`; kept). Target `default.payment.next.month`: 23,364 zeros (77.88%), 6,636 ones (22.12%). Undocumented codes: `EDUCATION` ∈ {0,5,6} in 345 rows and `MARRIAGE` = 0 in 54 rows, folded into "Other" inside the pipeline.

## 5. Column descriptions
| Column | Meaning |
|---|---|
| `ID` | Row identifier. **Never a feature.** |
| `LIMIT_BAL` | Credit limit (NT$) |
| `SEX` | 1 male, 2 female (recorded category) |
| `EDUCATION` | 1 graduate school, 2 university, 3 high school, 4 other (0/5/6 undocumented → other) |
| `MARRIAGE` | 1 married, 2 single, 3 other (0 undocumented → other) |
| `AGE` | Years |
| `PAY_0`, `PAY_2`…`PAY_6` | Repayment status Sep→Apr 2005 (no `PAY_1` in this file): −2 no consumption, −1 paid in full, 0 revolving, 1–9 months late |
| `BILL_AMT1`…`6` | Bill statement, Sep→Apr (NT$; can be negative) |
| `PAY_AMT1`…`6` | Amount paid, Sep→Apr (NT$) |
| `default.payment.next.month` | **Target**: 1 = default next month. Never in `X`. |

**Limitation:** Taiwanese customers in 2005, not representative of present-day Indian customers.

## 6–8. Installation (Python 3.10+; built and tested on 3.12)
```bash
cd credit-card-risk-analysis1
python -m venv .venv
# macOS/Linux:  source .venv/bin/activate      Windows PowerShell:  .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env   (edit SECRET_KEY)
```
In VS Code: *Python: Select Interpreter* → `.venv`, then use the integrated terminal.

## 9. Exploratory analysis
`jupyter lab notebooks/eda_and_model_training.ipynb` (not pre-executed; run it to produce figures). The web **Dashboard** shows the same statistics, computed by `ml/analytics.py` during training.

## 10. Train the models
```bash
python -m ml.train_model            # ~4–5 min on one CPU core; writes models/
python -m ml.train_model --quick --no-svm   # fast smoke run
```
Outputs: `models/credit_default_pipeline.joblib` (cleaning + imputation + scaling + one-hot + model), `models/metadata.json` (all metrics, curves, threshold, importance, versions, dataset SHA-256), `models/analytics.json`.
Pre-trained files are included in `models/`; retrain to reproduce them on your machine.

## 11. Evaluation methodology
- Stratified 80/20 split, seed 42 (24,000 train / 6,000 test). All preprocessing is inside the pipeline and fitted on training data only. No SMOTE/oversampling; class weighting is used only inside training for two comparison variants.
- Each candidate gets 5-fold stratified CV on the training split (SVM: 3 folds for speed), then is fitted on the full training split and scored once on the test set.
- **Selection uses mean CV ROC-AUC, not accuracy**, and only over models that give usable probabilities. Class-weighted variants are compared but not deployable (weighting inflates probabilities).
- **Threshold** is chosen on out-of-fold *training* predictions by minimising expected cost with an **assumed** false-negative:false-positive cost of 2:1 (set `COST_FALSE_NEGATIVE/POSITIVE` in `.env`; replace with real business estimates). Risk bands: High ≥ threshold, Medium ≥ 0.6×threshold, Low otherwise (configuration, not learned).
- Reported: accuracy, precision, recall, F1, ROC-AUC, average precision, Brier score, confusion matrix, per-class report, ROC/PR curves, calibration, fit time.

### Measured results (held-out test set, 6,000 customers, default 0.5 cutoff)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (±sd) | Fit (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.809 | 0.692 | 0.244 | 0.361 | 0.710 | 0.727 ± 0.012 | 0.2 |
| Logistic Regression (balanced) | 0.679 | 0.368 | 0.631 | 0.465 | 0.710 | 0.728 ± 0.011 | 0.2 |
| Decision Tree | 0.817 | 0.662 | 0.353 | 0.461 | 0.742 | 0.759 ± 0.005 | 0.2 |
| **Random Forest (deployed)** | 0.817 | 0.660 | 0.353 | 0.460 | 0.777 | 0.783 ± 0.004 | 5.7 |
| Random Forest (balanced) | 0.785 | 0.513 | 0.581 | 0.545 | 0.775 | 0.784 ± 0.005 | 5.9 |
| Gradient Boosting | 0.819 | 0.667 | 0.364 | 0.471 | 0.779 | 0.782 ± 0.005 | 13.9 |
| SVM (RBF) | 0.816 | 0.665 | 0.340 | 0.450 | 0.720 | 0.725 ± 0.003 | 19.5 |

**Deployed: Random Forest at threshold 0.33** → test recall 0.507, precision 0.566, F1 0.535, ROC-AUC 0.777, average precision 0.554, Brier 0.135; confusion matrix TN 4,156 / FP 517 / FN 654 / TP 673.
Reading these honestly: Random Forest and Gradient Boosting are statistically indistinguishable (CV AUC 0.7832 vs 0.7821, sd ≈ 0.005); Random Forest won by a hair, which is why the app also ships the comparison. At the chosen threshold about half of future defaulters are still missed (654 of 1,327), so this model should only **prioritise review**, never act alone. Accuracy is misleading here: always predicting "no default" scores ~78%. Calibration on the test set is close to the diagonal. Top SHAP drivers: `PAY_0`, `PAY_2`, `PAY_3`, `LIMIT_BAL`, `PAY_4`. Hyper-parameters were fixed, not tuned (a future improvement).

## 12. Run the server
```bash
python app.py                       # http://127.0.0.1:5000
```
## 13. Using the site
- **Overview**: context and live model card. **Dashboard**: *Actual* (historical labels) and *Model* (held-out predictions, evaluation) are labelled separately. **Predict**: form built from `/api/schema`; "Fill with dataset-typical values" inserts training medians/modes (a convenience, not a real customer). **Bulk CSV**: upload, review rejected rows, download results. **Models**: tables, ROC/PR, confusion matrices, threshold and calibration, protected retrain. **Explainability**: SHAP + permutation importance, per-customer drivers (not logged). **History**: filterable, paginated metadata. **About**: scope and responsible use.
- Bulk CSV policy: required columns are the 23 features (`PAY_1`→`PAY_0` accepted, names case-insensitive); `ID` is carried through; a target column is ignored; **rows with missing/invalid values are rejected and listed, not imputed**; limits `MAX_UPLOAD_MB` (10) and `MAX_BATCH_ROWS` (50,000).

## 14. API
All JSON: `{"status":"ok","data":…}` or `{"status":"error","error":{"code","message","details?"}}`.
| Endpoint | Purpose |
|---|---|
| `GET /api/health` | app/db/model status |
| `GET /api/schema` | feature specs, ranges, typical values |
| `GET /api/metrics` | dataset + selected-model metrics, test-set prediction summary, history counts, chart data |
| `GET /api/models` | all models, selection reason, threshold, calibration |
| `GET /api/feature-importance` | SHAP + permutation importance |
| `POST /api/predict` | one prediction (+ explanation), logged to history |
| `POST /api/explain` | same, **not** logged |
| `POST /api/predict/batch` | multipart `file`; add `?format=csv` for a CSV download |
| `GET /api/predictions` | `page, per_page(≤100), risk, predicted_class, source, date_from, date_to, model_version` |
| `POST /api/train`, `GET /api/train/status` | retrain (needs `X-Admin-Token`; disabled if `ADMIN_TOKEN` empty) |

```bash
curl -s localhost:5000/api/predict -H 'Content-Type: application/json' -d '{
 "LIMIT_BAL":50000,"SEX":2,"EDUCATION":2,"MARRIAGE":1,"AGE":35,
 "PAY_0":2,"PAY_2":2,"PAY_3":2,"PAY_4":0,"PAY_5":0,"PAY_6":0,
 "BILL_AMT1":48000,"BILL_AMT2":47000,"BILL_AMT3":46000,"BILL_AMT4":30000,"BILL_AMT5":20000,"BILL_AMT6":10000,
 "PAY_AMT1":0,"PAY_AMT2":0,"PAY_AMT3":1500,"PAY_AMT4":1000,"PAY_AMT5":1000,"PAY_AMT6":500}'
# bulk CSV: log in and use the Bulk CSV page
```
Status codes: 400 bad request/JSON, 401/403 train auth, 413 too large, 415 wrong file type, 422 validation (field-level `details`), 503 no model.

## 15. Database
SQLite file at `DATABASE_PATH` (default `instance/predictions.db`), created automatically; or `python -m database.init_db`. Tables: `predictions` (id, timestamp, source, batch_id, model_version, class, probability, risk band) and `model_metadata`. **No feature values or uploaded rows are stored.** All SQL is parameterised. There is one owner login set through environment variables (no user table). Set `DATABASE_URL` to use PostgreSQL instead.

## 16. Tests
```bash
python -m pytest -q          # trains a small model on a 4,000-row sample in a temp dir
```
They cover dataset loading, target exclusion, validation, pipeline reload, predictions, API errors, batch + CSV download, history persistence/filters, missing-model behaviour, retrain auth and upload limits. The browser JavaScript is syntax-checked but has no automated UI tests.

## 17. Common errors
| Symptom | Fix |
|---|---|
| Yellow "No trained model found" banner / 503 | `python -m ml.train_model` (needs `data/UCI_Credit_Card.csv`) |
| `Dataset file not found` | Unzip the Kaggle download into `data/` |
| Model "could not be loaded" | scikit-learn version differs from `requirements.txt`; reinstall pins or retrain |
| Charts blank | Bootstrap/Chart.js load from jsDelivr: check internet access |
| `Port 5000 in use` | change the port in `app.py` (macOS AirPlay uses 5000) |
| Retrain returns 403 | set `ADMIN_TOKEN` in `.env`, restart |

## 18. Deployment
See [DEPLOYMENT.md](DEPLOYMENT.md). **Do not deploy for real credit decisions** (see §19).

## 19. Security and responsible AI
- Decision support only; no automatic rejection, limit change, penalty or contact. Human review for every flagged account, with extra scrutiny of false positives (unfairly treated customers) and false negatives (missed early help).
- Probabilities are model estimates, not certainty. Explanations show association learned from data, not causes.
- Data are historical and Taiwanese. `SEX`, `MARRIAGE` and `EDUCATION` are in the data and therefore in the model; a real deployment would need fairness audits by group and probably removal of such features. No fairness analysis was performed here.
- Basic hardening: server-side validation, parameterised SQL, generic error messages (no paths/stack traces), upload size/type limits, CSV-formula neutralisation of `ID` in downloads, security headers, constant-time token check. A CSP is set but allows inline styles. **No penetration test or security audit was done, so no production-grade security is claimed.**
- Not validated for any Indian institution; would need independent validation, governance and legal/compliance review.

## 20. Known limitations and future work
Untuned hyper-parameters; the 2:1 cost ratio is an assumption; Random Forest vs Gradient Boosting is a statistical tie; the temporal split is not used (all rows come from one period), so drift is untested; a single owner login with no roles; frontend depends on CDN assets; monitoring and a UI test suite are natural next steps.

## Layout
```
app.py  api.py  config.py  requirements.txt  .env.example
ml/ (preprocessing, train_model, evaluate_model, explain, analytics, predict)
services/ (prediction, analytics, training)   database/ (db, init_db)
templates/  static/{css,js}  tests/  notebooks/  data/  models/
```

## Login
Set `ADMIN_PASSWORD` (and optionally `ADMIN_USERNAME`, default `admin`) to use History and Bulk CSV. Without a password both are disabled.

## More documents
[Plan](IMPLEMENTATION_PLAN.md) · [Architecture](ARCHITECTURE.md) · [API](API.md) · [Database](DATABASE.md) · [Security](SECURITY.md) · [Deployment](DEPLOYMENT.md)

Reports: [fairness](reports/fairness.md) · [tuning](reports/tuning.md)
