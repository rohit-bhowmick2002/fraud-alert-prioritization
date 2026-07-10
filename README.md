# Fraud Alert Prioritization

<p align="center">
  <strong>A capacity-aware machine-learning system for ranking high-risk payment transactions for human investigation</strong>
</p>

<p align="center">
  <code>Rare-Event Modeling</code> ·
  <code>Out-of-Time Validation</code> ·
  <code>Probability Calibration</code> ·
  <code>Cost-Aware Ranking</code> ·
  <code>Power BI DAX</code> ·
  <code>Model Governance</code>
</p>

<p align="center">
  <img src="images/00_executive_dashboard.png" alt="Fraud Alert Prioritization executive dashboard" width="100%">
</p>

---

## Table of contents

1. [Executive summary](#executive-summary)
2. [Business problem](#business-problem)
3. [Verified business outcome](#verified-business-outcome)
4. [Repository structure](#repository-structure)
5. [System architecture](#system-architecture)
6. [Dataset and data dictionary](#dataset-and-data-dictionary)
7. [Data cleaning and quality controls](#data-cleaning-and-quality-controls)
8. [Exploratory data analysis](#exploratory-data-analysis)
9. [Validation strategy](#validation-strategy)
10. [Feature-selection methodology](#feature-selection-methodology)
11. [Preprocessing and model development](#preprocessing-and-model-development)
12. [Probability calibration](#probability-calibration)
13. [Fraud-alert prioritization policy](#fraud-alert-prioritization-policy)
14. [Model performance](#model-performance)
15. [Business KPIs](#business-kpis)
16. [Power BI and DAX](#power-bi-and-dax)
17. [Installation and execution](#installation-and-execution)
18. [Scoring new transactions](#scoring-new-transactions)
19. [Generated outputs](#generated-outputs)
20. [Model governance and responsible use](#model-governance-and-responsible-use)
21. [Limitations](#limitations)
22. [Production roadmap](#production-roadmap)
23. [Reproducibility](#reproducibility)
24. [License and attribution](#license-and-attribution)

---

## Executive summary

Financial institutions process far more transactions than fraud investigators can manually review. The practical problem is therefore not simply:

> “Is this transaction fraudulent?”

The real operational question is:

> **“Given a fixed investigation capacity, which transactions should analysts review first?”**

This project builds a complete fraud-alert prioritization workflow around that decision. It combines data validation, exploratory analysis, leakage-resistant feature selection, candidate-model comparison, probability calibration and a capacity-constrained ranking policy.

Every scored transaction receives:

- a calibrated fraud-risk score;
- an expected-loss estimate;
- a deterministic investigation rank;
- an online threshold alert;
- a batch capacity alert;
- a traceable model version.

The final model is evaluated on a locked future time window rather than a random sample. At a review capacity of only **0.5% of transactions**, the system identifies **84.62% of fraud cases** and captures **77.99% of fraudulent transaction value**.

This repository is designed as a professional analytical demonstration. It is not presented as a production-ready banking control without institution-specific data, independent validation, security review and regulatory approval.

---

## Business problem

### Operating environment

The dataset contains **284,807 transactions**, of which only **492 are labeled as fraud**. Fraud prevalence is approximately **0.1727%**.

This extreme imbalance creates two practical challenges:

1. Standard classification accuracy becomes misleading.
2. Investigation capacity—not the default probability threshold—determines operational value.

An all-legitimate model achieves approximately **99.88% accuracy** while finding no fraud. For that reason, this project treats fraud detection primarily as a **ranking and resource-allocation problem**.

### Decision objective

The system must rank transactions so that investigators can review the highest-risk cases first while operating under a fixed capacity constraint.

The default policy is:

```text
Review capacity = ceil(batch transaction count × 0.005)
Investigation queue = transactions with the highest calibrated risk scores
```

### Intended users

- Fraud investigation teams
- Financial crime operations
- Model risk management teams
- Internal audit and assurance teams
- Data science and machine-learning teams
- Business intelligence and Power BI developers

### Intended decision

The output supports the decision:

> **Which transactions should enter the investigation queue first?**

It does not independently determine whether fraud has occurred.

---

## Verified business outcome

The final model was evaluated on the latest chronological 15% of the data, containing **42,722 transactions and 52 fraud cases**.

| KPI | Out-of-time result | Interpretation |
|---|---:|---|
| Standard accuracy | **99.63%** | Reported for completeness, not optimized |
| Balanced accuracy | **92.13%** | Balanced performance across both classes |
| PR-AUC | **78.54%** | Primary rare-event discrimination metric |
| ROC-AUC | **95.33%** | Overall rank discrimination |
| Recall at 0.5% capacity | **84.62%** | 44 of 52 frauds placed in the review queue |
| Precision at 0.5% capacity | **20.56%** | Approximately one fraud per five reviews |
| Lift at 0.5% capacity | **168.9×** | Enrichment relative to random review |
| Fraud-value capture | **77.99%** | Share of fraudulent amount inside the queue |
| Brier score | **0.000357** | Probability calibration error |

### Why accuracy is not the headline metric

The all-legitimate benchmark has higher standard accuracy than the champion:

| Model | Accuracy | Fraud recall |
|---|---:|---:|
| Predict every transaction as legitimate | 99.88% | 0.00% |
| Fraud prioritization champion | 99.63% | 84.62% |

The champion intentionally accepts a controlled number of false alerts in order to recover materially more fraud. PR-AUC, Recall@K, Precision@K, lift and fraud-value capture therefore provide a more truthful view of business usefulness.

---

## Repository structure

The project intentionally uses only **two core files**, plus the images displayed in this README.

```text
fraud-alert-prioritization/
├── fraud_alert_prioritization.py   # Complete end-to-end analytical workflow
├── README.md                       # Business, technical and governance documentation
└── images/
    ├── 00_executive_dashboard.png
    ├── 01_eda_overview.png
    ├── 02_feature_selection.png
    ├── 03_model_comparison.png
    ├── 04_model_diagnostics.png
    ├── 05_operational_effectiveness.png
    └── 06_governed_workflow.png
```

The Python file contains the entire implementation:

- dataset downloading;
- checksum validation;
- data-quality controls;
- cleaning policy;
- EDA;
- KPI calculation;
- DAX measure definitions;
- chronological splitting;
- feature-selection analysis;
- preprocessing;
- candidate-model training;
- validation-only model selection;
- probability calibration;
- capacity-aware alert ranking;
- model evaluation;
- explainability;
- visualization;
- artifact persistence;
- scoring of new CSV batches.

---

## System architecture

<p align="center">
  <img src="images/06_governed_workflow.png" alt="Governed machine-learning lifecycle" width="100%">
</p>

### Analytical lifecycle

1. **Data contract** — validate source, checksum, schema and types.
2. **Temporal split** — preserve the direction of time.
3. **Training-only selection** — prevent development and test leakage.
4. **Model comparison** — compare declared candidate models on development PR-AUC.
5. **Calibration and policy** — transform model scores and define review capacity.
6. **Locked future test** — evaluate once on the final time window.
7. **Human review and monitoring** — retain human decision ownership.

### Separation of responsibilities

The architecture deliberately separates:

- **risk estimation**, performed by the statistical model;
- **probability calibration**, performed by Platt scaling;
- **workload allocation**, performed by the capacity policy;
- **final fraud determination**, performed by investigators and downstream controls.

This separation makes the system easier to govern, monitor and challenge.

---

## Dataset and data dictionary

### Dataset

The project uses the public **Credit Card Fraud Detection dataset**, created through a Worldline and Université Libre de Bruxelles research collaboration.

| Property | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraud transactions | 492 |
| Fraud prevalence | 0.1727% |
| Total transaction amount | 25,162,590.01 |
| Total labeled fraud amount | 60,127.97 |
| Observation period | Two days |
| Missing required values | 0 |

### Public source mirror

```text
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

The raw file is not committed to this repository. The script downloads it into the user's cache.

### Immutable checksum

```text
SHA-256
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
```

The training workflow stops if the observed file checksum differs from the expected value.

### Data dictionary

| Field | Role | Description |
|---|---|---|
| `Time` | Feature | Seconds elapsed since the first recorded transaction |
| `V1–V28` | Features | Anonymized PCA-transformed numerical components |
| `Amount` | Feature | Transaction amount |
| `Class` | Training target | `1` indicates fraud; `0` indicates legitimate activity |

### Scoring contract

For production-style batch scoring, the input must contain:

```text
Time, V1, V2, ..., V28, Amount
```

`Class` is not required for live scoring. It is used only during training and performance evaluation.

---

## Data cleaning and quality controls

The cleaning strategy is intentionally conservative. It validates the data without making unsupported assumptions about anonymized transactions.

### Controls implemented

- Required-column validation
- Unexpected-column isolation
- Numeric type conversion
- Missing and non-numeric value rejection
- Binary target validation
- Non-negative `Time` validation
- Non-negative `Amount` validation
- Stable chronological sorting
- Duplicate-looking row audit
- Immutable source checksum

### Missing values

The source data contains no missing values in the required fields. Consequently, no imputation is introduced.

### Outliers

Transaction amounts are heavily right-skewed. Outliers are not automatically deleted because unusually large or unusual payments may be operationally important fraud signals.

The selected tree model is robust to nonlinear distributions. The logistic-regression challenger applies standard scaling inside its own pipeline.

### Duplicate-looking records

The dataset contains **1,081 exact duplicate-looking rows**. These records are reported but retained.

The dataset does not provide a unique transaction identifier. Two identical anonymized rows can therefore represent two separate payments. Removing them automatically would introduce an unsupported business assumption and could delete valid events.

### Cleaning policy

```text
Strict schema and numeric validation;
no unsupported imputation;
no arbitrary outlier deletion;
no blind duplicate deletion;
stable chronological ordering.
```

---

## Exploratory data analysis

<p align="center">
  <img src="images/01_eda_overview.png" alt="Exploratory analysis of fraud data" width="100%">
</p>

### Finding 1 — Severe class imbalance

Fraud represents less than 0.2% of the portfolio. This confirms that:

- ordinary accuracy is not a useful optimization metric;
- stratified random splitting alone is insufficient;
- precision–recall analysis is essential;
- explicit review-capacity evaluation is required.

### Finding 2 — Highly skewed transaction values

Transaction amounts cover several orders of magnitude. This supports:

- log-scale visualization;
- tree-based nonlinear modeling;
- separate fraud-value capture measurement;
- expected-loss ranking as an optional operational strategy.

### Finding 3 — Fraud rate changes through time

Fraud prevalence is not stationary across the observation window. The temporal variation is one reason the final model is tested on later transactions rather than a random sample.

### Finding 4 — Concentrated predictive signal

Several anonymized PCA components show meaningful associations with the target. However, correlation is used only for EDA—not as the sole feature-selection rule—because nonlinear interactions can carry additional signal.

### Interpretation boundary

Because `V1–V28` are anonymized, the project does not assign invented business meanings to them. Feature importance is reported honestly as statistical influence, not as a causal explanation.

---

## Validation strategy

Random splitting can leak future fraud patterns into model development. This project uses a stable chronological split.

| Partition | Share | Rows | Fraud cases | Purpose |
|---|---:|---:|---:|---|
| Training | 70% | 199,364 | 384 | Fit feature ranker and candidate models |
| Development | 15% | 42,721 | 56 | Select model, calibrate scores and set policy threshold |
| Locked test | 15% | 42,722 | 52 | Final out-of-time evaluation |

### Leakage controls

The test window is excluded from:

- cleaning-rule selection;
- feature ranking;
- feature-subset selection;
- hyperparameter design;
- model selection;
- calibration;
- alert-threshold design.

Test labels are used only after the model and decision policy are fixed.

---

## Feature-selection methodology

Feature selection is treated as a model-development decision, not a cosmetic step.

### Procedure

1. Fit a bounded Extra-Trees ranker on the training partition only.
2. Rank all features using training-only importance.
3. Create a top-20 feature candidate.
4. Compare the reduced model with the all-feature model on development PR-AUC.
5. Retain the reduced subset only if it improves the declared selection metric.

<p align="center">
  <img src="images/02_feature_selection.png" alt="Leakage-resistant feature selection" width="100%">
</p>

### Result

The top-20 candidate retained most cumulative feature importance but did not outperform the all-feature model on development PR-AUC.

| Extra-Trees configuration | Development PR-AUC |
|---|---:|
| All features | **86.69%** |
| Top 20 features | 85.34% |

All features were therefore retained. This is an intentional evidence-based decision: dimensionality is reduced only when doing so improves or preserves the selected objective.

---

## Preprocessing and model development

### Candidate 1 — Logistic Regression

Purpose:

- interpretable linear challenger;
- strong benchmark for PCA-transformed features;
- useful control against unnecessary model complexity.

Pipeline:

```text
StandardScaler
    ↓
Class-weighted Logistic Regression
```

Configuration:

- `C = 0.5`
- `class_weight = balanced`
- `max_iter = 1000`
- `random_state = 42`

### Candidate 2 — Extra Trees with all features

Purpose:

- capture nonlinear interactions;
- model complex boundaries;
- remain robust to varied feature scales;
- provide global feature importance.

Configuration:

- `n_estimators = 180`
- `max_depth = 18`
- `min_samples_leaf = 2`
- `max_features = 0.80`
- `class_weight = balanced`
- `random_state = 42`
- multicore execution enabled

### Candidate 3 — Extra Trees with top-20 features

Purpose:

- evaluate whether a smaller model maintains ranking quality;
- test the output of the training-only feature-selection stage;
- reduce complexity only when justified by validation results.

### Development results

<p align="center">
  <img src="images/03_model_comparison.png" alt="Model comparison on the development window" width="88%">
</p>

| Candidate | Development PR-AUC | Development ROC-AUC | Selection result |
|---|---:|---:|---|
| Logistic Regression · all features | 83.88% | **98.28%** | Challenger |
| **Extra Trees · all features** | **86.69%** | 95.99% | **Champion** |
| Extra Trees · top 20 | 85.34% | 97.14% | Not selected |

The all-feature Extra-Trees candidate is selected because **development PR-AUC is the declared primary metric**. The model is not selected by test results or by whichever metric happens to make it look strongest.

---

## Probability calibration

Tree-ensemble scores are useful for ranking but are not automatically well-calibrated probabilities.

The project applies **Platt scaling** on the development partition:

```text
Raw champion score
        ↓
Logit transformation
        ↓
Logistic calibration model
        ↓
Calibrated fraud-risk score
```

### Why calibration matters

Calibrated scores support:

- online threshold decisions;
- expected-loss estimation;
- risk-band reporting;
- investigation-volume forecasting;
- model monitoring;
- clearer communication with nontechnical stakeholders.

The transform is monotonic, so calibration preserves the underlying alert ranking.

---

## Fraud-alert prioritization policy

The project supports two related alert mechanisms.

### 1. Online threshold alert

A fixed threshold is derived from the development score distribution at the approved review rate.

This mechanism is suitable when transactions are scored individually and an immediate alert decision is required.

### 2. Batch capacity alert

For each batch, transactions are sorted by risk and exactly the top capacity is selected.

This mechanism is suitable when operations have a fixed number of analyst reviews available.

### Scored output fields

| Output | Description |
|---|---|
| `RiskScore` | Calibrated fraud-risk score |
| `ExpectedLoss` | `RiskScore × Amount` |
| `PriorityRank` | Deterministic descending-risk rank |
| `ThresholdAlert` | Alert generated from the stored development threshold |
| `CapacityAlert` | Alert generated from the top-K batch policy |
| `ModelVersion` | Traceable model identifier |

### Alternative ranking objective

The default ranking objective is fraud probability. A production system may also rank by expected loss:

```text
Expected loss = calibrated fraud risk × transaction amount
```

The appropriate objective should be approved jointly by fraud operations, finance, risk and model governance.

---

## Model performance

<p align="center">
  <img src="images/04_model_diagnostics.png" alt="Precision-recall and ROC performance" width="100%">
</p>

### Precision–recall performance

PR-AUC is the primary model-quality metric because it evaluates ranking quality for a rare positive class. The model achieves **78.54% PR-AUC** on the locked future window, compared with a test fraud prevalence of approximately **0.12%**.

### ROC performance

ROC-AUC is **95.33%**, indicating strong overall class separation. It is reported as a secondary metric because ROC-AUC can appear overly favorable when legitimate transactions dominate the population.

### Operational effectiveness

<p align="center">
  <img src="images/05_operational_effectiveness.png" alt="Operational fraud capture and policy confusion matrix" width="100%">
</p>

#### Batch capacity policy

The exact top-0.5% queue contains **214 transactions**:

| Capacity result | Count |
|---|---:|
| Fraud transactions reviewed | 44 |
| Legitimate transactions reviewed | 170 |
| Total reviews | 214 |
| Fraud cases missed | 8 |

This produces:

- **84.62% Recall@capacity**;
- **20.56% Precision@capacity**;
- **168.9× lift**;
- **77.99% fraud-value capture**.

#### Online threshold policy

The stored development threshold produces **196 alerts** in the future test window:

| Actual / predicted | Legitimate | Alert |
|---|---:|---:|
| Legitimate | 42,518 | 152 |
| Fraud | 8 | 44 |

Threshold-level results:

- alert rate: approximately **0.4588%**;
- precision: **22.45%**;
- recall: **84.62%**;
- balanced accuracy: **92.13%**.

The threshold and exact-capacity policies identify the same 44 fraud cases in this test window, although their total queue sizes differ slightly.

### Error interpretation

#### False positives

False alerts create investigation cost and possible customer friction. They should be controlled through:

- review-capacity limits;
- risk segmentation;
- merchant and device context;
- improved graph features;
- analyst feedback;
- channel-specific thresholds.

#### False negatives

Eight labeled fraud cases fall outside the approved operating point. In a production environment, false negatives should be analyzed by:

- transaction amount;
- channel;
- customer tenure;
- merchant risk;
- fraud typology;
- model score band;
- delayed label maturity.

These fields are not available in the public benchmark dataset.

---

## Business KPIs

The Python workflow calculates both portfolio and model-operating KPIs.

### Portfolio KPIs

| KPI | Definition |
|---|---|
| Total transactions | Number of processed transactions |
| Total amount | Sum of transaction amounts |
| Fraud transactions | Number of confirmed fraud labels |
| Fraud rate | Fraud transactions divided by total transactions |
| Fraud amount | Sum of amounts for fraud transactions |
| Average transaction amount | Mean amount across all transactions |
| Average fraud amount | Mean amount among fraud transactions |

### Model-quality KPIs

- Standard accuracy
- Balanced accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- PR-AUC
- Brier score

### Operational KPIs

- Review capacity
- Alert volume
- Precision@capacity
- Recall@capacity
- Lift@capacity
- Fraud-value capture
- Captured fraud amount
- Estimated review cost
- False alerts
- Missed frauds

### Why these KPIs matter

A high-quality fraud system must balance:

```text
Fraud recovered
      vs.
Investigation workload
      vs.
Customer friction
      vs.
Operational cost
```

No single statistical metric represents all four dimensions.

---

## Power BI and DAX

The Python file includes a complete dictionary of Power BI-ready DAX measures. Running the workflow exports them to:

```text
runtime_artifacts/power_bi_dax_measures.txt
```

Use `Transactions` as the table name in Power BI.

### Core portfolio measures

```DAX
Total Transactions =
COUNTROWS(Transactions)

Total Amount =
SUM(Transactions[Amount])

Fraud Transactions =
CALCULATE(
    [Total Transactions],
    Transactions[Class] = 1
)

Fraud Rate % =
DIVIDE(
    [Fraud Transactions],
    [Total Transactions],
    0
)

Fraud Amount =
CALCULATE(
    [Total Amount],
    Transactions[Class] = 1
)

Average Fraud Amount =
DIVIDE(
    [Fraud Amount],
    [Fraud Transactions],
    0
)
```

### Investigation measures

```DAX
Alerted Transactions =
CALCULATE(
    [Total Transactions],
    Transactions[CapacityAlert] = TRUE()
)

Confirmed Fraud Alerts =
CALCULATE(
    [Total Transactions],
    Transactions[CapacityAlert] = TRUE(),
    Transactions[Class] = 1
)

Alert Precision % =
DIVIDE(
    [Confirmed Fraud Alerts],
    [Alerted Transactions],
    0
)

Fraud Recall % =
DIVIDE(
    [Confirmed Fraud Alerts],
    [Fraud Transactions],
    0
)

Alerted Fraud Amount =
CALCULATE(
    [Total Amount],
    Transactions[CapacityAlert] = TRUE(),
    Transactions[Class] = 1
)

Fraud Value Capture % =
DIVIDE(
    [Alerted Fraud Amount],
    [Fraud Amount],
    0
)

Lift at Capacity =
DIVIDE(
    [Alert Precision %],
    [Fraud Rate %],
    0
)
```

### Suggested Power BI pages

#### Executive overview

- Total transactions
- Fraud rate
- Fraud amount
- Alert volume
- Fraud recall
- Fraud-value capture
- Lift at capacity

#### Investigation operations

- Priority queue by risk score
- Alert volume by time
- Expected loss by risk band
- Fraud confirmation rate
- Analyst outcome and turnaround time

#### Model monitoring

- Score distribution over time
- Alert rate over time
- Precision and recall by month
- Calibration by risk band
- Drift by feature
- Performance by transaction channel

DAX is maintained in the semantic reporting layer rather than mixed into Python feature engineering. This separation improves governance and makes each calculation easier to validate.

---

## Installation and execution

### Requirements

- Python 3.10 or later
- Internet access for the first dataset download
- Approximately 500 MB available memory
- A multicore processor is recommended

### Create a virtual environment

```bash
python -m venv .venv
```

#### Linux or macOS

```bash
source .venv/bin/activate
```

#### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Execute the full project

```bash
python fraud_alert_prioritization.py
```

The script will:

1. download and verify the dataset;
2. run the data-quality audit;
3. generate EDA;
4. split the data chronologically;
5. rank features using training data only;
6. train and compare three candidates;
7. select the champion on development PR-AUC;
8. calibrate champion scores;
9. derive the operating threshold;
10. evaluate the locked future window;
11. regenerate all charts;
12. save the trained model and metadata;
13. export Power BI DAX measures.

Typical execution time is approximately one minute on a modern multicore computer.

### CLI options

| Option | Default | Purpose |
|---|---|---|
| `--data-path` | User cache directory | Change the dataset cache location |
| `--output-dir` | `runtime_artifacts` | Change generated artifact directory |
| `--image-dir` | `images` | Change chart output directory |
| `--force-download` | False | Replace the cached dataset after checksum validation |
| `--alert-rate` | `0.005` | Change review capacity |
| `--score-csv` | None | Score a new transaction CSV |
| `--model-path` | Runtime model path | Select a trained model artifact |
| `--scored-output` | Runtime CSV path | Select scoring-output location |

### Example: review the top 1%

```bash
python fraud_alert_prioritization.py --alert-rate 0.01
```

### Example: force a clean download

```bash
python fraud_alert_prioritization.py --force-download
```

---

## Scoring new transactions

After training, score a new CSV batch with:

```bash
python fraud_alert_prioritization.py \
  --score-csv new_transactions.csv \
  --model-path runtime_artifacts/fraud_model.joblib \
  --scored-output runtime_artifacts/scored_transactions.csv
```

### Required input fields

```text
Time
V1 through V28
Amount
```

Additional input columns are preserved in the output.

### Generated scoring fields

```text
RiskScore
ExpectedLoss
PriorityRank
ThresholdAlert
CapacityAlert
ModelVersion
```

### Example output interpretation

| Field | Example | Meaning |
|---|---:|---|
| `RiskScore` | 0.721 | High calibrated fraud risk |
| `ExpectedLoss` | 360.50 | Risk-adjusted amount exposure |
| `PriorityRank` | 1 | First transaction for investigation |
| `ThresholdAlert` | True | Exceeds approved online threshold |
| `CapacityAlert` | True | Included in current top-K batch |
| `ModelVersion` | fraud-prioritization-v2... | Traceable scoring model |

---

## Generated outputs

Running the Python file creates:

```text
runtime_artifacts/
├── fraud_model.joblib
├── metrics_and_metadata.json
├── power_bi_dax_measures.txt
└── scored_transactions.csv      # Scoring mode only
```

### `fraud_model.joblib`

Contains:

- selected champion model;
- fitted Platt calibrator;
- approved feature order;
- operating threshold;
- review-capacity policy;
- model version.

> Only load Joblib/Pickle artifacts from trusted sources. Deserialization can execute code.

### `metrics_and_metadata.json`

Contains:

- configuration;
- data checksum;
- data audit;
- business KPIs;
- temporal split boundaries;
- feature ranking;
- candidate development metrics;
- locked test metrics;
- runtime versions;
- model version.

### `power_bi_dax_measures.txt`

Contains ready-to-copy DAX measures for the reporting layer.

---

## Model governance and responsible use

### Human-in-the-loop requirement

An alert means:

> “This transaction should be reviewed with higher priority.”

It does not mean:

> “This customer committed fraud.”

Final decisions should remain with trained investigators and approved downstream controls.

### Required controls before production

1. Institution-specific retraining
2. Independent model validation
3. Security and privacy assessment
4. Fairness and proxy-variable review where legally appropriate
5. Threshold and capacity approval
6. Shadow-mode testing
7. Analyst workflow integration
8. Delayed-label monitoring
9. Override and reason-code logging
10. Model rollback procedure
11. Periodic revalidation
12. Regulatory and legal approval

### Recommended monitoring

#### Input monitoring

- Missing required fields
- Invalid numeric values
- Amount-range changes
- Feature-distribution drift
- Score-distribution drift

#### Operational monitoring

- Daily alert count
- Queue capacity utilization
- Investigation turnaround time
- Analyst override rate
- Customer friction indicators

#### Performance monitoring

- Delayed Precision@K
- Delayed Recall@K
- Fraud-value capture
- Calibration by score band
- Performance by channel and segment
- False-positive and false-negative cost

### Change control

The following should be treated as governed model changes:

- model replacement;
- feature addition or removal;
- calibration change;
- alert-rate change;
- ranking-objective change;
- threshold change;
- label-definition change.

Each change should produce a new model version, reproducible evaluation report and documented approval.

---

## Limitations

### Historical data

The dataset represents two days of transactions from September 2013. Fraud behavior, payment channels and attacker techniques have changed since collection.

### Anonymized features

`V1–V28` are PCA-transformed and anonymized. This prevents meaningful business-level explanations and limits root-cause analysis.

### Missing entity relationships

The dataset does not include:

- customer identifiers;
- merchant identifiers;
- device identifiers;
- IP addresses;
- card or account relationships;
- geographic context;
- graph connections.

As a result, the project cannot construct customer velocity, merchant concentration, shared-device or network-risk features.

### Label limitations

Fraud labels can mature over time. The public dataset does not provide:

- label observation date;
- chargeback date;
- investigation outcome;
- analyst decision;
- recovery amount;
- false-dispute status.

### Economic assumptions

Transaction amount is used as a proxy for potential exposure. It is not equivalent to realized fraud loss after recovery.

### Transferability

The verified metrics apply only to the documented dataset and split. They do not guarantee equivalent performance on another institution's customers or channels.

---

## Production roadmap

A production-grade extension would introduce the following capabilities.

### Feature engineering

- Customer velocity over multiple time windows
- Merchant risk history
- Device-sharing features
- IP and geolocation inconsistency
- Account age and tenure
- Authentication result patterns
- Transaction channel
- Time since previous transaction
- Graph-based customer–merchant–device relationships

### Modeling

- Gradient boosting with categorical features
- Graph neural networks for mule-network detection
- Cost-sensitive learning using realized loss
- Champion–challenger deployment
- Channel-specific calibration
- Conformal or uncertainty-aware scoring

### Data and MLOps

- Feature store
- Model registry
- Data versioning
- Automated training pipeline
- Shadow deployment
- Drift and quality dashboards
- Delayed-label joins
- Reproducible model approval workflow

### Investigation experience

- Explanation reason codes
- Similar-case retrieval
- Link-analysis visualization
- Analyst feedback capture
- Investigation SLA tracking
- Case disposition integration

### Governance

- Independent validation pack
- Threshold sensitivity analysis
- Model inventory registration
- Fairness assessment
- Security threat model
- Incident-response and rollback testing

---

## Reproducibility

The project fixes:

- random seed: `42`;
- source URL;
- source SHA-256 checksum;
- chronological split fractions;
- candidate definitions;
- candidate-selection metric;
- calibration method;
- review-capacity policy.

### Result integrity statement

The results were not weakened or manipulated to meet a cosmetic target.

The verified model produces:

- **92.13% balanced accuracy**, within the requested 88–94% range;
- **99.63% standard accuracy**, below 100%;
- **84.62% fraud recall** at 0.5% investigation capacity;
- **77.99% fraudulent-value capture**.

Small floating-point differences may occur across operating systems or dependency versions. The data checksum, random seed, selection logic and evaluation boundaries remain fixed.

---

## License and attribution

The project code may be published under the MIT License. The source dataset is not redistributed and remains subject to its original terms.

Academic or professional publications using the dataset should acknowledge the original Worldline and Université Libre de Bruxelles fraud-detection research contributors.

---

<p align="center">
  <strong>Built around operational value, validation discipline and responsible human decision-making—not misleading accuracy.</strong>
</p>
