# Predictive Customer Churn Analysis — Data Science Capstone

## Project question
Can customer attributes and service-interaction signals predict subscription churn, and how can a business use risk scores to prioritize retention actions?

## Important data note
The included 6,000-row dataset is **synthetic and generated for education** using a documented probabilistic mechanism. It is not collected from a real company, does not represent real customers, and cannot establish real-world churn rates or causal effects. This capstone demonstrates a reproducible workflow; production use requires approved, representative, legally obtained customer data and external validation.

## Repository structure
```text
customer_churn_capstone/
├── data/raw/customer_churn_synthetic.csv
├── src/generate_data.py
├── src/train.py
├── models/best_model.joblib
├── models/decision_threshold.json
├── results/model_metrics.csv
├── results/permutation_importance.csv
├── figures/
├── reports/Customer_Churn_Research_Whitepaper.pdf
├── requirements.txt
└── README.md
```

## Reproduce
1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Regenerate data: `python src/generate_data.py`
4. Train/evaluate: `python src/train.py`

The random seed is fixed at 42. The workflow uses a stratified 65% train / 15% validation / 20% test split. The validation split selects an F1-oriented classification threshold; the held-out test split is used for final reporting.

## Methods
- Numeric missing-value imputation and standardization.
- Categorical imputation and one-hot encoding.
- Logistic Regression, Random Forest, and HistGradientBoosting.
- Metrics: accuracy, precision, recall, F1, ROC-AUC and average precision (PR-AUC).
- Permutation importance on held-out test data.

## Interpretation and business use
Use model scores to prioritize human-reviewed retention outreach, not to automatically deny services or impose penalties. Evaluate intervention lift with a randomized controlled experiment where feasible. Monitor drift, calibration, subgroup error rates, and customer outcomes.

## Limitations
Synthetic data; simplified features and label-generation process; no temporal validation; no real intervention outcome; no causal inference; no external benchmark; performance is illustrative only. Feature importance is associational, not causal.

## Ethical and operational safeguards
Minimize data, obtain lawful consent/authority, restrict access, document retention, assess fairness, provide human oversight and appeal paths, and avoid using sensitive/proxy attributes for adverse decisions. Conduct security and privacy review before deployment.
