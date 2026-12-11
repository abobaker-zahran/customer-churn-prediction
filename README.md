# Telco Customer Churn Prediction

Predicts which telecom customers are likely to leave, shows what drives churn, and estimates the business value of a retention campaign.

**Live demo:** [telco-churn-risk-app.streamlit.app](https://telco-churn-risk-app.streamlit.app/)

## Key results

| Metric (held-out test set, 1,407 customers) | Value |
|---|---|
| ROC-AUC | 0.838 |
| Recall (customers who left) at threshold 0.5 | 0.80 |
| Precision (customers who left) at threshold 0.5 | 0.51 |

Accuracy is not used as the main metric: 73.4% of customers stay, so a model that predicts "nobody leaves" already scores about 73% accuracy.

## What the data says

- **Contract:** month-to-month customers churn at 42.7%, one-year at 11.3%, two-year at 2.8%.
- **Tenure:** churn is 47.7% in the first 12 months and 9.5% after 49 months.
- **Riskiest segment:** month-to-month + Fiber optic + Electronic check is about 19% of customers (1,307) with a 60.4% churn rate, roughly 42% of all churners.
- Customers who left pay more per month (median about 80 vs 65).

![Churn by category](churn_by_category.png)
![Tenure and monthly charges](churn_tenure_charges.png)

## Approach

1. **Cleaning:** `TotalCharges` is stored as text; 11 rows with blank values (all new customers with tenure 0) were removed, and `customerID` was dropped. 7,043 rows became 7,032.
2. **Duplicates:** 22 identical rows remain. They were kept on purpose: without an ID, they are most likely different customers with the same profile, and they are only 0.3% of the data.
3. **Model comparison with 5-fold stratified cross-validation on the training set only:**

   | Model | ROC-AUC | Recall | Precision |
   |---|---|---|---|
   | Logistic Regression | 0.846 | 0.802 | 0.522 |
   | Random Forest | 0.848 | 0.774 | 0.543 |

4. **Tuning:** GridSearchCV on both models. Tuned CV ROC-AUC was 0.846 for Logistic Regression and 0.8495 for Random Forest, so Random Forest was selected by that rule before looking at the test set.
5. **Final evaluation:** the test set was used once, for the selected model only (ROC-AUC 0.838).

Class imbalance (26.6% churn) is handled with `class_weight="balanced"`.

![Feature importance](feature_importance.png)

Contract type is by far the most important feature, followed by tenure, internet service and total charges. Permutation importance shows what the model relies on, not what causes churn.

## SQL analysis

The cleaned data is loaded into SQLite inside the notebook, and business questions are answered with SQL (churn by contract, churn and lost monthly revenue by tenure band, and the riskiest customer segment).

## Business impact (assumptions, not from the data)

To pick a decision threshold I assumed a retention offer costs 50 per contacted customer, succeeds 30% of the time, and a retained customer is worth 12 months of their monthly charges. Under these assumptions the best threshold is 0.35: contact 757 customers, reach 331 of the 374 who would leave, for a net benefit of about 51.5K on the test set. The curve is flat between roughly 0.3 and 0.55, so the choice is not very sensitive.

![Net benefit by threshold](threshold_net_benefit.png)

## Project structure

```
app.py                     Streamlit app
churn_analysis.ipynb       cleaning, EDA, SQL, modeling, evaluation
model/                     saved model and metadata
requirements.txt
*.png                      figures used in this README
```

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To re-run the notebook, download the dataset from Kaggle (link below) and place the CSV in the project folder. It is not included in this repository.

## Limitations

- The risk score is not an exact probability, because the model is trained with balanced class weights.
- `min_samples_leaf = 20` was at the edge of the tuning grid.
- The business numbers depend on assumed costs; real campaign data would change the best threshold.
- Total charges in the app are estimated as tenure x monthly charges.

## Tools

Python, pandas, scikit-learn, SQLite, matplotlib, seaborn, Streamlit.

## Author

**Abobaker Emad Abd Elaziz** · [GitHub](https://github.com/abobaker-zahran) · [LinkedIn](https://www.linkedin.com/in/abobaker-zahran-0a7844371)

**Data:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)