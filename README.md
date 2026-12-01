# Bank Marketing Campaign Prediction

## Problem Statement
A bank wants to make its telemarketing campaigns more effective. Given a client's personal and campaign
information, predict whether the client will subscribe to a term deposit (target `y`: yes/no).
This is a binary classification problem on 45,211 records with 16 input features.

## Approach
1. **Data understanding and preprocessing:** inspected the data (semicolon-separated CSV, no nulls, "unknown"
   used as a hidden missing value), removed duplicates (none found), EDA, outlier capping, encoding, scaling and
   a stratified 80/20 split (the target is imbalanced: about 11.7% "yes").
2. **Model building:** compared Logistic Regression (baseline), Decision Tree, Random Forest, SVM and Naive Bayes
   using accuracy, precision, recall, F1 and confusion matrices, with a train-vs-test overfitting check.
3. **Optimization:** engineered features (total loans, duration per campaign, balance per age, age groups),
   selected features with correlation, feature importance and RFE, and tuned a Random Forest with
   RandomizedSearchCV (scored on F1).
4. **Deployment:** one scikit-learn pipeline (preprocessing + model) served through a Streamlit app, with
   prediction logging.

## Results (test data)
| Metric | Final tuned Random Forest |
|---|---|
| Accuracy | 0.885 |
| Precision | 0.507 |
| Recall | 0.756 |
| F1 (class yes) | 0.607 |

Best parameters: `{'n_estimators': 200, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': None, 'class_weight': 'balanced'}`

Note: `duration` (call length) is only known after a call, so it helps analysis but not choosing whom to call.

Evaluation note: results come from a stratified 80/20 split of the training file. The separate test file
overlaps completely with the training data, so it was not used for evaluation. The Random Forest was
chosen from the Sprint 2 test-set scores, so the final numbers are slightly optimistic.

## How to Run
```
pip install -r requirements.txt
python src/train.py          # retrains and saves models/model.pkl (uses data/bank.csv)
streamlit run app/app.py     # starts the web app
```

## Project Structure
`data/` dataset, `notebooks/` analysis notebook, `src/` preprocessing, training and prediction code,
`models/` saved model and config, `app/` Streamlit app, `logs/` prediction log.
