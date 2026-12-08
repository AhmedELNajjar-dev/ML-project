# Automated Loan Eligibility Prediction Using Supervised Classification Models

**Course:** Machine Learning (4th Year — 1st Term)  
**Supervised By:** Dr. Shahira  
**GitHub Repository:** https://github.com/AhmedELNajjar-dev/ML-project  

### Team Members
| # | Name (English) | الاسم (بالعربية) | Primary Role |
| :-: | :--- | :--- | :--- |
| 1 | Ahmed Mamdouh Sadeq | أحمد ممدوح صادق | Stage 1: EDA, Feature Selection, Encoding & Scaling |
| 2 | Ahmed Ibrahim Abdel-Hamid | أحمد إبراهيم عبد الحميد | Stage 2: Baseline Models (Logistic Regression & KNN) |
| 3 | Ahmed Salah Farouk | أحمد صلاح فاروق | Stage 3: Tree & Boosting Models (Decision Tree, Random Forest & XGBoost) |
| 4 | Seif El-Din Khaled Nazmy | سيف الدين خالد نظمي | Stage 4: SVM Tuning, 6-Model Benchmark & ROC Analysis |
| 5 | Mohamed Assem Ahmed | محمد عاصم أحمد | Stage 5: Streamlit Web Application & Documentation |

---

## 1. Executive Summary & Problem Statement
Financial institutions process thousands of loan applications daily and must accurately assess applicant creditworthiness while minimizing default risk. This project builds an end-to-end supervised machine learning pipeline to automate loan eligibility decisions (`loan_status`: `1` = Approved, `0` = Rejected) on a realistic North American lending dataset of **50,000 loan applications**.

Six supervised classification algorithms covered in the course—**Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Support Vector Machine (SVM)**, **Decision Tree**, **Random Forest**, and **XGBoost**—were systematically tuned using cross-validation on the training set only (preventing data leakage) and evaluated on a held-out `10,000`-row test set. **XGBoost** achieved the strongest overall performance (**92.74% accuracy**, **0.9349 F1-score**, **0.9843 ROC-AUC**) and was deployed in an interactive **Streamlit** web application.

---

## 2. Dataset Overview
* **Source:** Realistic Loan Approval Dataset | US & Canada (`data/Loan_approval_data_2025.csv`)
* **Dimensions:** `50,000` rows × `20` columns (`0` missing values, `0` duplicate rows)
* **Target Distribution:** `27,523` Approved (`55.05%`) vs. `22,477` Rejected (`44.95%`)
* **Feature Groups:**
  * **Demographics & Employment:** `age`, `occupation_status` (`Employed`, `Self-Employed`, `Student`), `years_employed`, `annual_income`
  * **Credit History:** `credit_score`, `credit_history_years`, `savings_assets`, `current_debt`, `defaults_on_file`, `delinquencies_last_2yrs`, `derogatory_marks`
  * **Loan Terms & Ratios:** `product_type` (`Credit Card`, `Personal Loan`, `Line of Credit`), `loan_intent` (6 categories), `loan_amount`, `interest_rate`, `debt_to_income_ratio`, `loan_to_income_ratio`, `payment_to_income_ratio` *(removed as redundant)*

---

## 3. Stage 1: Exploratory Data Analysis & Preprocessing
**Notebook:** `notebooks/01_eda_and_preprocessing.ipynb`

### Key Findings from EDA
1. **Credit Score Separation:** Approved applicants exhibit noticeably higher median credit scores than rejected applicants.
2. **Collinearity Discovery:** The correlation heatmap revealed that `payment_to_income_ratio` has an exact correlation of **`1.00`** with `loan_to_income_ratio`. Dropping `payment_to_income_ratio` eliminated feature redundancy without losing information.
3. **Leakage-Free Preprocessing:** `StandardScaler` was fitted exclusively on the `40,000`-row training split and then applied to the `10,000`-row test split.

#### Selected Code Cell — Encoding, Stratified Split & Scaling (`Cell 8`)
```python
# 1. Drop identifier column, redundant collinear feature (corr=1.0 with loan_to_income_ratio), and target
X = df.drop(columns=["customer_id", "payment_to_income_ratio", "loan_status"])
y = df["loan_status"]

# 2. One-Hot Encode categorical columns
cat_cols = ["occupation_status", "product_type", "loan_intent"]
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)
print(f"Encoded feature count: {X_encoded.shape[1]}")

# 3. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 4. Fit StandardScaler on training data only
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
```
**Observed Output:**
```text
Encoded feature count: 26
Train shape: (40000, 26), Test shape: (10000, 26)
```

![Target Distribution and Credit Score](report_images/01_eda_and_preprocessing_cell4_0.png)

![Approval Rate by Categorical Features](report_images/01_eda_and_preprocessing_cell5_0.png)

![Numeric Feature Correlation Heatmap](report_images/01_eda_and_preprocessing_cell6_0.png)

---

## 4. Stage 2: Baseline Models (Logistic Regression & KNN)
**Notebook:** `notebooks/02_baseline_models_logreg_knn.ipynb`

Distance-based and linear models require feature scaling, so both models were trained and tuned on `X_train_scaled` using **5-fold Cross-Validation** (`GridSearchCV` / `cross_val_score`) before a single final evaluation on `X_test_scaled`.

#### Selected Code Cell — Logistic Regression Tuning (`Cell 3`)
```python
log_grid = GridSearchCV(
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    param_grid={"C": [0.01, 0.1, 1.0, 10.0]},
    cv=5,
    scoring="f1",
    n_jobs=-1,
)
log_grid.fit(X_train, y_train)
print("Best Logistic Regression params:", log_grid.best_params_)
log_reg = log_grid.best_estimator_
logreg_metrics, logreg_pred = evaluate_model(
    f"Logistic Regression (C={log_grid.best_params_['C']})", log_reg, X_test, y_test
)
```
**Observed Output:**
```text
Best Logistic Regression params: {'C': 0.1}
=== Logistic Regression (C=0.1) ===
Accuracy: 0.8628 | Precision: 0.8819 | Recall: 0.8668 | F1-Score: 0.8743 | ROC-AUC: 0.9446
```

#### Selected Code Cell — KNN 5-Fold CV K-Sweep (`Cell 5`)
```python
k_values = [3, 5, 7, 9, 11, 15, 21]
k_scores = []

for k in k_values:
    knn_tmp = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    cv_acc = cross_val_score(knn_tmp, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1).mean()
    k_scores.append(cv_acc)
    print(f"K={k:2d} -> 5-Fold CV Accuracy: {cv_acc:.4f}")

best_k = k_values[int(pd.Series(k_scores).idxmax())]
```
**Observed Output:**
```text
K= 3 -> 5-Fold CV Accuracy: 0.8588
K= 5 -> 5-Fold CV Accuracy: 0.8640
K= 7 -> 5-Fold CV Accuracy: 0.8673
K= 9 -> 5-Fold CV Accuracy: 0.8686
K=11 -> 5-Fold CV Accuracy: 0.8703
K=15 -> 5-Fold CV Accuracy: 0.8698
K=21 -> 5-Fold CV Accuracy: 0.8686

Best K selected (via CV): 11
=== KNN (K=11) ===
Accuracy: 0.8700 | Precision: 0.8506 | Recall: 0.9266 | F1-Score: 0.8870 | ROC-AUC: 0.9471
```

![KNN 5-Fold CV Accuracy vs K](report_images/02_baseline_models_logreg_knn_cell5_7.png)

![Stage 2 Confusion Matrices](report_images/02_baseline_models_logreg_knn_cell7_0.png)

---

## 5. Stage 3: Tree-Based & Boosting Models (Decision Tree, Random Forest & XGBoost)
**Notebook:** `notebooks/03_tree_models_dt_rf.ipynb`

Tree-based models are scale-invariant and were trained on the unscaled `X_train` dataset. All hyperparameters were selected via cross-validation on `X_train` only:
* **Decision Tree:** 5-fold CV selected `max_depth=10` (Test Accuracy `0.8871`, F1 `0.8985`, ROC-AUC `0.9418`).
* **Random Forest:** 3-fold `GridSearchCV` over `n_estimators ∈ {100, 200}`, `max_depth ∈ {10, 15, 20, None}`, and `min_samples_split ∈ {2, 5}` selected `{'max_depth': 20, 'min_samples_split': 2, 'n_estimators': 200}` (Test Accuracy `0.9119`, F1 `0.9205`, ROC-AUC `0.9751`).
* **XGBoost:** 3-fold `GridSearchCV` over `n_estimators ∈ {100, 200}`, `max_depth ∈ {4, 6, 8}`, and `learning_rate ∈ {0.05, 0.1}` selected `{'learning_rate': 0.1, 'max_depth': 4, 'n_estimators': 200}`.

#### Selected Code Cell — XGBoost Tuning (`Cell 7`)
```python
xgb_grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    param_grid={
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
    },
    cv=3,
    scoring="f1",
    n_jobs=-1,
)
xgb_grid.fit(X_train, y_train)
print("Best XGBoost params:", xgb_grid.best_params_)
xgb_model = xgb_grid.best_estimator_
xgb_metrics, xgb_pred = evaluate_model("XGBoost", xgb_model, X_test, y_test)
```
**Observed Output:**
```text
Best XGBoost params: {'learning_rate': 0.1, 'max_depth': 4, 'n_estimators': 200}
=== XGBoost ===
Accuracy: 0.9274 | Precision: 0.9234 | Recall: 0.9466 | F1-Score: 0.9349 | ROC-AUC: 0.9843
```

![Random Forest Feature Importances](report_images/03_tree_models_dt_rf_cell5_2.png)

![Stage 3 Confusion Matrices](report_images/03_tree_models_dt_rf_cell9_0.png)

---

## 6. Stage 4: SVM Tuning & 6-Model Benchmark
**Notebook:** `notebooks/04_svm_tuning_and_comparison.ipynb`

`LinearSVC` was tuned via 3-fold `GridSearchCV` (`C ∈ {0.01, 0.1, 1.0, 10.0}`), selecting `C=0.1`, and wrapped in `CalibratedClassifierCV` to produce calibrated probabilities for ROC-AUC evaluation (`Accuracy: 0.8650`, `F1-Score: 0.8784`, `ROC-AUC: 0.9445`).

### Complete 6-Model Benchmark Results (10,000 Test Rows)

| Rank | Model | Uses Scaled Data | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **XGBoost** *(Selected Best)* | No | **0.9274** | **0.9234** | **0.9466** | **0.9349** | **0.9843** |
| **2** | **Random Forest** | No | 0.9119 | 0.9149 | 0.9261 | 0.9205 | 0.9751 |
| **3** | **KNN (`K=11`)** | Yes | 0.8700 | 0.8506 | 0.9266 | 0.8870 | 0.9471 |
| **4** | **Logistic Regression (`C=0.1`)** | Yes | 0.8628 | 0.8819 | 0.8668 | 0.8743 | 0.9446 |
| **5** | **SVM (`LinearSVC, C=0.1`)** | Yes | 0.8650 | 0.8709 | 0.8861 | 0.8784 | 0.9445 |
| **6** | **Decision Tree (`depth=10`)** | No | 0.8871 | 0.8892 | 0.9081 | 0.8985 | 0.9418 |

![6-Model Benchmark Comparison](report_images/04_svm_tuning_and_comparison_cell6_0.png)

![ROC Curve Comparison Across All 6 Classifiers](report_images/04_svm_tuning_and_comparison_cell7_0.png)

---

## 7. Stage 5: Interactive Deployment (`app.py`)
The exported winner (`models/best_model.joblib` — **XGBoost**) is served through a **Streamlit** web interface (`streamlit run app.py`). When an applicant's profile is submitted:
1. `debt_to_income_ratio` and `loan_to_income_ratio` are computed automatically from income, current debt, and requested loan amount.
2. Categorical fields (`occupation_status`, `product_type`, `loan_intent`) are one-hot encoded and aligned to the exact `26` training columns via `feature_columns.json`.
3. `best_model_info.json` is checked to determine whether scaling is required (`uses_scaled: false` for XGBoost).
4. The app displays the final decision (**Approved** or **Rejected**) along with the predicted approval probability.

---

## 8. Conclusion
1. **Gradient Boosting Outperforms Linear & Single-Tree Baselines:** **XGBoost** (`0.9843` ROC-AUC, `92.74%` accuracy) and **Random Forest** (`0.9751` ROC-AUC, `91.19%` accuracy) significantly outperformed Logistic Regression, SVM, KNN, and a single Decision Tree because lending decisions rely on non-linear thresholds and interactions (e.g., credit score combined with debt-to-income ratio and prior defaults).
2. **Rigorous ML Hygiene:** Removing the collinear `payment_to_income_ratio`, fitting `StandardScaler` on training data only, and tuning all hyperparameters via cross-validation on `X_train` ensured unbiased, reproducible evaluation.
