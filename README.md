[loan_default_risk_prediction_readme.md](https://github.com/user-attachments/files/36844797/loan_default_risk_prediction_readme.md)
# Loan Default Risk Prediction Engine

An end-to-end machine learning project that predicts the probability of loan default and supports credit approval decisions (**Approve** vs. **Reject**) using **LightGBM**, **SMOTE**, **probability calibration**, and **cost-sensitive threshold optimization**.

---

## 📌 Project Overview

In credit risk assessment, failing to identify a defaulting borrower (False Negative) is typically much more costly than rejecting a reliable borrower (False Positive). This project addresses that challenge by combining:

- **Financial Feature Engineering** to capture borrower repayment capacity and debt pressure.
- **Imbalanced Learning (`SMOTE` + `class_weight='balanced'`)** applied safely inside the training pipeline to prevent data leakage.
- **Probability Calibration (`CalibratedClassifierCV`)** with 5-fold sigmoid scaling to produce more reliable default probabilities.
- **Business-Oriented Threshold Optimization** that selects the decision cutoff maximizing a custom profit/loss objective function rather than relying on a fixed `0.5` threshold.
- **Model Serialization (`joblib`)** to save and reuse the trained pipeline, threshold, and feature names for new client inference.

---

## 📂 Repository Contents

| File | Description |
| :--- | :--- |
| `model_2.ipynb` | Main Jupyter Notebook containing the `LoanPredictorV2` class, training/evaluation pipeline, model saving, and client inference examples. |
| `loan_data_2.csv` | Dataset containing borrower demographic, financial, credit, and loan attributes with the target column `Default` (`1` = Default, `0` = Non-default). |
| `README.md` | Project documentation and usage guide. |

---

## 📊 Dataset Summary

- **Records:** `255,347` loan applications
- **Columns:** `18` (`LoanID`, financial/demographic/credit features, and target `Default`)
- **Target Distribution:**
  - `Default = 0` (Non-default): `225,694`
  - `Default = 1` (Default): `29,653`

### Key Input Features
- **Demographics:** `Age`, `Education`, `MaritalStatus`, `HasDependents`
- **Employment Profile:** `Income`, `MonthsEmployed`, `EmploymentType`
- **Credit History:** `CreditScore`, `NumCreditLines`, `DTIRatio`, `HasMortgage`, `HasCoSigner`
- **Loan Structure:** `LoanAmount`, `InterestRate`, `LoanTerm`, `LoanPurpose`

---

## ⚙️ Feature Engineering

Inside `LoanPredictorV2.engineer_features()`, the notebook drops `LoanID`, encodes binary flags (`HasMortgage`, `HasDependents`, `HasCoSigner`) from `Yes`/`No` to `1`/`0`, and generates four domain-specific features (using `eps = 1e-6` to prevent division by zero):

| Engineered Feature | Formula | Purpose |
| :--- | :--- | :--- |
| `Income_per_Loan` | `Income / (LoanAmount + eps)` | Measures borrower income coverage relative to loan size. |
| `DTI_x_Rate` | `DTIRatio * InterestRate` | Captures compounded debt-to-income and interest rate pressure. |
| `Monthly_Repayment` | `LoanAmount / (LoanTerm + eps)` | Approximates monthly principal installment burden. |
| `Debt_Service_Ratio` | `Monthly_Repayment / (Income / 12 + eps)` | Compares estimated monthly repayment to monthly income. |

---

## 🏗️ Machine Learning Pipeline

The `LoanPredictorV2` class implements the following workflow:

1. **Train/Test Split:** Stratified `80/20` split (`random_state=42`) to preserve class proportions.
2. **Preprocessing (`ColumnTransformer`):**
   - Numeric features: `SimpleImputer(strategy="median")` + `StandardScaler()`
   - Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
3. **Class Balancing:** `SMOTE(sampling_strategy=0.3, random_state=42)` inside `imblearn.pipeline.Pipeline`.
4. **Classifier:** `lightgbm.LGBMClassifier` with:
   - `n_estimators=1000`
   - `learning_rate=0.02`
   - `num_leaves=31`
   - `max_depth=7`
   - `class_weight="balanced"`
   - `subsample=0.8`, `colsample_bytree=0.8`
5. **Calibration:** `CalibratedClassifierCV(estimator=base_pipeline, method="sigmoid", cv=5)`.
6. **Threshold Optimization:** Searches 100 thresholds between `0.1` and `0.8` to maximize:

   $$\text{Profit} = (TN \times 100) + (TP \times 50) - (FP \times 60) - (FN \times 600)$$

7. **Evaluation Metrics:** `ROC-AUC`, `PR-AUC` (`average_precision_score`), and `classification_report`.
8. **Model Saving:** Saves `full_pipeline`, `threshold`, and `features` into a single `joblib` artifact (`loan_model`).

---

## 🛠️ Installation & Requirements

Clone the repository and install the required Python packages:

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install numpy pandas scikit-learn imbalanced-learn lightgbm joblib jupyter
```

---

## 🚀 How to Run

1. Open `model_2.ipynb` in Jupyter Notebook or VS Code.
2. **Update file paths** before running:
   - In the training cell, update `PATH` to point to `loan_data_2.csv` (e.g., `PATH = r"loan_data_2.csv"`).
   - In the inference cell, update the `joblib.load(...)` path to match where `loan_model` is saved (e.g., `joblib.load("loan_model")`).
3. **Run all cells in order** from Cell 1 to the end so that `LoanPredictorV2` is defined and trained before saving and inference.

---

## 🧪 Example Inference Output

The notebook includes sample borrower profiles (`ultra_good_customer`, `good_customer`, `bad_customer`) to demonstrate inference. For the saved output on `ultra_good_customer`:

- **Annual Income:** `$250,000` | **Loan Amount:** `$10,000` | **Credit Score:** `840` | **DTI Ratio:** `0.05`
- **Output:**
  ```text
  Risk Probability: 2.94%
  Decision: Approve (Low Risk)
  ```

> **Note:** `2.94%` is the predicted probability of default for that specific borrower profile, not the overall accuracy of the model.

---

## ⚠️ Notes & Limitations

- The profit/loss weights in `optimize_threshold()` are illustrative educational assumptions, not verified banking figures.
- Threshold tuning is currently performed on the test set (`X_test`, `y_test`); for production use, split out a dedicated validation set before evaluating on an untouched test set.
- `very_bad_customer` in the notebook currently mirrors the values of `bad_customer`.
- This project is intended for **educational and data mining demonstration purposes** and is not a production credit decisioning system.

---

## 👥 Project Team & Supervision

- **Course:** Data Mining Final Project
- **Academic Supervisor:** Dr. Alaa Al-Shdefat
- **Team Members:**
  - Omar Ibrahim Al-Azzam
  - Ahmad Hussam Al-Barqawi
  - Ammar Mohammad Al-Omari
  - Sofian Ali Kheder
  - Saleh Ali Bani Ahmad
