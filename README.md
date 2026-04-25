# 🏦 CreditWise Loan Approval System

A machine learning–powered loan eligibility prediction web app built with **Streamlit**. Three classifiers — Logistic Regression, K-Nearest Neighbors, and Gaussian Naive Bayes — were trained and compared. **Naive Bayes emerged as the best model** and was deployed to power the app, which gives applicants an instant loan approval or rejection decision along with probability scores.

---

## 📸 App Preview

The app features a clean, banking-grade UI with three input sections — Personal Information, Financial Information, and Loan Information — followed by an instant prediction result with approval/rejection probability pills.

---

## 📁 Project Structure

```
creditwise_loan_system/
│
├── data_cleaning_and_model_training.ipynb   # Full ML pipeline (EDA → training → export)
├── app.py                                   # Streamlit web application
│
├── naive_bayes_model.pkl                    # Trained Gaussian Naive Bayes model
├── scaler.pkl                               # StandardScaler for feature normalization
├── onehot_encoder.pkl                       # OneHotEncoder for categorical features
└── feature_cols.pkl                         # Ordered list of feature columns used during training
```

---

## 🚀 Getting Started

### Prerequisites

Make sure you have Python 3.8+ installed, then install the required packages:

```bash
pip install streamlit pandas numpy scikit-learn
```

### Running the App

1. Clone or download this repository.
2. Place all `.pkl` files in the **same directory** as `app.py`.
3. Update the file paths in `app.py` to point to your local directory:

```python
# In app.py — update these paths in the load_model_artifacts() function
with open("naive_bayes_model.pkl", "rb") as f:
    model = pickle.load(f)
# ... (repeat for scaler.pkl, onehot_encoder.pkl, feature_cols.pkl)
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

5. Open your browser at `http://localhost:8501`

---

## 🧠 ML Pipeline (Notebook Walkthrough)

### 1. Data Loading & Handling
- Dataset loaded from `loan_approval_data.csv`
- Missing values filled using `SimpleImputer`: **mean** for numerical columns, **most frequent value** for categorical columns
- `Applicant_ID` column dropped as it carries no predictive value

### 2. Exploratory Data Analysis (EDA)
- **Class distribution** — pie chart of loan approval vs. rejection
- **Categorical analysis** — bar plots for Gender, Education Level, Employment Status, Marital Status, Loan Purpose, Property Area, and Employer Category
- **Income distribution** — histograms for Applicant Income and Co-applicant Income
- **Outlier detection** — box plots comparing Applicant Income, Credit Score, DTI Ratio, and Savings against Loan Approved status
- **Credit Score vs Approval** — histogram with hue for class separation

### 3. Encoding
| Column | Method |
|--------|--------|
| `Education_Level` | Label Encoding (ordered: Graduate / Not Graduate) |
| `Loan_Approved` | Label Encoding (target variable) |
| `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category` | One-Hot Encoding (`drop="first"`) |

### 4. Feature Engineering
High-impact features identified via the correlation heatmap were squared to amplify their signal:
- `DTI_Ratio_sq` = `DTI_Ratio²`
- `Credit_Score_sq` = `Credit_Score²`

The original `DTI_Ratio` and `Credit_Score` columns were then dropped.

### 5. Feature Scaling
`StandardScaler` applied to all features after the train/test split (fit on train, transform on both).

### 6. Model Training & Comparison

All three classifiers were trained on the same scaled dataset and evaluated across four metrics. **Precision was treated as the primary metric** — in a loan system, a false positive (approving a bad loan) is far more costly than a false negative (rejecting a good applicant).

#### Models Trained

**Logistic Regression** (`max_iter=100`)
A linear baseline model. Fast to train and interpretable, but assumes a linear decision boundary which may underfit the feature interactions in this dataset.

**K-Nearest Neighbors** (`n_neighbors=5`)
A distance-based model that classifies a new applicant based on the 5 most similar training examples. Sensitive to feature scaling (hence StandardScaler was applied first).

**Gaussian Naive Bayes** ✅ *(Selected for deployment)*
Assumes features are conditionally independent given the class, and models each feature as a Gaussian distribution. Despite its simplicity, it delivered the best precision on this dataset, making it the right choice for a loan approval system where minimizing false approvals is the priority.

#### Comparison Summary

| Model | Precision | Recall | F1 Score | Accuracy | Selected |
|-------|-----------|--------|----------|----------|----------|
| Logistic Regression | — | — | — | — | ❌ |
| K-Nearest Neighbors (k=5) | — | — | — | — | ❌ |
| **Gaussian Naive Bayes** | **Best** | — | — | — | ✅ |

> *Exact metric values are printed in the notebook output cells after running the training cells.*

#### Why Naive Bayes Won
- Achieved the highest **precision** among the three models, meaning it had the fewest false positives (incorrectly approved loans)
- Performed well even after feature engineering (squared DTI Ratio and Credit Score), confirming it could leverage the transformed feature space
- Lightweight and fast at inference time — ideal for a real-time Streamlit app

### 7. Model Export
The best model and all preprocessing artifacts were serialized with `pickle` for use in the Streamlit app:
- `naive_bayes_model.pkl`
- `scaler.pkl`
- `onehot_encoder.pkl`
- `feature_cols.pkl`

---

## 🔄 End-to-End Project Workflow

```
Raw CSV Data
     │
     ▼
Data Cleaning (missing value imputation, drop Applicant_ID)
     │
     ▼
EDA (distribution plots, box plots, correlation heatmap)
     │
     ▼
Encoding (Label Encoding + One-Hot Encoding)
     │
     ▼
Feature Engineering (DTI_Ratio² + Credit_Score²)
     │
     ▼
Train/Test Split (80/20)  →  StandardScaler
     │
     ▼
Train 3 Models:
  ├── Logistic Regression   ❌
  ├── KNN (k=5)             ❌
  └── Gaussian Naive Bayes  ✅  ← Best Precision
     │
     ▼
Save best model + scaler + encoder + feature_cols as .pkl files
     │
     ▼
Streamlit App loads .pkl files → accepts user input →
applies same preprocessing → predicts → shows result + probabilities
```

---

## 🖥️ App Features

### Input Sections
| Section | Fields |
|---------|--------|
| 👤 Personal Information | Gender, Education Level, Marital Status, Employment Status, Employer Category, Dependents |
| 💰 Financial Information | Age, Applicant Income, Co-applicant Income, Credit Score, DTI Ratio, Existing Loans, Savings, Collateral Value |
| 🏠 Loan Information | Loan Purpose, Property Area, Loan Amount, Loan Term |

### Prediction Output
- ✅ **Loan Approved** — green result card with approval & rejection probability pills
- ❌ **Loan Rejected** — red result card with approval & rejection probability pills

### Preprocessing in the App (mirrors training pipeline)
1. Education Level is label-encoded (`Graduate → 0`, `Not Graduate → 1`)
2. Categorical fields are one-hot encoded via the saved `onehot_encoder`
3. `DTI_Ratio_sq` and `Credit_Score_sq` engineered features are computed
4. Full feature vector reindexed to match `feature_cols` order
5. Scaled using the saved `scaler`
6. Prediction + probability from the saved `naive_bayes_model`

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.8+ |
| Web Framework | Streamlit |
| ML Library | scikit-learn |
| Data Processing | pandas, NumPy |
| Visualization (notebook) | Matplotlib, Seaborn |
| Model Serialization | pickle |

---

## ⚠️ Known Limitations

- The model was trained on a specific dataset; performance may vary on unseen real-world data.
- File paths in `app.py` are currently hardcoded and need to be updated before running locally.
- No authentication or logging is implemented — this is intended as a demonstration/minor project.

---

Built as a minor project for learning end-to-end ML deployment with Streamlit.
