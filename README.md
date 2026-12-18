# Telecom Churn Prediction

An end-to-end Machine Learning project that predicts customer churn in the telecommunications industry using multiple classification algorithms. The project compares four ML models, selects the best-performing model based on validation performance, and deploys the selected model through an interactive Streamlit application.

## Overview

Customer churn refers to the situation in which customers discontinue their services and switch to another service provider. It is a significant challenge for telecommunications companies, as retaining existing customers is often more cost-effective than acquiring new ones.

This project uses historical customer data to develop machine learning models that identify customers who are likely to churn. Four classification algorithms are implemented and evaluated, and the best-performing model is selected for deployment in a Streamlit application.

## Objectives

- Perform Exploratory Data Analysis (EDA) to understand customer behavior and usage patterns.
- Identify relevant features associated with customer churn.
- Develop and compare multiple machine learning classification models.
- Evaluate model performance using appropriate classification metrics.
- Select the best-performing model based on validation performance.
- Deploy the selected model through an interactive application for individual and batch churn prediction.

## Machine Learning Workflow

```mermaid
flowchart TD
    A["Telecom Customer Dataset"] --> B["Data Validation & EDA"]
    B --> C["Feature Selection"]
    C --> D["Train-Validation Split"]
    D --> E["Data Preprocessing"]
    E --> F["Categorical Encoding & Numerical Scaling"]
    F --> G["Model Training & Hyperparameter Tuning"]

    G --> H["Logistic Regression"]
    G --> I["Support Vector Machine"]
    G --> J["Random Forest"]
    G --> K["XGBoost"]

    H --> L["Model Evaluation & Comparison"]
    I --> L
    J --> L
    K --> L

    L --> M["Best Model Selection"]
    M --> N["Model Serialization & Metadata"]
    N --> O["Final Holdout Evaluation"]
    O --> P["Streamlit Application"]

    P --> Q["Individual Customer Prediction"]
    P --> R["Batch CSV Prediction"]
```

## Dataset

The project uses the Orange Telecom customer churn dataset.

| Dataset | Records | Purpose |
|---|---:|---|
| churn-bigml-80.csv | 2,666 | Model training and validation |
| churn-bigml-20.csv | 667 | Final holdout evaluation |

**Dataset characteristics:**
- Total records: 3,333
- Total columns: 20
- Target variable: `Churn`
- Problem type: Supervised Binary Classification

The target variable indicates whether a customer has churned (`True`) or stayed (`False`).

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Data Preprocessing | OneHotEncoder, StandardScaler, ColumnTransformer |
| Model Evaluation | Classification Report, Confusion Matrix, ROC-AUC |
| Application Development | Streamlit |
| Model Persistence | Joblib |

## Machine Learning Algorithms

Four classification algorithms are implemented and compared during model development:

1. **Logistic Regression:** A linear classification algorithm used as a baseline model.
2. **Support Vector Machine (SVM):** Identifies decision boundaries between customer classes.
3. **Random Forest:** An ensemble learning algorithm that combines multiple decision trees.
4. **XGBoost:** A gradient boosting algorithm that builds an ensemble of decision trees.

Hyperparameter tuning is performed using GridSearchCV with stratified cross-validation.

### Model Selection and Deployment

All four models are trained and evaluated using a consistent preprocessing pipeline and validation methodology.

The best-performing model is selected based on its validation F1-score. The selected model is then serialized and saved along with metadata.

The Streamlit application automatically loads this selected model for making predictions.

**Currently, XGBoost is the selected deployment model**, having achieved the highest F1-score during the initial model comparison.

The application does not provide manual model selection; only the selected best-performing model is used for predictions.

## Data Preprocessing

The preprocessing pipeline includes:

- Selecting relevant customer features.
- Handling categorical and numerical variables separately.
- One-hot encoding categorical features.
- Imputing missing numerical values using the median.
- Standardizing numerical features.
- Transforming the target variable into binary labels.

The preprocessing transformations are incorporated into Scikit-learn pipelines to maintain consistency between model training and prediction.

## Model Evaluation

Models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall AUC

The 20% holdout dataset is reserved for final evaluation after model selection and hyperparameter tuning.

### Initial Model Comparison

The following results were obtained during the initial holdout evaluation:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 77.21% | 35.82% | 75.79% | 48.65% |
| SVM | 86.66% | 52.17% | 75.79% | 61.80% |
| Random Forest | 93.85% | 80.68% | 74.74% | 77.60% |
| XGBoost | 95.80% | 94.67% | 74.74% | 83.53% |

**Best-performing model: XGBoost**

XGBoost achieved the highest F1-score and accuracy among the four evaluated models.

Based on its validation performance, XGBoost was selected for deployment in the Streamlit application.

## Application Features

The Streamlit application uses the best-performing model selected during the training and validation process.

Key features include:

- **Best Model Deployment:** Automatically loads the selected classification model using saved model metadata.
- **Individual Prediction:** Enter customer details to predict churn.
- **Batch Prediction:** Upload a CSV file containing multiple customer records.
- **Churn Probability:** View the estimated probability of customer churn.
- **Prediction Results:** Identify customers predicted to churn or stay.
- **Download Results:** Export batch prediction results as a CSV file.

The application currently deploys XGBoost, selected based on its superior validation F1-score.

## Project Structure

```text
Telecom-Churn-Prediction/
│
├── data/
│   ├── churn-bigml-80.csv
│   └── churn-bigml-20.csv
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── svm.joblib
│   ├── xgboost.joblib
│   └── model_metadata.json
│
├── results/
│   ├── validation_model_comparison.csv
│   ├── test_model_comparison.csv
│   ├── test_roc_curves.png
│   ├── test_precision_recall_curves.png
│   └── confusion matrices and classification reports
│
├── preprocessing.py
├── train.py
├── evaluate.py
├── app.py
│
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Telecom-Churn-Prediction.git

cd Telecom-Churn-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the machine learning models

```bash
python train.py
```

This performs model training, hyperparameter tuning, validation, best-model selection, and model serialization.

### 5. Evaluate the trained models

```bash
python evaluate.py
```

Evaluation reports, confusion matrices, ROC curves, and model comparison files are generated in the `results/` directory.

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default web browser and automatically load the selected best-performing model.

## Future Enhancements

- Implement class imbalance handling techniques such as SMOTE.
- Perform classification threshold optimization.
- Integrate SHAP for model interpretability.
- Develop advanced customer churn analytics dashboards.
- Explore customer segmentation and targeted retention strategies.

## License

This project is licensed under the Apache-2.0 License. See the `LICENSE` file for details.

---

**Developed as a Machine Learning project focused on telecom customer churn prediction, model comparison, and predictive analytics.**
