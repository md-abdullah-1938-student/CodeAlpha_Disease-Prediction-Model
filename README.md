# Disease Prediction from Medical Data

CodeAlpha Machine Learning Internship, Task 4. Predicts whether a breast tumour is malignant.

## Dataset
UCI Breast Cancer Wisconsin (Diagnostic), loaded from scikit-learn:
569 samples (212 malignant), 30 numeric features.

## Steps
1. Load the data and set malignant = 1
2. Split 80/20 and scale
3. Train SVM, Logistic Regression, Random Forest and XGBoost

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM | 0.974 | 1.000 | 0.929 | 0.963 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 |
| XGBoost | 0.965 | 1.000 | 0.905 | 0.950 |

## Run
    pip install -r requirements.txt
    python disease_basic.py

For learning only, not for medical diagnosis.
