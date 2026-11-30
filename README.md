# 🩺 Diabetes Prediction using Logistic Regression

A machine learning project that predicts whether a patient has diabetes, using **Logistic Regression** on the
**Pima Indians Diabetes dataset**, deployed as a web app with **Streamlit**.

**Live app:** _add your Streamlit link here after deploying_

## Project structure

```
diabetes-project/
├── Logistic_Regression.ipynb   # EDA, preprocessing, model, evaluation, interpretation
├── app.py                      # Streamlit web app
├── train_model.py              # Trains the model and saves model.pkl
├── model.pkl                   # Saved trained model
├── diabetes.csv                # Dataset (768 rows)
├── requirements.txt            # Python packages
└── README.md
```

## Dataset

768 female patients of Pima Indian heritage, aged 21 and over. There are 8 features (Pregnancies, Glucose,
BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age) and the target `Outcome`
(1 = diabetes, 0 = no diabetes).

## What the notebook covers

1. **Data exploration:** summary statistics, histograms, box plots, pair plot, correlation heatmap
2. **Preprocessing:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing values
   and imputed with the median, then features are standardised. There are no categorical features, but the pipeline
   includes a OneHotEncoder that switches on if any are added.
3. **Model building:** a scikit-learn `Pipeline` (preprocessing + `LogisticRegression`) with a stratified 80/20 split
4. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve and 5-fold cross-validation
5. **Interpretation:** coefficients and odds ratios for each feature
6. **Deployment:** Streamlit app

## Results

| Metric | Test set | 5-fold CV |
|---|---|---|
| Accuracy | 0.71 | 0.77 |
| ROC-AUC | 0.81 | 0.84 |

The most important predictors are **Glucose** (odds ×3.3 per standard deviation), then **BMI**, **Pregnancies** and
**Diabetes Pedigree Function**.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py        # optional: retrain and save model.pkl
streamlit run app.py
```

The app opens at http://localhost:8501.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

> This is an educational project and not a medical diagnostic tool.
