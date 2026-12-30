# 🎓 Student Grade Prediction System

## Overview

This project is an end-to-end machine learning application that predicts student grades based on study hours, attendance percentage, and internet access.

It uses a Random Forest Classifier and an interactive Streamlit dashboard for grade prediction, data exploration, visualization, and model performance evaluation.

## Features

- Student grade prediction
- Interactive Streamlit dashboard
- Grade prediction probabilities
- Automated data preprocessing
- Missing value handling
- Categorical feature encoding
- Dataset exploration and statistical analysis
- Model performance evaluation

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Dataset

The model uses the following input features:

| Feature | Description |
|---|---|
| study_hours | Student's study hours |
| attendance_percentage | Student's attendance percentage |
| internet_access | Availability of internet access |

**Target variable:** `final_grade`

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Training data: 80%
- Testing data: 20%
- Numerical preprocessing: Median imputation
- Categorical preprocessing: Most frequent imputation and One-Hot Encoding

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 79.58% |
| Weighted Precision | 0.80 |
| Weighted Recall | 0.80 |
| Weighted F1-score | 0.80 |
| Macro F1-score | 0.79 |

## Project Structure

- `train_model.py` — Model training and evaluation
- `app.py` — Streamlit application
- `Student_Performance.csv` — Dataset
- `model.pkl` — Saved trained model
- `metrics.pkl` — Model evaluation metrics
- `requirements.txt` — Project dependencies
- `README.md` — Project documentation

## Installation and Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Application Modules

- **Prediction:** Predict student grades using user inputs.
- **Dataset:** Explore student records and dataset statistics.
- **Visualization:** Analyze grade distribution, study hours, and attendance.
- **Model Performance:** View accuracy and classification reports.

## Future Improvements

- Hyperparameter tuning
- Comparison with other classification algorithms
- Additional predictive features
- Improved dashboard design
- Online deployment using Streamlit Community Cloud

## Conclusion

This project demonstrates the complete machine learning workflow, including data preprocessing, model training, evaluation, model serialization, and interactive application development.

The predictions are intended for educational purposes and should not be used as the sole basis for academic decisions.
