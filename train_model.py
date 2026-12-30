import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

df = pd.read_csv(r"C:\Users\aadis\OneDrive\Desktop\Streamlit\archive (17)\Student_Performance.csv")

df.columns = df.columns.str.strip()
print(df.columns.tolist())
print(df.head())

df = df.dropna(subset=["final_grade"])

numerical = [
    "study_hours",
    "attendance_percentage"
]

categorical = [
    "internet_access"
]

X = df[numerical + categorical]
y = df["final_grade"]

numerical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_preprocessor, numerical),
    ("cat", categorical_preprocessor, categorical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("Accuracy:", accuracy)

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

joblib.dump(model, "model.pkl", compress=9)

joblib.dump({
    "accuracy": accuracy,
    "report": report
}, "metrics.pkl")

print("Model saved successfully!")
