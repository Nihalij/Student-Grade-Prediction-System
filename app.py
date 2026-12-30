import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Grade Predictor",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\aadis\OneDrive\Desktop\Streamlit\archive (17)\Student_Performance.csv")

@st.cache_data
def load_metrics():
    return joblib.load("metrics.pkl")

model = load_model()
df = load_data()
metrics = load_metrics()

st.title("🎓 Student Grade Prediction System")

st.write(
    "Predict student grades using study habits, "
    "attendance and internet access."
)

st.sidebar.header("Enter Student Details")

hours = st.sidebar.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=100.0,
    value=5.0,
    step=0.5
)

attendance = st.sidebar.slider(
    "Attendance Percentage",
    min_value=0,
    max_value=100,
    value=75
)

internet = st.sidebar.selectbox(
    "Internet Access",
    df["internet_access"].dropna().unique().tolist()
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Students", len(df))

with col2:
    st.metric(
        "Model Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

with col3:
    st.metric("Algorithm", "Random Forest")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction",
    "Dataset",
    "Visualization",
    "Model Performance"
])

with tab1:

    st.header("Predict Student Grade")

    if st.button("Predict Grade", type="primary"):

        input_data = pd.DataFrame({
            "study_hours": [hours],
            "attendance_percentage": [attendance],
            "internet_access": [internet]
        })

        prediction = model.predict(input_data)

        st.success(f"Predicted Grade: {prediction[0]}")

        # Prediction probabilities
        probabilities = model.predict_proba(input_data)[0]

        probability_df = pd.DataFrame({
            "Grade": model.classes_,
            "Probability": probabilities
        })

        st.subheader("Prediction Probabilities")

        st.bar_chart(
            probability_df,
            x="Grade",
            y="Probability"
        )

        st.subheader("Entered Student Details")
        st.dataframe(input_data)

with tab2:

    st.header("Student Dataset")

    st.dataframe(df)

    with st.expander("Dataset Statistics"):
        st.dataframe(df.describe())

    with st.expander("Missing Values"):
        st.dataframe(df.isnull().sum())

    with st.expander("Dataset Dimensions"):
        st.write("Number of Rows:", df.shape[0])
        st.write("Number of Columns:", df.shape[1])

with tab3:

    st.header("Data Visualization")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Grade Distribution")

        st.bar_chart(
            df["final_grade"].value_counts()
        )

    with col2:

        st.subheader("Internet Access Distribution")

        st.bar_chart(
            df["internet_access"].value_counts()
        )

    st.subheader("Study Hours vs Attendance")

    st.scatter_chart(
        df,
        x="study_hours",
        y="attendance_percentage",
        color="final_grade"
    )

    st.subheader("Average Study Hours by Grade")

    st.bar_chart(
        df.groupby("final_grade")["study_hours"].mean()
    )

    st.subheader("Average Attendance by Grade")

    st.bar_chart(
        df.groupby("final_grade")["attendance_percentage"].mean()
    )

with tab4:

    st.header("Model Performance")

    st.metric(
        "Test Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    st.subheader("Classification Report")

    report_df = pd.DataFrame(
        metrics["report"]
    ).transpose()

    st.dataframe(report_df)

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Number of Estimators: 100")
    st.write("Training Data: 80%")
    st.write("Testing Data: 20%")

    st.subheader("Features Used")

    st.write("- Study Hours")
    st.write("- Attendance Percentage")
    st.write("- Internet Access")

st.divider()

st.caption(
    "Student Grade Prediction System | "
    "Built using Python, Scikit-learn and Streamlit"
)

