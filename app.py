import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset from URL
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)
    return df

# Preprocess input for prediction
def preprocess_input(pclass, sex, age, sibsp, parch, fare, embarked):
    sex = 1 if sex == 'male' else 0
    embarked_dict = {'C': 0, 'Q': 1, 'S': 2}
    embarked = embarked_dict.get(embarked, 2)
    return np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])

# Load model
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

# App title
st.set_page_config(page_title="Titanic Survival Prediction", layout="wide")
st.title("🚢 Titanic Survival Prediction App")
st.markdown("Predict whether a passenger survived the Titanic disaster using machine learning.")

# Sidebar navigation
menu = st.sidebar.radio("Navigate", ["Data Exploration", "Visualizations", "Make a Prediction", "Model Performance"])

# Load data and model
df = load_data()
model = load_model()

# Section 1: Data Exploration
if menu == "Data Exploration":
    st.subheader("Dataset Overview")
    st.write("Shape of dataset:", df.shape)
    st.write("Column names:", df.columns.tolist())
    st.write(df.head())

    st.subheader("Filter Data")
    gender_filter = st.selectbox("Select Gender", ["All", "male", "female"])
    class_filter = st.selectbox("Select Class", ["All", 1, 2, 3])

    filtered_df = df.copy()
    if gender_filter != "All":
        filtered_df = filtered_df[filtered_df['Sex'] == gender_filter]
    if class_filter != "All":
        filtered_df = filtered_df[filtered_df['Pclass'] == class_filter]

    st.write("Filtered Data", filtered_df)

# Section 2: Visualizations
elif menu == "Visualizations":
    st.subheader("Survival Count")
    fig1 = px.histogram(df, x="Survived", title="Survival Distribution (0=No, 1=Yes)")
    st.plotly_chart(fig1)

    st.subheader("Survival by Sex")
    fig2 = px.histogram(df, x="Sex", color="Survived", barmode="group", title="Survival by Gender")
    st.plotly_chart(fig2)

    st.subheader("Age Distribution")
    fig3 = plt.figure()
    sns.histplot(df['Age'].dropna(), bins=30, kde=True)
    st.pyplot(fig3)

# Section 3: Prediction
elif menu == "Make a Prediction":
    st.subheader("Enter Passenger Information")

    pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 0, 80, 25)
    sibsp = st.number_input("Number of Siblings/Spouses Aboard", 0, 10, 0)
    parch = st.number_input("Number of Parents/Children Aboard", 0, 10, 0)
    fare = st.number_input("Fare Paid", 0.0, 600.0, 50.0)
    embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

    if st.button("Predict"):
        input_data = preprocess_input(pclass, sex, age, sibsp, parch, fare, embarked)
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0][prediction]

        result = "🎉 Survived" if prediction == 1 else "❌ Did Not Survive"
        st.success(f"Prediction: {result}")
        st.info(f"Confidence: {proba:.2f}")

# Section 4: Model Performance
elif menu == "Model Performance":
    st.subheader("Model Performance")

    # Prepare dataset for performance evaluation
    df = df.dropna(subset=['Age', 'Embarked'])
    df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
    df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

    X = df[features]
    y = df['Survived']
    y_pred = model.predict(X)

    st.write("Accuracy:", accuracy_score(y, y_pred))
    st.text("Classification Report")
    st.text(classification_report(y, y_pred))

    cm = confusion_matrix(y, y_pred)
    fig_cm = plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    st.pyplot(fig_cm)

