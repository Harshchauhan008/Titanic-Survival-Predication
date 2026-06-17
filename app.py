import streamlit as st
import pandas as pd
import joblib 

# Load model
model = joblib.load("titanic_model.pkl")

st.title("Titanic Survival Prediction")
st.write("Enter Passenger detail")

# user input
pclass = st.selectbox("Passenger Class",[1,2,3])

sex = st.selectbox("Sex",["male","Female"])
sex = 1 if sex == "male" else 0

age = st.slider("Age", 0,80,25)

sibsp = st.number_input("Sibling/Spouses Aborad", 0, 10,0)
parch = st.number_input("Parent/Children", 0,10,0)

fare = st.number_input("Fare", 0.0, 600.0, 50.0 )

embarked = st.selectbox("Embarked",["C","Q","S"])

embarked_map={
    "C":0,
    "Q":1,
    "S":2
}
embarked = embarked_map[embarked]

alone = st.selectbox("Travelling Alone",["No","Yes"])
alone = 1 if alone=="Yes" else 0

# Create dataframe
input_data = pd.DataFrame({
    "pclass":[pclass],
    "sex":[sex],
    "age":[age],
    "sibsp":[sibsp],
    "parch":[parch],
    "fare":[fare],
    "embarked":[embarked],
    "alone":[alone]
})

# Predication
if st.button("Predication Survival:"):
    prediction = model.predict(input_data)

    if prediction[0]==1:
        st.success("Passenger is likely to SURVIVE")
    else:
        st.error("Passenger is NOT likely to survive")