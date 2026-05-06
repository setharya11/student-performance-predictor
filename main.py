import streamlit as st
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Student Pass/Fail Predictor")

studytime = st.slider("Study Time (1-4)", 1, 4)
absences = st.slider("Absences", 0, 30)
g1 = st.slider("First Grade (G1)", 0, 20)
g2 = st.slider("Second Grade (G2)", 0, 20)

if st.button("Predict"):
    pred = model.predict([[studytime, absences, g1, g2]])
    
    if pred[0] == 1:
        st.success("Pass")
    else:
        st.error("Fail")