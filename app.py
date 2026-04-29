import streamlit as st
import pickle as pkl
import pandas as pd

with open("model.pkl", "rb") as f:
    model = pkl.load(f)
petal_length = st.number_input(label="Enter petal length : ", step=0.1, max_value=9.0)
petal_width = st.number_input(label="Enter petal width : ", step=0.1, max_value=5.0)
sepal_length = st.number_input(label="Enter sepal length : ", step=0.1, max_value=9.0)
sepal_width = st.number_input(label="Enter sepal sepal : ", step=0.1, max_value=5.0)


df = pd.DataFrame(
    [
        {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width,
        }
    ]
)
if st.button(label="Predict"):
    print(df)
    pred = model.predict(df)
    st.success(pred[0])
    st.write(f"probablity : {model.predict_proba(df)}")
    
