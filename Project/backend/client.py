import streamlit as st 
import requests
st.title("Resume Analyzer") 

question = st.text_input("Enter your question")

if st.button("ask"):
    response = requests.post("https://0.0.0.0:8000/ask",json={
        "question" : question 
    })

    st.write(response.json()['answer'])

