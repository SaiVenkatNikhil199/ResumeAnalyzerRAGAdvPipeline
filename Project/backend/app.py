from fastapi import FastAPI

app = FastAPI()

from pydantic import BaseModel
from resume_analyzer import rag_chain

class Question(BaseModel):
    question : str 


@app.get('/')
def homepage():
    return {"Welcome to Resume Genie, know everything you want to know about the Resume quality"}

@app.post("/ask")
def post_question(question:Question):
    answer = rag_chain.invoke(question)
    return {"answer":answer}