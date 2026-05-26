
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import logging
from langchain_community.vectorstores import FAISS
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline


# --- Load resume from PDF ---
# Replace with your actual resume path
loader = PyPDFLoader("../resume.pdf")
resume_pages = loader.load()
# combine all pages into one document

resume_text = "\n".join([page.page_content for page in resume_pages])

resume_doc = Document(
    page_content=resume_text,
    metadata={"source": "resume"}   # <-- tag it
)

# --- Load job description (plain text) ---
# Replace with actual JD text or load from a file

jd_text = """
We are looking for a Machine Learning Engineer with the following skills:
- 3+ years of Python experience
- Experience with PyTorch or TensorFlow
- Familiarity with NLP and transformer models
- Experience deploying models to production
- Knowledge of REST APIs and cloud platforms (AWS/GCP)
- Strong communication and teamwork skills
"""

jd_doc = Document(
    page_content=jd_text,
    metadata={"source": "jd"}       # <-- tag it
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)

resume_chunks = splitter.split_documents([resume_doc])
jd_chunks     = splitter.split_documents([jd_doc])

print(f"Resume chunks : {len(resume_chunks)}")
print(f"JD chunks     : {len(jd_chunks)}")

all_chunks = resume_chunks + jd_chunks


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    documents=all_chunks,
    embedding=embeddings
)

# base_llm = HuggingFaceEndpoint(
#     repo_id="microsoft/Phi-3-mini-4k-instruct",
#     # huggingfacehub_api_token="hf_nWWSAk123456789oaihRZJ3456789pKHuTiOFfSe",
#     temperature=0.1,
#     max_new_tokens=512
# )

pipe = pipeline(
    "text-generation",
    model="microsoft/Phi-3-mini-4k-instruct",
    device_map="auto",
    max_new_tokens=512,
    temperature=0.1,
)

llm = HuggingFacePipeline(pipeline=pipe)

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

logging.basicConfig(level=logging.INFO)
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

query_llm = llm

retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=query_llm,
)


prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a career advisor. Use the resume and job description
chunks below to answer the question.

Be specific — mention actual skills, experiences, or requirements from the text.

Context (resume + JD chunks):
{context}

Question: {question}

Answer:"""
)


answer_llm = llm

def format_docs(docs):
    # show source tag alongside content so LLM knows which is resume vs JD
    return "\n\n".join(
        f"[{doc.metadata.get('source', 'unknown').upper()}]\n{doc.page_content}"
        for doc in docs
    )

rag_chain = (
    {
        "context":  retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | answer_llm
    | StrOutputParser()
)


# questions = [
#     "What skills from the job description does the resume match?",
#     "What skills does the JD require that are missing from the resume?",
#     "Overall how strong is this candidate for the role? Give a fit score out of 10.",
# ]

# for q in questions:
#     print("\n" + "="*60)
#     print(f"Q: {q}")
#     print("="*60)
#     answer = rag_chain.invoke(q)
#     print(answer)