# Resume Analyzer using RAG

An AI-powered Resume Analyzer that uses Retrieval-Augmented Generation (RAG) to compare a candidate's resume against a job description and answer recruiter-style questions.

The application extracts content from resumes, generates embeddings, performs semantic retrieval using FAISS, and leverages Microsoft's Phi-3 language model to provide context-aware insights about candidate suitability.

---

## Features

* Resume parsing from PDF documents
* Job description analysis
* Semantic similarity search using embeddings
* Multi-query retrieval for improved context gathering
* Retrieval-Augmented Generation (RAG) pipeline
* Candidate fit assessment
* Skill gap identification
* FastAPI backend
* Streamlit frontend

---

## Tech Stack

### Backend

* Python
* FastAPI

### Frontend

* Streamlit

### LLM & NLP

* LangChain
* Microsoft Phi-3 Mini 4K Instruct
* Hugging Face Transformers

### Embeddings

* sentence-transformers/all-MiniLM-L6-v2

### Vector Database

* FAISS

### Document Processing

* PyPDFLoader

---

## Project Architecture

```text
Resume PDF
    │
    ▼
Text Extraction
    │
    ▼
Chunking
    │
    ▼
Embeddings Generation
    │
    ▼
FAISS Vector Store
    │
    ▼
MultiQuery Retriever
    │
    ▼
Retrieved Context
    │
    ▼
Phi-3 LLM
    │
    ▼
Generated Answer
```

---

## Workflow

### 1. Resume Loading

The system loads the candidate resume from a PDF document using LangChain's PDF loader.

### 2. Job Description Processing

The target job description is converted into a document and combined with resume content.

### 3. Chunking

Documents are split into smaller chunks using RecursiveCharacterTextSplitter.

```python
chunk_size = 300
chunk_overlap = 50
```

### 4. Embedding Generation

Embeddings are generated using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

### 5. Vector Storage

Document chunks are stored inside a FAISS vector database for efficient retrieval.

### 6. MultiQuery Retrieval

The system generates multiple variations of a user's query to improve retrieval quality and reduce missed context.

### 7. Response Generation

Retrieved resume and job description chunks are passed to Microsoft's Phi-3 language model to generate contextual answers.

---

## Example Questions

* What skills from the job description does the resume match?
* What skills are missing from the resume?
* How suitable is this candidate for the role?
* What are the strengths of this candidate?
* What improvements can be made to the resume?

---

## API Endpoints

### Home

```http
GET /
```

Returns a welcome message.

### Ask Question

```http
POST /ask
```

Request:

```json
{
    "question": "What skills from the job description match the resume?"
}
```

Response:

```json
{
    "answer": "..."
}
```

---

## Project Structure

```text
Project/
│
├── backend/
│   ├── resume_analyzer.py
│   └── api.py
│
├── main.py
├── resume.pdf
│
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SaiVenkatNikhil199/resume-analyzer-rag-project.git
```

Move into the project directory:

```bash
cd resume-analyzer-rag-project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run FastAPI Backend

```bash
uvicorn api:app --reload
```

---

## Run Streamlit Frontend

```bash
streamlit run main.py
```

---

## Future Enhancements

* Resume upload through UI
* Dynamic job description upload
* ATS score calculation
* Candidate ranking dashboard
* ChromaDB integration
* Cloud deployment
* Support for multiple resumes

---

## Key Learning Outcomes

* Retrieval-Augmented Generation (RAG)
* LangChain pipelines
* Vector databases
* Semantic search
* MultiQueryRetriever
* FastAPI development
* Streamlit applications
* Hugging Face model integration

---

## Author

Sai Venkat Nikhil
