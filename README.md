# RAG LLM Implementation on Extracting PDF Context

Extracting PDF context with Large Language Model and Retrival-Augmented Generation.

---

## Overview 

This project focuses on building a context extracting system using Retrieval-Augmented Generation with Hugging Face embeddings and querying it with a Large Language Model.

| Item | Detail | 
|---|---|
| Data Format | PDF|
| Hugging Face Embeddings | all-MiniLM-L6-v2 | 
| Database | Chroma | 
| LLM Model | google/flan-t5-base |

---

## Project Structure 

```
├── chroma                 # Database
│   ├── chroma.sqlite3
│   └── 8a7d5eb1-7ca0-4820-aaeb-bc020b4024dc
├── admissions.pdf         # PDF File
├── database.py
├── requirements.txt
├── solution.py
└── README.md   
```

---

## Requirements Instalation
Set up the project by installing the requirements.txt file.
```bash
pip install -r requirements.txt
```

---

## Database Creation (RAG + Chroma)
Converting PDF context into a database with embeddings. 
```bash
python database.py   # Run this only once, and re-run it only if the PDF data changes.
```
---

## Query (LLM)
Answers are generated based on user queries using data and context stored in a Chroma database. 
```bash
python solution.py "YOUR QUERY"               # "YOUR QUERY" = Your Question. ex: "What is regular graduate student".
python --debug solution.py "YOUR QUERY"       # Adding --debug will show context used to generate answer.
```

---
## Acknowledgements
- [Hugging Face](https://huggingface.co/)
- [Reference](https://youtu.be/tcqEUSNCn8I?si=IZ29xWDHzMs-rwtu)