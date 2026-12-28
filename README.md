# Wikipedia RAG Chat Assistant

A lightweight retrieval-based question answering chatbot built with Python, FAISS, a sentence-transformer embedder, Wikipedia, and Streamlit.

**Live app:** https://snesha-wikipedia-assistant.streamlit.app

It retrieves relevant Wikipedia passages, builds an answer from the best-matching sentences, and shows clickable source links so users can verify the response directly on Wikipedia.

## Features

- Wikipedia-powered question answering
- FAISS vector search over embedded Wikipedia text chunks
- Sentence-transformer embeddings using `all-MiniLM-L6-v2`
- Streamlit chat interface for non-technical users
- Clickable Wikipedia source links
- Source snippets for quick verification
- Match-quality indicator (`High match`, `Possible match`, `Low match`, `No match`)
- Graceful handling for misspellings
- Graceful handling for weak topic matches
- Graceful handling for ambiguous topics
- Graceful handling for no-answer cases

## Tech Stack

- Python
- Streamlit
- FAISS
- sentence-transformers
- Wikipedia API wrapper

## Project Structure

```text
.
|-- app.py
|-- rag_model.py
|-- requirements.txt
|-- test_rag_model.py
|-- README.md
```

- `app.py`: Streamlit user interface
- `rag_model.py`: retrieval, topic matching, answer generation, and Wikipedia integration
- `requirements.txt`: Python dependencies

## How It Works

1. The app loads a small default Wikipedia knowledge base.
2. Pages are cleaned, chunked, and embedded using MiniLM.
3. Chunks are indexed in FAISS for semantic retrieval.
4. When a user asks a question, the system:
   - searches Wikipedia for likely matching page titles
   - prefers relevant topic matches
   - retrieves grounded supporting chunks
   - builds a short answer from the retrieved source text
   - shows source links and source snippets for verification
5. If no reliable match is found, the app refuses to guess and instead shows a fallback message or likely Wikipedia suggestions.

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/Sneshapandit/wikipedia-rag.git
cd wikipedia-rag
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

## Run the App

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Tests

```powershell
pip install pytest
pytest
```

## First Run Notes

- The first run may take a little time because the embedding model must be downloaded once.
- The app also needs internet access to fetch Wikipedia content.
- After the first successful model download, later runs are faster because the model is cached locally.
- A Hugging Face line such as `embeddings.position_ids | UNEXPECTED` is a harmless load warning for this model and can be ignored.

## Example Questions

- What is artificial intelligence?
- How is machine learning different from deep learning?
- Who is Alan Turing?
- Tell me about the Indian Constitution
- What is natural language processing?

## Reliability Notes

This project is designed to reduce hallucinations by grounding answers in retrieved Wikipedia content and refusing weak matches when necessary.

Answers are made of sentences taken from Wikipedia. No language model writes them, so the wording can be less smooth than a chatbot's. It is a lightweight system, not a guaranteed source of truth. Users should review the linked Wikipedia sources for important or sensitive questions.

## Limitations

- Accuracy depends on Wikipedia search quality and available pages
- Some niche or highly ambiguous topics may still return no reliable answer
- The system currently uses a lightweight local approach rather than a full reranking pipeline

## Future Improvements

- Add Wikipedia result selection before answering for ambiguous topics
- Add persistent FAISS index caching on disk
- Measure retrieval quality on a set of test questions
- Add an optional language model to write smoother answers
- Add reranking for better source selection
- Add richer answer cards and follow-up question suggestions

## Author Notes

This project is intended as a practical RAG focused on:

- grounded answers
- transparent source attribution
- non-technical usability
- safer handling of uncertain results
