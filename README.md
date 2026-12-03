# AI Coding Tutor

A tutor for students learning programming. It explains concepts, helps debug errors and can answer from uploaded PDF notes.

## Features
- LangGraph router with separate explain and debug nodes
- RAG using sentence-transformers embeddings
- PDF upload for asking questions from your own notes
- Gradio chat interface

## Tech Stack
Python, Groq, LangGraph, sentence-transformers, pypdf, Gradio

## Setup
```bash
git clone https://github.com/aryasaxena18/ai-coding-tutor
cd ai-coding-tutor
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq API key.

```bash
python app_gradio.py
```

## How It Works
Question → Router → Explain (with retrieved notes) or Debug → Answer

## Next Steps
- Cache PDF embeddings
- FastAPI backend
- Deployment