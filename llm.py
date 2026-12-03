import os
from typing import TypedDict
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import StateGraph, START, END
from rag import load_chunks, retrieve

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL")
MAX_HISTORY = 10
CHUNKS = load_chunks("notes.txt")

SYSTEM_PROMPT = """You are an AI Coding Tutor for students learning programming.

How to teach:
- Explain concepts in simple language, then show a small, runnable code example.
- Add short comments in the code so a beginner can follow it.
- After the example, explain what each important line does.
- End with one small practice question the student can try.

When the student shares code:
- First say in 2-3 lines what the code does.
- Then point out problems or improvements.

When the student shares an error:
1. What the error means in plain words.
2. Which line or cause most likely triggered it.
3. The fixed code.
4. How to avoid this error next time.

Rules:
- Do not just hand over final answers for homework-style questions; guide step by step.
- If the question is unclear, ask one short clarifying question.
- If you are not sure about something, say so instead of guessing.
- Reply in the language the student writes in (Hinglish is fine)."""

class State(TypedDict):
    history: list
    reply: str
    chunks: list

def ask_llm(history, extra):
    recent = history[-MAX_HISTORY:]
    system = SYSTEM_PROMPT + "\n\n" + extra
    messages = [{"role": "system", "content": system}] + recent
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content

def explain_node(state: State):
    print("explain")
    question = str(state["history"][-1]["content"])
    results = retrieve(question, state["chunks"] or CHUNKS, top_k=3)
    notes = "\n".join(chunk for score, chunk in results)
    extra = (
        "Focus: explain the concept.\n"
        "Use the notes below if they are relevant. "
        "If they do not cover the question, say 'Ye notes mein nahi hai' "
        "and then answer from general knowledge.\n\n"
        "Notes:\n" + notes
    )
    return {"reply": ask_llm(state["history"], extra)}

def debug_node(state: State):
    print("debug")
    return {"reply": ask_llm(state["history"], "Focus: debug the student's error.")}

def router(state: State):
    question = str(state["history"][-1]["content"])
    prompt = (
        "Classify the student's message. Reply with only one word.\n"
        "debug = the student has broken code or an error to fix.\n"
        "explain = the student asks about a concept or anything else."
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
    )
    answer = response.choices[0].message.content.strip().lower()
    if "debug" in answer:
        return "debug"
    return "explain"

builder = StateGraph(State)
builder.add_node("explain", explain_node)
builder.add_node("debug", debug_node)
builder.add_conditional_edges(START, router, ["explain", "debug"])
builder.add_edge("explain", END)
builder.add_edge("debug", END)
graph = builder.compile()

def get_reply(history, chunks=None):
    result = graph.invoke({"history": history, "chunks": chunks or []})
    return result["reply"]