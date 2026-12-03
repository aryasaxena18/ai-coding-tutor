import gradio as gr
from llm import get_reply
from rag import load_pdf_chunks

def chat(message, history, pdf_path):
    chunks = []
    if pdf_path:
        try:
            chunks = load_pdf_chunks(pdf_path)
        except Exception:
            return "Ye PDF padh nahi paya. Koi aur PDF try karo."
        if not chunks:
            return "Is PDF se text nahi nikla. Text wali PDF upload karo."

    messages = []
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})
    return get_reply(messages, chunks)

gr.ChatInterface(
    chat,
    title="AI Coding Tutor",
    additional_inputs=[gr.File(label="PDF upload karo", file_types=[".pdf"], type="filepath")],
).launch()