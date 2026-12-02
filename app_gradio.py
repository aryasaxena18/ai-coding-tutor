import gradio as gr
from llm import get_reply

def chat(message, history):
    messages = []
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})
    return get_reply(messages)

gr.ChatInterface(chat, title="AI Coding Tutor").launch()