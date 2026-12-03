from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from llm import get_reply

app = FastAPI(title="AI Coding Tutor API")

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = []

class ChatResponse(BaseModel):
    reply: str

@app.get("/")
def home():
    return {"status": "AI Coding Tutor API chal raha hai"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    messages = [m.model_dump() for m in request.history]
    messages.append({"role": "user", "content": request.message})
    return ChatResponse(reply=get_reply(messages))