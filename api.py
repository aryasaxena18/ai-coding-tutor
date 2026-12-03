from fastapi import FastAPI
from pydantic import BaseModel, Field
from llm import get_reply

app = FastAPI(title="AI Coding Tutor API")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1)

class ChatResponse(BaseModel):
    reply: str

@app.get("/")
def home():
    return {"status": "AI Coding Tutor API chal raha hai"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    messages = [{"role": "user", "content": request.message}]
    return ChatResponse(reply=get_reply(messages))