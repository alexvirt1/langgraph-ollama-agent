import os
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from pydantic import BaseModel, Field

from local_agent.graph import build_graph

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

checkpointer_cm = None
checkpointer = None
agent: Any = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    response: str


def extract_text(result: Any) -> str:
    if isinstance(result, dict):
        messages = result.get("messages")
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if content is None and isinstance(last, dict):
                content = last.get("content")
            if isinstance(content, str):
                return content
            return str(content)
    return str(result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global checkpointer_cm, checkpointer, agent

    checkpointer_cm = PostgresSaver.from_conn_string(DATABASE_URL)
    checkpointer = checkpointer_cm.__enter__()
    checkpointer.setup()
    agent = build_graph(checkpointer=checkpointer)

    try:
        yield
    finally:
        agent = None
        checkpointer_cm.__exit__(None, None, None)


app = FastAPI(title="Local LangGraph FastAPI Agent", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent / "static"

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent is not initialized")

    thread_id = req.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config=config,
    )

    return ChatResponse(
        thread_id=thread_id,
        response=extract_text(result),
    )
