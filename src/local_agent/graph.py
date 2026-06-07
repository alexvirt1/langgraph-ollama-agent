import os
from datetime import datetime

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
configured_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://192.168.87.160:11434")

@tool
def current_time() -> str:
    """Return the current server time in ISO format."""
    print("### TOOL EXECUTED: current_time", flush=True)
    return datetime.now().isoformat(timespec="seconds")

tools = [current_time]

model = ChatOllama(
    model=configured_model,
    base_url=ollama_base_url,
    temperature=0,
    num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
    disable_streaming="tool_calling",
    model_kwargs={"think": False},
)


graph = create_react_agent(
    model=model,
    tools=tools,
    prompt=(
        "You are a private local assistant. "
        "When the user asks for current time or server time, you must call current_time. "
        "Do not answer time questions from memory."
    ),
)
