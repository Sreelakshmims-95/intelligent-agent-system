import os
import operator
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
from typing_extensions import TypedDict, Annotated

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END


# -----------------------------
# 1. Define tools
# -----------------------------

@tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add a and b."""
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide a and b."""
    return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}

# -----------------------------
# 2. LLM (Groq)
# -----------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

model_with_tools = llm.bind_tools(tools)


# -----------------------------
# 3. Graph state
# -----------------------------

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# -----------------------------
# 4. Nodes
# -----------------------------

def llm_call(state: MessagesState) -> MessagesState:
    system_msg = SystemMessage(
        content="You are a helpful assistant that performs arithmetic using the tools."
    )
    response = model_with_tools.invoke([system_msg] + state["messages"])
    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def tool_node(state: MessagesState) -> MessagesState:
    last_msg = state["messages"][-1]
    results: list[ToolMessage] = []
    for tool_call in getattr(last_msg, "tool_calls", []):
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        results.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call["id"])
        )
    return {"messages": results, "llm_calls": state.get("llm_calls", 0)}


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tool_node"
    return END


def build_agent():
    graph = StateGraph(MessagesState)
    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)
    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    graph.add_edge("tool_node", "llm_call")
    return graph.compile()


agent = build_agent()


# -----------------------------
# 5. FastAPI layer
# -----------------------------

app = FastAPI()


class CalcRequest(BaseModel):
    query: str


class CalcResponse(BaseModel):
    answer: str
    llm_calls: int


@app.post("/api/calc", response_model=CalcResponse)
def calc(req: CalcRequest):
    state: MessagesState = {
        "messages": [HumanMessage(content=req.query)],
        "llm_calls": 0,
    }
    result_state = agent.invoke(state)
    final_msg = result_state["messages"][-1]
    return CalcResponse(
        answer=str(final_msg.content),
        llm_calls=result_state["llm_calls"],
    )


@app.get("/")
def root():
    return {"status": "ok", "service": "ai-service"}
