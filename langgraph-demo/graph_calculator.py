import os
import operator
from typing import Literal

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
# 1. Define tools and model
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

# LLM from Groq (free tier, fast)
llm = ChatGroq(
    model="llama-3.1-8b-instant",  # ✅ current Groq model
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)


# Bind tools to the model
model_with_tools = llm.bind_tools(tools)

# -----------------------------
# 2. Define state
# -----------------------------

class MessagesState(TypedDict):
    # messages is a growing list (Annotated + operator.add)
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# -----------------------------
# 3. Define model node
# -----------------------------

def llm_call(state: MessagesState) -> MessagesState:
    """LLM decides whether to call a tool or not."""
    system_msg = SystemMessage(
        content="You are a helpful assistant that performs arithmetic using the given tools. "
                "Explain answers in simple language."
    )

    response = model_with_tools.invoke(
        [system_msg] + state["messages"]
    )

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# -----------------------------
# 4. Define tool node
# -----------------------------

def tool_node(state: MessagesState) -> MessagesState:
    """Performs the tool call(s)."""
    last_msg = state["messages"][-1]
    results: list[ToolMessage] = []

    for tool_call in last_msg.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        results.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": results, "llm_calls": state.get("llm_calls", 0)}


# -----------------------------
# 5. Define end logic
# -----------------------------

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Route to tool node if LLM requested a tool, else end."""
    last_msg = state["messages"][-1]

    if getattr(last_msg, "tool_calls", None):
        return "tool_node"

    return END


# -----------------------------
# 6. Build and compile the agent
# -----------------------------

def build_agent():
    graph = StateGraph(MessagesState)

    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)

    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges(
        "llm_call",
        should_continue,
        ["tool_node", END],
    )
    graph.add_edge("tool_node", "llm_call")

    return graph.compile()


if __name__ == "__main__":
    agent = build_agent()

    print("LangGraph Calculator Agent (Groq). Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ("exit", "quit"):
            break

        # Initial state for each query
        state: MessagesState = {
            "messages": [HumanMessage(content=user_input)],
            "llm_calls": 0,
        }

        result_state = agent.invoke(state)

        # Final LLM message is usually last
        final_msg = result_state["messages"][-1]
        print("Agent:", final_msg.content)
        print()
