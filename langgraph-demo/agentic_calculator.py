import os
from typing_extensions import TypedDict, Annotated
import operator

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END

# 1. Define tools (these are the "actions" the agent can take)
@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

tools = [add, multiply]
tools_by_name = {t.name: t for t in tools}

# 2. Create the LLM and bind tools
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    temperature=0
)  # you can change model
llm_with_tools = llm.bind_tools(tools)

# 3. Define the shared state for the graph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

# 4. Node: LLM call (decides what to do next)
def llm_node(state: AgentState) -> AgentState:
    system_msg = SystemMessage(
        content="You are a calculator assistant. Use tools for math, explain in simple language."
    )
    response = llm_with_tools.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

# 5. Node: Tool execution
def tool_node(state: AgentState) -> AgentState:
    last_msg = state["messages"][-1]
    tool_results: list[ToolMessage] = []

    # Run each tool the LLM requested
    for tool_call in last_msg.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        result = tool.invoke(tool_call["args"])
        tool_results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": tool_results}

# 6. Decide next step: continue with tools or finish
from typing import Literal

def should_continue(state: AgentState) -> Literal["tool_node", END]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tool_node"
    return END

# 7. Build the LangGraph workflow
def build_agent():
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)

    # Edges
    graph.add_edge(START, "llm_node")
    graph.add_conditional_edges(
        "llm_node",
        should_continue,
        ["tool_node", END],
    )
    graph.add_edge("tool_node", "llm_node")

    return graph.compile()

if __name__ == "__main__":
    agent = build_agent()

    print("Simple Agentic Calculator. Type 'exit' to quit.")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ("exit", "quit"):
            break

        state: AgentState = {"messages": [HumanMessage(content=user_input)]}
        result_state = agent.invoke(state)

        # Last message is usually the final LLM reply
        last_msg = result_state["messages"][-1]
        print("Agent:", last_msg.content)
