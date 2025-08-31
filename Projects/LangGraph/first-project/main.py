import os

from dotenv import load_dotenv
from typing import Annotated, Literal, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

base_url = "https://api.metisai.ir/openai/v1"
api_key = os.getenv('API_KEY')

llm = init_chat_model(
    model_provider='openai',
    model='gpt-4o',
    base_url=base_url,
    api_key=api_key
)


class State(TypedDict):
    messages: Annotated[List, add_messages]


graph_builder = StateGraph(State)


def chatbot(state: State):
    return {"messages": [llm.invoke(state['messages'])]}


graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

graph = graph_builder.compile()

user_input = input("Enter a message: ")
state = graph.invoke({"messages": [{"role": "user", "content": user_input}]})

print(state["messages"][-1].content)
