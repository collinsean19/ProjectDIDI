from typing import Literal

from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from tools import get_tools

print("Loading tools...")
tools = get_tools()
tool_node = ToolNode(tools)

from pydantic import BaseModel
class AskHuman(BaseModel):
    """Ask the human a question"""
    question: str

model = ChatOllama(model="llama3.2:3b", base_url="http://127.0.0.1:11434").bind_tools(tools + [AskHuman])
quiz_schema = {
    "title": "questions",
    "description": "Questions and answers",
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "correctAnswer": {"type": "string"},
            "incorrectAnswers": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["question", "correctAnswer", "incorrectAnswers"],
    },
    "required": ["questions"],
}
modelWithStructure = model.with_structured_output(quiz_schema)

def should_continue(state: MessagesState) -> Literal["tools", "ask_human", END]:
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return END
    elif last_message.tool_calls[0]["name"] == "AskHuman":
        return "ask_human"
    else:
        return "tools"

def call_model(state: MessagesState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

def ask_human(state):
    tool_call_id = state["messages"][-1].tool_calls[0]["id"]
    location = interrupt("")
    tool_message = [{"tool_call_id": tool_call_id, "type": "tool", "content": location}]
    return {"messages": tool_message}

workflow = StateGraph(MessagesState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.add_node("ask_human", ask_human)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue,)
workflow.add_edge("tools", 'agent')
workflow.add_edge("ask_human", "agent")

checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)



from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

def openai_to_langchain(messages):
    converted = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            if "tool_calls" in message:
                converted.append(AIMessage(content=content, tool_calls=message["tool_calls"]))
            else:
                converted.append(AIMessage(content=content))
        elif role == "tool":
            if "tool_call_id" in message:
                converted.append(ToolMessage(content=content, tool_call_id=message["tool_call_id"]))
            else:
                converted.append(ToolMessage(content=content))
    return converted

def send_initial_message(id, query_text, query_image=None):
    # if(query_image):
    #     content.append({"type": "image_url","image_url": {"url": "data:image/jpeg;base64,{query_image}"}})
    for event in app.stream({"messages": openai_to_langchain(query_text)}, {"configurable": {"thread_id": id}}, stream_mode="values"):
      #event["messages"][-1].pretty_print()
      yield event

from langgraph.types import Command
def send_update(id, response):
    for event in app.stream(Command(resume=response), {"configurable": {"thread_id": id}}, stream_mode="values"):
      #event["messages"][-1].pretty_print()
      yield event

def generate_quiz(topic, question_count, answer_count):
    return modelWithStructure.invoke("Generate a quiz about: " + topic + " with " + question_count + " questions and " + answer_count + " answers for each question (one of which should be correct)")