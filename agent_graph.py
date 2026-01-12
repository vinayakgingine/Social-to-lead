import os
import operator
from typing import Annotated, Dict, TypedDict, Union, List

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from rag import get_retriever
from tools import mock_lead_capture

load_dotenv()

# --- Configuration ---
# User requested "gemini-2.5-flash", we map to the closest valid model or use what is available.
# As of current knowledge, gemini-2.0-flash-exp is the new one. 
# We'll try to use the string provided by user if they insist, but let's default to a safe one 
# or use the environment variable if set.
MODEL_NAME = "gemini-2.5-flash" 

llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0)

# --- State Definitions ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    lead_info: Dict[str, str] # name, email, platform
    next_step: str # used for routing

# --- Prompts & Parsers ---

class Intent(BaseModel):
    intent: str = Field(description="One of: greeting, inquiry, high_intent, informational")
    extracted_info: Dict[str, str] = Field(description="Extracted lead info if present (name, email, platform), else empty dict", default={})

intent_parser = PydanticOutputParser(pydantic_object=Intent)

INTENT_PROMPT = """
You are an intelligent assistant for AutoStream, a SaaS for video editing.
Your job is to classify the user's intent and extract any lead information provided.

History:
{history}

Current User Input: {input}

Existing Lead Info: {lead_info}

Classify the intent into ONE of these categories:
1. "greeting": Casual hello/hi.
2. "inquiry": Asking about product, pricing, features, policies.
3. "high_intent": User expresses interest in signing up, buying, trying the pro plan, or explicitly provides their details for signup.
4. "informational": User is providing specific information (Name, Email, or Platform) in response to a question you likely asked.

Also, extract any of these fields if found in the text: "name", "email", "platform".
If the user provides info, merge it with existing info (extracted_info should only contain NEWly found info).

{format_instructions}
"""

RESPONSE_PROMPT = """
You are AutoStream's helpful sales agent.
Context:
{context}

User Input: {input}

Instructions:
- If this is a greeting, reply politely and mention AutoStream.
- If this is an inquiry, use the Context provided (RAG) to answer accurately.
- If the context doesn't have the answer, say you don't know but can connect them to support (mention the policy).
- Keep answers concise.
"""

LEAD_CAPTURE_PROMPT = """
You are collecting lead details for AutoStream.
We need: Name, Email, and Content Platform (YouTube, Instagram, etc.).

Current Info Collected:
{lead_info}

Missing Info:
{missing_fields}

User Input: {input}

Draft a polite message asking for the MISSING information. 
If multiple are missing, ask for ONE at a time (e.g., "Could I get your name first?").
If all are collected, thank them and say you are processing the request.
"""

# --- Nodes ---

def categorize_intent(state: AgentState):
    messages = state["messages"]
    user_input = messages[-1].content
    history = messages[:-1]
    lead_info = state.get("lead_info", {})

    prompt = PromptTemplate(
        template=INTENT_PROMPT,
        input_variables=["history", "input", "lead_info"],
        partial_variables={"format_instructions": intent_parser.get_format_instructions()}
    )
    
    chain = prompt | llm | intent_parser
    
    try:
        result = chain.invoke({
            "history": history, 
            "input": user_input,
            "lead_info": str(lead_info)
        })
        intent = result.intent
        extracted = result.extracted_info
    except Exception as e:
        # Fallback
        print(f"Intent parsing failed: {e}")
        intent = "inquiry"
        extracted = {}

    # Update lead info
    new_lead_info = lead_info.copy()
    if extracted:
        new_lead_info.update(extracted)
        # If we extracted info, it might be "informational" effectively, 
        # but the intent logic handles it.

    # Refine intent if we are already in a lead capture flow aka we have some lead info but not all
    # Or if the classification said "high_intent".
    
    missing_fields = []
    required = ["name", "email", "platform"]
    for field in required:
        if field not in new_lead_info or not new_lead_info[field]:
            missing_fields.append(field)

    # Logic to override intent for routing
    if intent == "high_intent" or intent == "informational":
        # Check if we are done
        target = "process_lead" # We go to a node that decides to ask more or call tool
    elif intent == "greeting":
        target = "handle_greeting"
    else:
        target = "retrieve_and_answer"

    return {
        "lead_info": new_lead_info,
        "next_step": target
    }

def handle_greeting(state: AgentState):
    return {"messages": [AIMessage(content="Hi there! Welcome to AutoStream. How can I help you today? I can tell you about our pricing or features.")]}

def retrieve_and_answer(state: AgentState):
    retriever = get_retriever()
    user_input = state["messages"][-1].content
    
    docs = []
    if retriever:
        docs = retriever.invoke(user_input)
    
    context_text = "\n\n".join([d.page_content for d in docs])
    
    prompt = PromptTemplate(
        template=RESPONSE_PROMPT,
        input_variables=["context", "input"]
    )
    chain = prompt | llm
    
    response = chain.invoke({"context": context_text, "input": user_input})
    return {"messages": [response]}

def process_lead(state: AgentState):
    lead_info = state["lead_info"]
    required = ["name", "email", "platform"]
    missing = [f for f in required if f not in lead_info or not lead_info[f]]
    
    if not missing:
        # All info present, execute tool
        return {"next_step": "execute_tool"}
    
    # Ask for missing info
    prompt = PromptTemplate(
        template=LEAD_CAPTURE_PROMPT,
        input_variables=["lead_info", "missing_fields", "input"]
    )
    chain = prompt | llm
    response = chain.invoke({
        "lead_info": str(lead_info),
        "missing_fields": ", ".join(missing),
        "input": state["messages"][-1].content
    })
    
    # We return the message. 
    # Important: categorize_intent runs NEXT time user replies.
    return {"messages": [response], "next_step": "wait"} 

def execute_tool_node(state: AgentState):
    info = state["lead_info"]
    result = mock_lead_capture(info.get("name"), info.get("email"), info.get("platform"))
    return {"messages": [AIMessage(content=result)], "next_step": "end"}

# --- Graph Construction ---

workflow = StateGraph(AgentState)

workflow.add_node("categorize_intent", categorize_intent)
workflow.add_node("handle_greeting", handle_greeting)
workflow.add_node("retrieve_and_answer", retrieve_and_answer)
workflow.add_node("process_lead", process_lead)
workflow.add_node("execute_tool", execute_tool_node)

workflow.set_entry_point("categorize_intent")

def router(state: AgentState):
    step = state.get("next_step")
    if step == "execute_tool":
        return "execute_tool"
    elif step == "wait":
        return "wait"
    return step

workflow.add_conditional_edges(
    "categorize_intent",
    router,
    {
        "handle_greeting": "handle_greeting",
        "retrieve_and_answer": "retrieve_and_answer",
        "process_lead": "process_lead",
        "execute_tool": "execute_tool" # Direct jump if intent detection extracted everything at once? Less likely but possible.
    }
)

workflow.add_edge("handle_greeting", END)
workflow.add_edge("retrieve_and_answer", END)
workflow.add_conditional_edges(
    "process_lead",
    router,
    {
        "execute_tool": "execute_tool",
        "wait": END,
        None: END
    }
)
workflow.add_edge("execute_tool", END)

app = workflow.compile()
