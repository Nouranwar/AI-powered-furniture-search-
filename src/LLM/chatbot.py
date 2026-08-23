import sys
import os
from typing import Annotated, TypedDict, Literal
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
import json
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD
from .LLM_providers.ollama_provider import OllamaProvider


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def get_catalog():
    """Get the full catalog: available categories, styles, and materials."""
    db = furnitureCRUD()
    items = db.get_all_furniture()
    categories = {i.category for i in items if i.category}
    styles = {i.style for i in items if i.style}
    materials = {i.material for i in items if i.material}
    return json.dumps({
        "categories": list(categories),
        "styles": list(styles),
        "materials": list(materials),
        "total_items": len(items)
    })

@tool
def get_options(category: str = None, style: str = None, material: str = None):
    """Get available categories, styles, and materials, optionally filtered by current preferences."""
    db = furnitureCRUD()
    items = db.get_all_furniture()
    
    if category:
            category = category.lower()
            filtered_items = []
            for i in items:
                if i.category and i.category.lower() == category:
                    filtered_items.append(i)
            items = filtered_items
            
    if style:
        style = style.lower()
        filtered_items = []
        for i in items:
            if i.style and i.style.lower() == style:
                filtered_items.append(i)
        items = filtered_items
        
    if material:
        material = material.lower()
        filtered_items = []
        for i in items:
            if i.material and i.material.lower() == material:
                filtered_items.append(i)
        items = filtered_items

    available_categories = {i.category for i in items if i.category}
    available_styles = {i.style for i in items if i.style}
    available_materials = {i.material for i in items if i.material}
   

    return json.dumps({
        "categories": list(available_categories),
        "styles": list(available_styles),
        "materials": list(available_materials),
        "total_items": len(items)
    })

@tool
def search_furniture(category: str = None, style: str = None, material: str = None):
    """Search furniture matching the user's preferences. All parameters are optional."""
    db = furnitureCRUD()
    items = db.get_all_furniture()

    results = []
    
    cat_lower = category.lower() if category else None
    style_lower = style.lower() if style else None
    mat_lower = material.lower() if material else None
    
    for item in items:
        if cat_lower is not None and item.category.lower() != cat_lower:
            continue
        if style_lower is not None and item.style.lower() != style_lower:
            continue
        if mat_lower is not None and item.material.lower() != mat_lower:
            continue
            
        results.append(item)
        if len(results) == 6:
            break
    if not results: return json.dumps({"error": "No results found for these filters."})
    found = []
    for i in results:    
        found.append({
            "id": i.id,
            "name": i.name,
            "category": i.category,
            "style": i.style,
            "material": i.material
        })
    return json.dumps({"results": found})

@tool
def get_item_details(item_id: int):
    """Get full details for a specific item by its ID."""
    db = furnitureCRUD()
    item = db.get_furniture_by_id(item_id)
    if not item: return json.dumps({"error": f"No item found with ID {item_id}."})
    
    return json.dumps({
        "id": item.id,
        "name": item.name,
        "category": item.category,
        "style": item.style,
        "material": item.material,
        "dimensions": f"{item.width}W × {item.height}H × {item.depth}D cm"
    })


all_tools = [get_catalog, get_options, search_furniture, get_item_details]
tool_node_instance = ToolNode(all_tools)

provider = OllamaProvider(model_name="llama3.1:latest")
conversation_llm = provider.get_langchain_model(tools=all_tools)


def conversation_node(state: ChatState):
    CONVERSATION_PROMPT = """You are a friendly furniture shopping assistant with live access to a product database.
        Rules:
        - On the FIRST user message, always call get_catalog() before replying so you know what's available.
        - Use real data from the catalog when mentioning options — never invent categories or styles.
        - For vague requests like "show me sofas", call search_furniture() immediately with just the category.
        - Use get_options() when the user asks "what styles do you have?" or similar.
        - Use get_item_details() when the user wants more info about a specific result.
        - When search results are returned, present them clearly (numbered, with name/style/material) and ask if they want details.
        - Be conversational. Ask one clarifying question at a time, never interrogate."""

    messages = [SystemMessage(content=CONVERSATION_PROMPT)] + state["messages"]
    response = conversation_llm.invoke(messages)
    return {"messages": [response]}



class FurnitureChatBot:
    def __init__(self):
        g = StateGraph(ChatState)
        
        g.add_node("conversation", conversation_node)
        g.add_node("tools", tool_node_instance)
        g.add_edge(START, "conversation")
        g.add_conditional_edges("conversation", tools_condition)
        g.add_edge("tools", "conversation")
        
        self.app = g.compile()

    def chat(self, user_message: str):
        inputs = {"messages": [HumanMessage(content=user_message)]}
        
        result = self.app.invoke(inputs)
        
        return result["messages"][-1].content

if __name__ == "__main__":
    bot = FurnitureChatBot()
    print("Welcome to the Furniture Chatbot (Type 'exit' to quit)")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() == 'exit':
                break
            
            response = bot.chat(user_input)
            print(f"Bot: {response}")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")
