import sys
import os
import json
from typing import Callable, Any
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.store.memory import InMemoryStore
from ..config.logs import logger
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD
from .LLM_providers.ollama_provider import OllamaProvider
from .LLM_providers.cohere_provider import CohereProvider
from .prompt_guard import NLPGuard
from src.retrieval.bm25_retriever import FurnitureBM25Retriever, tokenize


bm25_retriever = FurnitureBM25Retriever()

@tool
def get_catalog():
    """Get the full catalog: available categories, styles, and materials."""
    items = bm25_retriever.records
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
    items = bm25_retriever.records
    
    if category:
        category = category.lower()
        filtered_items = []
        for i in items:
            if i.category and category in i.category.lower():
                filtered_items.append(i)
        items = filtered_items
            
    if style:
        style = style.lower()
        filtered_items = []
        for i in items:
            if i.style and style in i.style.lower():
                filtered_items.append(i)
        items = filtered_items
        
    if material:
        material = material.lower()
        filtered_items = []
        for i in items:
            if i.material and material in i.material.lower():
                filtered_items.append(i)
        items = filtered_items

    available_categories = {i.category for i in items if i.category}
    available_styles = {i.style for i in items if i.style}
    available_materials = {i.material for i in items if i.material}
   
    return json.dumps({
        "categories": list(available_categories)[:20],
        "styles": list(available_styles)[:20],
        "materials": list(available_materials)[:15],
        "total_items": len(items)
    })

@tool
def search_furniture(name: str = None, category: str = None, style: str = None, material: str = None, query: str = None):
    """Search furniture matching the user's preferences.
    IMPORTANT: You MUST pass what the user is looking for into one of the filters. Never call this tool with empty arguments.
    """
    query_dict = {}
    if name: query_dict["name"] = name
    if style: query_dict["style"] = style
    if material: query_dict["material"] = material
    if category: query_dict["category"] = category
    if query: query_dict["query"] = query
        
    if not query_dict:
        return json.dumps({"error": "You called search_furniture with no arguments! Please specify at least one search filter (name, category, style, or material)."})
        
    search_text = ""
    for value in query_dict.values():
        search_text += str(value) + " "
        
    query_tokens = tokenize(search_text.strip())
    scores = bm25_retriever.bm25.get_scores(query_tokens)


    results = []
    for i in range(len(bm25_retriever.records)):
        score = float(scores[i])
        if score > 0:
            results.append((bm25_retriever.records[i], score))

    results.sort(key=lambda item: item[1], reverse=True)    
    top = results[:6]
    
    if not top:
        query_json = json.dumps(query_dict)
        return json.dumps({"error": f"No results found for these filters: {query_json}"})
        
    found = []
    for record, score in top:    
        found.append({
            "id": record.id,
            "name": record.name,
            "category": record.category,
            "style": record.style,
            "material": record.material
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


@tool
def get_user_preferences(runtime: ToolRuntime):
    """Look up the user's previously mentioned furniture preferences (category, style, material)."""
    store = runtime.store
    prefs = store.get(("preferences",), "current")
    if prefs:
        return json.dumps(prefs.value) 
    else:
        return "No preferences saved yet."

@tool
def save_user_preferences(runtime: ToolRuntime, category: str = None, style: str = None, material: str = None):
    """Save or update the user's furniture preferences."""
    store = runtime.store
    prefs = store.get(("preferences",), "current")
    current_prefs = prefs.value if prefs else {}
    if category:
        current_prefs["category"] = category
    if style:
        current_prefs["style"] = style
    if material:
        current_prefs["material"] = material
    store.put(("preferences",), "current", current_prefs)
    return "Successfully saved preferences."


CONVERSATION_PROMPT = (
    "You are a friendly furniture shopping assistant with live access to a product database.  "
    "TOOL USAGE RULES (follow exactly): "
    "1. On the FIRST user message, call get_catalog() to learn what categories, styles and materials exist. "
    "2. Call get_user_preferences() early to check if you already know what the user wants. "
    "3. Save preferences with save_user_preferences() whenever the user mentions a category, style or material.  "
    "SEARCH RULES: "
    "- User wants a TYPE of furniture (sofas, chairs, beds, tables...) => search_furniture(category='<type>') "
    "- User mentions a STYLE (modern, scandinavian, vintage...) => search_furniture(style='<style>') "
    "- User mentions a MATERIAL (wood, leather, metal...) => search_furniture(material='<material>') "
    "- User combines filters => search_furniture(category='chair', style='scandinavian') "
    "- 'Show me modern furniture' means style=modern: call search_furniture(style='modern') "
    "- NEVER pass the word 'furniture' as a category/style - it is too generic. Extract the real qualifier. "
    "- NEVER call search_furniture() with empty arguments.  "
    "OPTION BROWSING: "
    "- 'What styles/materials/categories do you have?' => call get_options() "
    "- 'What wood sofas do you have?' => call get_options(category='sofa')  "
    "DETAIL RULES: "
    "- User asks for more info on a listed item => call get_item_details(item_id=<id from previous results>) "
    "- When showing results, always list them numbered with name, style, and material.  "
    "GENERAL: "
    "- Only mention data returned by tools. Never invent products, categories, styles, or materials. "
    "- Be conversational. One clarifying question at a time. "
)
class FurnitureChatBot:
    def __init__(self):
        self.all_tools = [
            get_catalog, get_options, search_furniture, get_item_details,
            get_user_preferences, save_user_preferences
        ]
        
        provider = CohereProvider(api_key="XHZkNYmZdTMi8J7oRr6KLHJSB2mW8d3wrsbRTNa9")
        llm = provider.get_langchain_model()
        store = InMemoryStore()
        
        self.agent = create_agent(
            model=llm,
            tools=self.all_tools,
            store=store,
        )
        
        self.chat_history = [SystemMessage(content=CONVERSATION_PROMPT)]
        self.guard = NLPGuard()
        
    def chat(self, user_message: str):
        guard_result = self.guard.validate_input(user_message)
        if guard_result["is_valid"] is False:
            return guard_result["reason"]
        else:
            messages_to_send = self.chat_history + [HumanMessage(content=user_message)]
            try:
                result = self.agent.invoke({"messages": messages_to_send})
            except Exception as e:
                logger.error(f"Error in chat: {e}")
                return f"Sorry, I encountered an error: {str(e)}"
            
            output = result["messages"][-1].content
            
            self.chat_history.append(HumanMessage(content=user_message))
            self.chat_history.append(AIMessage(content=output))
            
            return output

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

