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
from .prompt_guard import NLPGuard
from src.retrieval.bm25_retriever import FurnitureBM25Retriever, tokenize
from src.retrieval.cohere_retriever import FurnitureCohereRetriever

bm25_retriever = FurnitureBM25Retriever()
cohere_retriever = FurnitureCohereRetriever()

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
def search_furniture(name: str = None, category: str = None, style: str = None, material: str = None,
                     query: str = None, min_price: float = None, max_price: float = None):
    """Search furniture matching the user's preferences.
    IMPORTANT: You MUST pass what the user is looking for into one of the filters. Never call this tool with empty arguments.
    Supports optional price bounds via ``min_price`` and ``max_price``. Only items whose ``price`` field falls
    within the inclusive range are returned.
    """
    # Initialize an empty list to store all provided text filters
    query_parts = []
    if name: 
        query_parts.append(name)
    if style:
        query_parts.append(style)
    if material:
        query_parts.append(material)
    if category:
        query_parts.append(category)
    if query:
        query_parts.append(query)

    # Ensure at least one text argument was provided, as vector search requires text
    if not query_parts:
        return json.dumps({"error": "You called search_furniture with no text-based arguments! Price bounds alone are not enough for vector search. Please specify at least one of: name, category, style, material, or query."})

    # Combine all the filters into a single search string
    search_text = " ".join(query_parts)

    # Perform a vector search using Cohere, requesting the top 5 most relevant items
    raw_results_json = cohere_retriever.search(search_text, top_k=5)

    # Safely parse the JSON response from the retriever, defaulting to an empty list on failure
    try:
        results = json.loads(raw_results_json)
        if not isinstance(results, list):
            results = []
    except Exception:
        results = []

    # If the user specified a price range, manually filter the returned results
    if min_price is not None or max_price is not None:
        filtered = []
        for item in results:
            # Safely extract the item's price
            try:
                price = item.get("price")
            except Exception:
                price = 0.0
                
            # Skip items that fall outside the requested price bounds
            if min_price is not None and price < min_price:
                continue
            if max_price is not None and price > max_price:
                continue
                
            filtered.append(item)
        results = filtered

    # Handle the case where no items were found or all items were filtered out
    if not results:
        return json.dumps({"error": "No furniture found. If you applied a price range, try widening it."})

    return json.dumps(results, indent=4)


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

    "GENERAL: "
    "- Only mention data returned by tools. Never invent products, categories, styles, or materials. "
    "- Be conversational. One clarifying question at a time. " 
)

class FurnitureChatBot:
    def __init__(self):
        self.all_tools = [
            get_catalog, get_options, search_furniture, 
            get_user_preferences, save_user_preferences
        ]
        
        provider = OllamaProvider(use_cloud=False)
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

