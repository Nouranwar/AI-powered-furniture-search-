from flask import Blueprint, request, jsonify
from langchain_core.messages import HumanMessage, AIMessage
from src.SqliteDatabase.chat_history_db import ChatHistoryDB
from src.LLM.chatbot import FurnitureChatBot

chatbot_route = Blueprint("chatbot_route", __name__)

chatbot = FurnitureChatBot()
chat_history_db = ChatHistoryDB()

@chatbot_route.route("/chat/<user_id>/<session_id>", methods=["POST"])
def chat(user_id, session_id):
    try:
        data = request.get_json() or {}
        message = data["message"]

        if not message:
            return jsonify({
                "error": "message is required in the JSON body"
            }), 400

        # Get previous conversation from database
        db_history = chat_history_db.get_messages(
            user_id=user_id,
            session_id=session_id
        )

        langchain_history = []

        for msg in db_history:
            if msg["role"] == "user":
                langchain_history.append(
                    HumanMessage(content=msg["content"])
                )
            elif msg["role"] == "assistant":
                langchain_history.append(
                    AIMessage(content=msg["content"])
                )

        # Keep the original system message
        chatbot.chat_history = (
            chatbot.chat_history[:1] + langchain_history
        )

        # Send new message to chatbot
        response = chatbot.chat(message)

        # Save user message
        chat_history_db.add_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=message
        )

        # Save assistant response
        chat_history_db.add_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=response
        )

        return jsonify({
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
            "response": response
        }), 200

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500
