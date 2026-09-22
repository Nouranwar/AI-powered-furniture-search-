from sqlalchemy.exc import SQLAlchemyError
from ..config.logs import logger
from .chat_history_base import ChatHistory, ChatSession


class ChatHistoryDB:
    def __init__(self):
        self.session = ChatSession()
        logger.info("Chat history database initialized successfully.")

    def add_message(self, session_id: str, role: str, content: str, user_id: str = None):
        try:
            new_message = ChatHistory(session_id=session_id, role=role, content=content, user_id=user_id)
            self.session.add(new_message)
            self.session.commit()
        except SQLAlchemyError as e:
            logger.error("Error adding message to chat history: %s", e)
            self.session.rollback()

    def get_messages(self, session_id: str, user_id: str):
        try:
            messages = self.session.query(ChatHistory).filter_by( session_id=session_id, user_id=user_id).all()
            return [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat() if msg.timestamp else None,
                }
                for msg in messages
            ]
        except SQLAlchemyError as e:
            logger.error("Error retrieving chat history: %s", e)
            return []

