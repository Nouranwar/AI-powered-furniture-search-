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

    def get_messages(self, session_id: str, user_id: str = None):
        try:
            query = self.session.query(ChatHistory).filter_by(session_id=session_id)
            if user_id:
                query = query.filter_by(user_id=user_id)
            messages = query.all()

            return [{"role": msg.role, "content": msg.content} for msg in messages]
        
        except SQLAlchemyError as e:
            logger.error("Error retrieving chat history: %s", e)
            return []
