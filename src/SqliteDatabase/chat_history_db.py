from sqlalchemy.exc import SQLAlchemyError

from ..config.logs import logger
from .chat_history_base import ChatHistory, ChatSession


class ChatHistoryDB:
    def __init__(self):
        self.session = ChatSession()
        logger.info("Chat history database initialized successfully.")

    def add_message(self, session_id: str, role: str, content: str):
        """Saves a message to the database."""
        try:
            new_message = ChatHistory(session_id=session_id, role=role, content=content)
            self.session.add(new_message)
            self.session.commit()
        except SQLAlchemyError as e:
            logger.error("Error adding message to chat history: %s", e)
            self.session.rollback()

    def get_messages(self, session_id: str):
        """Retrieves all messages for a specific session, ordered by time."""
        try:
            messages = (
                self.session.query(ChatHistory)
                .filter_by(session_id=session_id)
                .order_by(ChatHistory.timestamp.asc())
                .all()
            )
            return [{"role": msg.role, "content": msg.content, "timestamp": str(msg.timestamp)} for msg in messages]
        except SQLAlchemyError as e:
            logger.error("Error retrieving chat history: %s", e)
            return []
