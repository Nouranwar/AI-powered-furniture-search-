import os

from sqlalchemy import Column, Integer, String, DateTime, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

from ..config.logs import logger

# Separate database for chat history
curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)
db_dir = os.path.join(main_dir, 'data', 'database')
os.makedirs(db_dir, exist_ok=True)

ChatBase = declarative_base()
chat_engine = create_engine(f'sqlite:///{db_dir}/chat_history.db', echo=False)
ChatSession = sessionmaker(bind=chat_engine)


class ChatHistory(ChatBase):
    """SQLAlchemy model for the chat_history table."""
    __tablename__ = 'chat_history'

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False)
    role = Column(String, nullable=False)
    content = Column(String, nullable=False)
    timestamp = Column(DateTime, default=func.now())


# Create the table if it doesn't exist
ChatBase.metadata.create_all(chat_engine)
