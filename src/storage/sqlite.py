"""SQLite checkpoint storage for LangGraph."""

import os
from pathlib import Path
from typing import Optional
from langgraph.checkpoint.sqlite import SqliteSaver
from dotenv import load_dotenv

load_dotenv()


def get_sqlite_checkpoint(db_path: Optional[str] = None) -> SqliteSaver:
    """
    Create SQLite checkpoint saver for LangGraph.
    
    Args:
        db_path: Optional path to SQLite database file
        
    Returns:
        SqliteSaver instance
    """
    if db_path is None:
        db_path = os.getenv("DATABASE_PATH", "./salesai.db")
    
    # Ensure directory exists
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    
    return SqliteSaver.from_conn_string(f"sqlite:///{db_path}")

