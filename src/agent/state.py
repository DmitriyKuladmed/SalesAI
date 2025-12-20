"""State definition for LangGraph agent."""

from typing import TypedDict, List, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State of the sales assistant agent."""
    
    # Messages in the conversation
    messages: Annotated[List, add_messages]
    
    # Current user query
    user_query: str
    
    # Search results from price list
    search_results: List[dict]
    
    # Agent's response
    response: str
    
    # Session metadata
    thread_id: str



