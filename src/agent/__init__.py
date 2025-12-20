"""LangGraph agent implementation."""

from src.agent.graph import SalesAssistantAgent, create_agent
from src.agent.state import AgentState

# Export graph for LangGraph Studio
def get_graph():
    """Get compiled LangGraph for LangGraph Studio."""
    agent = create_agent()
    return agent.graph

# Export for direct use
__all__ = ["SalesAssistantAgent", "create_agent", "AgentState", "get_graph"]
