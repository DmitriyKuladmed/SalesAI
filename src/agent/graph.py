"""LangGraph agent definition."""

import os
from pathlib import Path
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

from src.agent.state import AgentState
from src.tools.price_search import create_price_search_tool, PriceListSearchTool
from src.storage.sqlite import get_sqlite_checkpoint

load_dotenv()


class SalesAssistantAgent:
    """Russian-language sales assistant agent."""
    
    def __init__(self, price_search_tool: PriceListSearchTool = None):
        """
        Initialize sales assistant agent.
        
        Args:
            price_search_tool: Optional PriceListSearchTool instance
        """
        self.price_search_tool = price_search_tool or create_price_search_tool()
        self.llm = self._get_llm()
        self.graph = self._build_graph()
    
    def _get_llm(self):
        """Get LLM instance based on environment variables."""
        # Check for Anthropic first
        if os.getenv("ANTHROPIC_API_KEY"):
            model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
            return ChatAnthropic(
                model=model,
                anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
                temperature=0.3
            )
        
        # Default to OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Either OPENAI_API_KEY or ANTHROPIC_API_KEY must be set")
        
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            temperature=0.3
        )
    
    def _create_tools(self):
        """Create LangChain tools from price search tool."""
        from langchain_core.tools import tool
        
        @tool
        def search_price_list(query: str) -> str:
            """
            Ищет услуги и цены в прайс-листе по запросу пользователя.
            
            Args:
                query: Поисковый запрос на русском языке
                
            Returns:
                JSON строка с результатами поиска
            """
            results = self.price_search_tool.search(query, k=5)
            
            if not results:
                return "В прайс-листе не найдено услуг по данному запросу."
            
            # Format results
            formatted = []
            for r in results:
                service_info = f"Услуга: {r['service_name']}"
                if r['category']:
                    service_info += f"\nКатегория: {r['category']}"
                if r['price']:
                    service_info += f"\nЦена: {r['price']} руб."
                if r['description']:
                    service_info += f"\nОписание: {r['description']}"
                formatted.append(service_info)
            
            return "\n\n".join(formatted)
        
        @tool
        def search_by_category(category: str) -> str:
            """
            Ищет все услуги в указанной категории.
            
            Args:
                category: Название категории
                
            Returns:
                JSON строка с услугами в категории
            """
            results = self.price_search_tool.search_by_category(category, k=10)
            
            if not results:
                return f"В категории '{category}' не найдено услуг."
            
            formatted = []
            for r in results:
                service_info = f"Услуга: {r['service_name']}"
                if r['price']:
                    service_info += f"\nЦена: {r['price']} руб."
                formatted.append(service_info)
            
            return "\n\n".join(formatted)
        
        return [search_price_list, search_by_category]
    
    def _build_graph(self) -> StateGraph:
        """Build LangGraph state graph."""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("agent", self._agent_node)
        
        # Add tool node
        tools = self._create_tools()
        tool_node = ToolNode(tools)
        graph.add_node("tools", tool_node)
        
        # Define edges
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END
            }
        )
        graph.add_edge("tools", "agent")
        
        # Compile with checkpoint
        checkpoint = get_sqlite_checkpoint()
        return graph.compile(checkpointer=checkpoint)
    
    def _agent_node(self, state: AgentState) -> AgentState:
        """Agent node that processes messages and decides on tool usage."""
        messages = state.get("messages", [])
        
        # Get last user message for query extraction
        if messages:
            last_message = messages[-1]
            if isinstance(last_message, HumanMessage):
                state["user_query"] = last_message.content
            else:
                state["user_query"] = str(last_message.content)
        else:
            state["user_query"] = ""
        
        # Build system prompt
        system_prompt = """Ты - русскоязычный ассистент по продажам. Твоя задача - отвечать на вопросы клиентов о доступных услугах и их стоимости.

Правила:
1. Отвечай ТОЛЬКО на основе информации из прайс-листа. Не придумывай услуги и цены.
2. Если информации нет в прайс-листе, честно скажи об этом.
3. Отвечай вежливо и профессионально на русском языке.
4. Если найдено несколько услуг, перечисли их все с ценами.
5. Используй контекст предыдущих сообщений в диалоге для более точных ответов.
6. Всегда используй инструменты для поиска информации в прайс-листе перед ответом.
"""
        
        # Bind tools to LLM
        tools = self._create_tools()
        llm_with_tools = self.llm.bind_tools(tools)
        
        # Build messages with system prompt
        llm_messages = [SystemMessage(content=system_prompt)]
        llm_messages.extend(messages)
        
        # Get response from LLM
        response = llm_with_tools.invoke(llm_messages)
        
        # Update state
        state["messages"].append(response)
        if hasattr(response, 'content') and response.content:
            state["response"] = response.content
        
        return state
    
    def _should_continue(self, state: AgentState) -> Literal["continue", "end"]:
        """Determine if we should continue to tools or end."""
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        
        # If last message has tool calls, continue to tools
        if last_message and hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "continue"
        
        # Otherwise end
        return "end"
    
    def invoke(self, message: str, config: dict = None) -> str:
        """
        Invoke agent with a message.
        
        Args:
            message: User message
            config: Optional LangGraph config (with thread_id)
            
        Returns:
            Agent response
        """
        if config is None:
            config = {"configurable": {"thread_id": "default"}}
        
        # Add user message
        human_message = HumanMessage(content=message)
        
        # Invoke graph (state will be loaded from checkpoint if exists)
        result = self.graph.invoke(
            {"messages": [human_message]},
            config=config
        )
        
        # Get last AI message
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                return msg.content
        
        return result.get("response", "")


def create_agent(price_list_path: str = None) -> SalesAssistantAgent:
    """
    Factory function to create sales assistant agent.
    
    Args:
        price_list_path: Optional path to price list file
        
    Returns:
        SalesAssistantAgent instance
    """
    if price_list_path:
        from src.tools.price_search import PriceListSearchTool
        from src.data.loader import load_price_list_from_csv, get_price_list_path
        from src.data.parser import parse_price_list
        import pandas as pd
        
        file_path = Path(price_list_path) if price_list_path else get_price_list_path()
        
        if file_path.suffix == '.csv':
            df = load_price_list_from_csv(str(file_path))
        else:
            from src.data.loader import load_price_list_from_json
            data = load_price_list_from_json(str(file_path))
            df = pd.DataFrame(data)
        
        parsed_df = parse_price_list(df)
        
        embedding_provider = "openai"
        if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            embedding_provider = "anthropic"
        
        price_tool = PriceListSearchTool(
            price_list_df=parsed_df,
            embedding_provider=embedding_provider
        )
        
        return SalesAssistantAgent(price_search_tool=price_tool)
    
    return SalesAssistantAgent()

