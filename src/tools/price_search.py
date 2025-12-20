"""RAG tool for searching services and prices in the price list."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_anthropic import AnthropicEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


class PriceListSearchTool:
    """Tool for semantic search in price list using RAG."""
    
    def __init__(
        self,
        price_list_df: pd.DataFrame,
        db_path: Optional[str] = None,
        embedding_provider: str = "openai"
    ):
        """
        Initialize price list search tool.
        
        Args:
            price_list_df: DataFrame with price list data
            db_path: Path to ChromaDB database (optional)
            embedding_provider: "openai" or "anthropic"
        """
        self.price_list_df = price_list_df
        self.db_path = db_path or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.embedding_provider = embedding_provider
        
        # Initialize embeddings
        self.embeddings = self._get_embeddings()
        
        # Initialize vector store
        self.vector_store = self._initialize_vector_store()
    
    def _get_embeddings(self):
        """Get embeddings model based on provider."""
        if self.embedding_provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
            return AnthropicEmbeddings(anthropic_api_key=api_key)
        else:  # default to OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            return OpenAIEmbeddings(openai_api_key=api_key)
    
    def _initialize_vector_store(self) -> Chroma:
        """Initialize ChromaDB vector store with price list data."""
        # Create documents from price list
        documents = []
        metadatas = []
        
        for idx, row in self.price_list_df.iterrows():
            # Create document text
            doc_text = f"Услуга: {row.get('service_name', '')}"
            
            if row.get('category'):
                doc_text += f"\nКатегория: {row['category']}"
            
            if row.get('description'):
                doc_text += f"\nОписание: {row['description']}"
            
            if row.get('price'):
                doc_text += f"\nЦена: {row['price']} руб."
            
            # Add full text for better search
            if row.get('full_text'):
                doc_text += f"\n{row['full_text']}"
            
            documents.append(Document(
                page_content=doc_text,
                metadata={
                    'service_name': row.get('service_name', ''),
                    'category': row.get('category', ''),
                    'price': row.get('price'),
                    'price_str': str(row.get('price_str', '')),
                    'description': row.get('description', ''),
                    'index': idx
                }
            ))
        
        # Create or load ChromaDB
        persist_directory = str(Path(self.db_path).absolute())
        
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=persist_directory,
            collection_name="price_list"
        )
        
        return vector_store
    
    def search(
        self,
        query: str,
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for services in price list.
        
        Args:
            query: Search query in Russian
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of dictionaries with service information
        """
        # Perform similarity search
        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter_dict
        )
        
        # Format results
        formatted_results = []
        for doc, score in results:
            metadata = doc.metadata
            formatted_results.append({
                'service_name': metadata.get('service_name', ''),
                'category': metadata.get('category', ''),
                'price': metadata.get('price'),
                'price_str': metadata.get('price_str', ''),
                'description': metadata.get('description', ''),
                'content': doc.page_content,
                'relevance_score': float(score)
            })
        
        return formatted_results
    
    def search_by_category(self, category: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Search services by category.
        
        Args:
            category: Category name
            k: Number of results
            
        Returns:
            List of services in the category
        """
        return self.search(
            query=f"категория {category}",
            k=k,
            filter_dict={"category": category}
        )
    
    def get_service_info(self, service_name: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific service.
        
        Args:
            service_name: Name of the service
            
        Returns:
            Service information dictionary or None if not found
        """
        results = self.search(query=service_name, k=1)
        
        if results and results[0]['service_name'].lower() == service_name.lower():
            return results[0]
        
        return None


def create_price_search_tool(price_list_path: Optional[str] = None) -> PriceListSearchTool:
    """
    Factory function to create PriceListSearchTool.
    
    Args:
        price_list_path: Optional path to price list CSV/JSON
        
    Returns:
        Initialized PriceListSearchTool instance
    """
    from src.data.loader import load_price_list_from_csv, get_price_list_path
    from src.data.parser import parse_price_list
    
    # Load price list
    if price_list_path:
        file_path = Path(price_list_path)
    else:
        file_path = get_price_list_path()
    
    if file_path.suffix == '.csv':
        df = load_price_list_from_csv(str(file_path))
    else:
        from src.data.loader import load_price_list_from_json
        data = load_price_list_from_json(str(file_path))
        df = pd.DataFrame(data)
    
    # Parse price list
    parsed_df = parse_price_list(df)
    
    # Determine embedding provider
    embedding_provider = "openai"
    if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        embedding_provider = "anthropic"
    
    # Create tool
    return PriceListSearchTool(
        price_list_df=parsed_df,
        embedding_provider=embedding_provider
    )



