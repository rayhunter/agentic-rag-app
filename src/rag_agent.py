"""RAG Agent using PydanticAI."""
from typing import List, Optional
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel
import logging
import os

from .vector_store import OpenSearchVectorStore

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """Search result from vector store."""
    text: str
    metadata: dict
    score: float


class RAGResponse(BaseModel):
    """Response from the RAG agent."""
    answer: str = Field(description="The answer to the user's question")
    sources: List[str] = Field(description="List of source documents used")
    confidence: str = Field(description="Confidence level: high, medium, or low")


class RAGDependencies(BaseModel):
    """Dependencies for the RAG agent."""
    model_config = {"arbitrary_types_allowed": True}

    vector_store: OpenSearchVectorStore
    top_k: int = 5


class RAGAgent:
    """Agentic RAG system using PydanticAI."""
    
    def __init__(
        self,
        vector_store: OpenSearchVectorStore,
        openai_api_key: str,
        model_name: str = "gpt-4",
        top_k: int = 5,
    ):
        """
        Initialize the RAG agent.

        Args:
            vector_store: OpenSearch vector store instance
            openai_api_key: OpenAI API key
            model_name: OpenAI model name
            top_k: Number of documents to retrieve
        """
        self.vector_store = vector_store
        self.top_k = top_k

        # Set OpenAI API key in environment (required by pydantic-ai 1.16+)
        os.environ['OPENAI_API_KEY'] = openai_api_key

        # Initialize OpenAI model (API key is read from environment)
        self.model = OpenAIModel(model_name)

        # Create PydanticAI agent
        self.agent = Agent(
            model=self.model,
            output_type=RAGResponse,
            system_prompt=self._get_system_prompt(),
            deps_type=RAGDependencies,
        )

        # Register tools
        self._register_tools()
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the agent."""
        return """You are an intelligent RAG (Retrieval-Augmented Generation) assistant.
        
Your role is to:
1. Answer user questions based on retrieved documents from the knowledge base
2. Use the search_documents tool to find relevant information
3. Synthesize information from multiple sources when needed
4. Cite your sources clearly
5. Indicate when you're uncertain or when information is not available
6. Provide concise but comprehensive answers

Always search for relevant documents before answering. Base your answers primarily on the 
retrieved content, and clearly indicate your confidence level."""
    
    def _register_tools(self):
        """Register tools for the agent."""
        
        @self.agent.tool
        async def search_documents(
            ctx: RunContext[RAGDependencies],
            query: str,
        ) -> List[SearchResult]:
            """
            Search for relevant documents in the knowledge base.
            
            Args:
                query: The search query
                
            Returns:
                List of relevant document chunks with metadata
            """
            logger.info(f"Searching for: {query}")
            results = ctx.deps.vector_store.search(query, top_k=ctx.deps.top_k)
            
            return [
                SearchResult(
                    text=r["text"],
                    metadata=r["metadata"],
                    score=r["score"]
                )
                for r in results
            ]
    
    async def query(
        self,
        question: str,
        filter_metadata: Optional[dict] = None,
    ) -> RAGResponse:
        """
        Query the RAG system.
        
        Args:
            question: User's question
            filter_metadata: Optional metadata filters for search
            
        Returns:
            RAG response with answer and sources
        """
        try:
            # Create dependencies
            deps = RAGDependencies(
                vector_store=self.vector_store,
                top_k=self.top_k,
            )
            
            # Run the agent
            result = await self.agent.run(question, deps=deps)
            
            # Access the output based on pydantic-ai's result structure
            # result.output contains the structured response
            return result.output
            
        except Exception as e:
            logger.error(f"Error in RAG query: {str(e)}")
            return RAGResponse(
                answer=f"I encountered an error while processing your question: {str(e)}",
                sources=[],
                confidence="low",
            )
    
    def query_sync(
        self,
        question: str,
        filter_metadata: Optional[dict] = None,
    ) -> RAGResponse:
        """
        Synchronous version of query.
        
        Args:
            question: User's question
            filter_metadata: Optional metadata filters
            
        Returns:
            RAG response
        """
        import asyncio
        
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        return loop.run_until_complete(self.query(question, filter_metadata))
