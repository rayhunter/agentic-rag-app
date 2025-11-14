"""OpenSearch vector store implementation."""
from typing import List, Dict, Optional
from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)


class OpenSearchVectorStore:
    """Vector store using OpenSearch for RAG."""
    
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        index_name: str,
        embedding_model: str,
        use_ssl: bool = False,
    ):
        """
        Initialize OpenSearch vector store.
        
        Args:
            host: OpenSearch host
            port: OpenSearch port
            user: OpenSearch user
            password: OpenSearch password
            index_name: Name of the index
            embedding_model: Name of the sentence transformer model
            use_ssl: Whether to use SSL
        """
        self.index_name = index_name
        
        # Initialize OpenSearch client
        self.client = OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_auth=(user, password),
            use_ssl=use_ssl,
            verify_certs=False,
            ssl_show_warn=False,
        )
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Create index if it doesn't exist
        self._create_index()
    
    def _create_index(self):
        """Create OpenSearch index with appropriate mappings."""
        if self.client.indices.exists(index=self.index_name):
            # Check if the index has the correct mapping
            try:
                mapping = self.client.indices.get_mapping(index=self.index_name)
                has_knn = "embedding" in mapping[self.index_name]["mappings"]["properties"]
                if has_knn and mapping[self.index_name]["mappings"]["properties"]["embedding"]["type"] == "knn_vector":
                    logger.info(f"Index {self.index_name} already exists with correct mappings")
                    return
                else:
                    logger.warning(f"Index {self.index_name} exists but without correct knn_vector mapping. Deleting and recreating...")
                    self.client.indices.delete(index=self.index_name)
            except Exception as e:
                logger.warning(f"Could not verify index mapping: {e}. Recreating index...")
                self.client.indices.delete(index=self.index_name)
        
        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                }
            },
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.embedding_dim,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                            "parameters": {"ef_construction": 128, "m": 24},
                        },
                    },
                    "metadata": {"type": "object", "enabled": True},
                }
            },
        }
        
        self.client.indices.create(index=self.index_name, body=index_body)
        logger.info(f"Created index: {self.index_name}")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        return self.embedding_model.encode(text).tolist()
    
    def add_documents(self, documents: List[Dict[str, any]]) -> bool:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of documents with 'text' and 'metadata' fields
            
        Returns:
            Success status
        """
        try:
            for doc in documents:
                embedding = self.embed_text(doc["text"])
                
                body = {
                    "text": doc["text"],
                    "embedding": embedding,
                    "metadata": doc.get("metadata", {}),
                }
                
                self.client.index(index=self.index_name, body=body)
            
            # Refresh index to make documents searchable
            self.client.indices.refresh(index=self.index_name)
            logger.info(f"Added {len(documents)} documents to {self.index_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            return False
    
    def search(
        self, 
        query: str, 
        top_k: int = 5, 
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict[str, any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of matching documents with scores
        """
        try:
            query_embedding = self.embed_text(query)
            
            search_body = {
                "size": top_k,
                "query": {
                    "knn": {
                        "embedding": {
                            "vector": query_embedding,
                            "k": top_k,
                        }
                    }
                },
            }
            
            # Add metadata filters if provided
            if filter_metadata:
                search_body["query"] = {
                    "bool": {
                        "must": [
                            {"knn": {"embedding": {"vector": query_embedding, "k": top_k}}},
                        ],
                        "filter": [
                            {"term": {f"metadata.{key}": value}}
                            for key, value in filter_metadata.items()
                        ],
                    }
                }
            
            response = self.client.search(index=self.index_name, body=search_body)
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append({
                    "text": hit["_source"]["text"],
                    "metadata": hit["_source"]["metadata"],
                    "score": hit["_score"],
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching: {str(e)}")
            return []
    
    def delete_index(self):
        """Delete the index."""
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
            logger.info(f"Deleted index: {self.index_name}")
    
    def get_stats(self) -> Dict[str, any]:
        """Get index statistics."""
        try:
            stats = self.client.indices.stats(index=self.index_name)
            count = self.client.count(index=self.index_name)
            
            return {
                "document_count": count["count"],
                "index_size": stats["indices"][self.index_name]["total"]["store"]["size_in_bytes"],
                "index_name": self.index_name,
            }
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            return {}
