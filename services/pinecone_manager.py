# services/pinecone_manager.py

from pinecone import Pinecone
from fastapi import HTTPException
import asyncio

class PineconeManager:
    """Handles interactions with the Pinecone vector database."""
    def __init__(self, api_key: str, environment: str, index_name: str):
        if not api_key or not environment or not index_name:
            raise ValueError("Pinecone API key, environment, and index name are required.")
        self.pinecone_client = Pinecone(api_key=api_key, environment=environment)
        self.index_name = index_name
        self.pinecone_index = None

    def connect_to_index(self):
        """
        Connects to the specified Pinecone index.
        Note: This assumes the index already exists. For production, consider
        adding logic to create the index if it doesn't exist.
        """
        try:
            self.pinecone_index = self.pinecone_client.Index(self.index_name)
            print(f"DEBUG: Connected to Pinecone index '{self.index_name}'. Index description: {self.pinecone_index.describe_index_stats()}")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to connect to Pinecone index '{self.index_name}': {str(e)}. Ensure the index exists and your API key/environment are correct."
            )

    def upsert_vectors(self, vectors_data: list[tuple]) -> int:
        """Upserts a list of vectors into the Pinecone index."""
        if not self.pinecone_index:
            raise HTTPException(status_code=500, detail="Pinecone index not initialized.")

        if vectors_data:
            print(f"DEBUG: Upserting {len(vectors_data)} vectors to Pinecone...")
            self.pinecone_index.upsert(vectors=vectors_data)
            print(f"DEBUG: Successfully upserted {len(vectors_data)} vectors.")
            return len(vectors_data)
        return 0

    def query_index(self, vector: list[float], top_k: int = 10, include_metadata: bool = True):
        """
        Queries the Pinecone index for relevant vectors.
        Increased top_k to retrieve a larger pool for re-ranking.
        """
        if not self.pinecone_index:
            raise HTTPException(status_code=500, detail="Pinecone index not initialized.")

        return self.pinecone_index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=include_metadata
        )

    def clear_index(self):
        """Clears all vectors from the Pinecone index."""
        if not self.pinecone_index:
            raise HTTPException(status_code=500, detail="Pinecone index not initialized.")

        print(f"DEBUG: Clearing all vectors from Pinecone index '{self.index_name}'...")
        self.pinecone_index.delete(delete_all=True)
        print(f"DEBUG: Successfully cleared all vectors from Pinecone index '{self.index_name}'.")

    async def wait_for_indexing(self, expected_count: int, max_wait_time: int, check_interval: int):
        """
        Waits for Pinecone index to reflect the upserted vectors.
        This is a best-effort wait due to eventual consistency.
        """
        current_wait_time = 0
        while current_wait_time < max_wait_time:
            stats = self.pinecone_index.describe_index_stats()
            total_vector_count = sum(namespace_stats.vector_count for namespace_stats in stats.namespaces.values())

            print(f"DEBUG: Waiting for Pinecone index. Current vector count: {total_vector_count}, Expected: {expected_count} (or >0). Waited: {current_wait_time}s")
            if total_vector_count >= expected_count and expected_count > 0:
                print("DEBUG: Pinecone index appears ready.")
                return True
            elif expected_count == 0 and total_vector_count == 0:
                print("DEBUG: No items to store, Pinecone index remains empty as expected.")
                return True # No items were upserted, so no need to wait for them

            await asyncio.sleep(check_interval)
            current_wait_time += check_interval
        print(f"WARNING: Pinecone index did not reflect upserted vectors after {max_wait_time} seconds. Proceeding anyway.")
        return False
