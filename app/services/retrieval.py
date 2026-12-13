import os
import json
import boto3
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings

# CONFIG
INDEX_PATH = "faiss_index"
METADATA_PATH = "metadata.json"

class RetrievalService:
    def __init__(self):
        self.vectorstore = None
        self.parent_map = {}
        self._load_resources()

    def _load_resources(self):
        """
        Loads the FAISS index and Metadata into memory.
        In production, this happens during container startup (Cold Start).
        """
        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(f"Index not found at {INDEX_PATH}. Run ingestion first.")
            
        print("Loading Bedrock Embeddings...")
        embeddings = BedrockEmbeddings(
            client=boto3.client("bedrock-runtime", region_name="us-east-1"),
            model_id="amazon.titan-embed-text-v2:0"
        )
        
        print("Loading FAISS Index...")
        # allow_dangerous_deserialization is needed because we load a local pickle file
        self.vectorstore = FAISS.load_local(
            INDEX_PATH, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        
        print("Loading Parent Metadata...")
        with open(METADATA_PATH, "r") as f:
            self.parent_map = json.load(f)
            
        print("Retrieval Service Ready.")

    def search(self, query: str, k: int = 3, score_threshold: float = 0.8):
        """
        Performs the search:
        1. Embed query.
        2. Search Vector Store for Child Chunks.
        3. Filter by Score (Thresholding).
        4. Retrieve Parent Text for the matches.
        """
        # score_threshold: 0.0 is perfect match, 1.0 is very different (for L2 distance)
        # Note: FAISS default metric is L2 distance (Lower is better).
        # Some LangChain wrappers normalize this to 0-1 similarity (Higher is better).
        # We will use search_with_score_by_vector to be explicit.
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        relevant_contexts = []
        
        print(f"\n--- Debug: Query '{query}' ---")
        for doc, score in results:
            print(f"Found Chunk: {doc.page_content[:50]}... | Score: {score:.4f}")
            
            # NOTE: For L2 distance, lower is better. 
            # Empirically, for Titan V2, < 0.7 is usually decent. > 1.0 is garbage.
            # Adjust this threshold based on your 'Golden Dataset' later.
            if score > score_threshold:
                print(f"-> SKIPPING: Score {score} > threshold {score_threshold}")
                continue
                
            # Retrieve Parent
            parent_id = doc.metadata.get("parent_id")
            if parent_id and parent_id in self.parent_map:
                parent_text = self.parent_map[parent_id]
                # Deduplicate: Don't add the same parent twice if multiple children matched
                if parent_text not in relevant_contexts:
                    relevant_contexts.append(parent_text)
            else:
                # Fallback if no parent (shouldn't happen in our setup)
                relevant_contexts.append(doc.page_content)
                
        return relevant_contexts

# Singleton instance for the app to use
# usage: from app.services.retrieval import search_engine
# search_engine.search("query")
if __name__ == "__main__":
    # Test Block
    service = RetrievalService()
    # Test 1: Should find data
    hits = service.search("What is the right to erasure?")
    print(f"\nFinal Result:\n{json.dumps(hits, indent=2)}")
    
    # Test 2: Should find NOTHING (Threshold test)
    hits_garbage = service.search("How do I bake a cake?")
    print(f"\nGarbage Result (Should be empty):\n{json.dumps(hits_garbage, indent=2)}")