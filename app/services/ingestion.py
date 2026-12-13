import os
import json
import boto3
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# CONFIG
DATA_PATH = "data/gdpr.txt"
INDEX_PATH = "faiss_index"
METADATA_PATH = "metadata.json"

def load_and_chunk():
    """
    Simulates Hierarchical Chunking:
    1. Load text.
    2. Split into large 'Parent' chunks (logical sections).
    3. Split Parents into small 'Child' chunks (for embedding).
    """
    print(f"Loading {DATA_PATH}...")
    loader = TextLoader(DATA_PATH)
    raw_docs = loader.load()
    
    # 1. Parent Splitter (Large Context) - approx 1000 chars or logical paragraphs
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    parent_docs = parent_splitter.split_documents(raw_docs)
    
    # 2. Child Splitter (Small Retrieval Units) - 200 chars
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    
    all_child_docs = []
    parent_map = {} # Maps child_id -> parent_text
    
    print("Generating Parent-Child chunks...")
    for i, parent in enumerate(parent_docs):
        parent_id = str(i)
        # Store parent text in a map (simulating a Doc Store like DynamoDB/Redis)
        parent_map[parent_id] = parent.page_content
        
        # Create children
        child_chunks = child_splitter.split_text(parent.page_content)
        for child_text in child_chunks:
            # Create a document for the child, but store the PARENT ID in metadata
            doc = Document(
                page_content=child_text,
                metadata={"parent_id": parent_id}
            )
            all_child_docs.append(doc)

    print(f"Created {len(parent_docs)} parents and {len(all_child_docs)} children.")
    return all_child_docs, parent_map

def generate_index():
    # 1. Get Data
    child_docs, parent_map = load_and_chunk()
    
    # 2. Setup Bedrock Embeddings
    # NOTE: Ensure you enabled 'Titan Text Embeddings V2' in AWS Console
    print("Connecting to AWS Bedrock...")
    embeddings = BedrockEmbeddings(
        client=boto3.client("bedrock-runtime", region_name="us-east-1"),
        model_id="amazon.titan-embed-text-v2:0"
    )
    
    # 3. Create Vector Store (FAISS)
    # This embeds all 'child_docs' and builds the index
    print("Embedding documents (this may take a moment)...")
    vectorstore = FAISS.from_documents(child_docs, embeddings)
    
    # 4. Save to Disk (Simulating S3 upload)
    print("Saving index and metadata...")
    vectorstore.save_local(INDEX_PATH)
    
    # Save the Parent Map separately
    with open(METADATA_PATH, "w") as f:
        json.dump(parent_map, f)
        
    print("Ingestion Complete. Artifacts saved.")

if __name__ == "__main__":
    generate_index()