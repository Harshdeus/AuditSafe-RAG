import time
from fastapi import FastAPI, HTTPException
from app.models.api_schemas import QueryRequest, QueryResponse
from app.services.retrieval import RetrievalService
from app.services.generation import GenerationService
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Initialize App
app = FastAPI(title="AuditSafe RAG API", version="1.0.0")

# Global Service Instances (Singleton Pattern)
# We load these ONCE when the server starts.
retrieval_service = None
generation_service = None

app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
async def read_root():
    return FileResponse("app/static/index.html")

@app.on_event("startup")
def startup_event():
    global retrieval_service, generation_service
    print("--- STARTUP: Loading Models & Indexes ---")
    try:
        retrieval_service = RetrievalService()
        generation_service = GenerationService()
        print("--- STARTUP: Ready ---")
    except Exception as e:
        print(f"--- STARTUP FAILED: {e} ---")
        # In production, we would want the container to crash loop here so k8s knows it's broken
        raise e

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    start_time = time.time()
    
    # 1. Retrieve
    # We use a strict threshold. If no docs found, we short-circuit.
    context_chunks = retrieval_service.search(request.query)
    
    if not context_chunks:
        return QueryResponse(
            answer="I could not find any relevant policy documents to answer your question.",
            sources=[],
            latency_seconds=time.time() - start_time
        )
    
    # 2. Generate
    answer = generation_service.generate_response(request.query, context_chunks)
    
    # 3. Respond
    return QueryResponse(
        answer=answer,
        sources=context_chunks,
        latency_seconds=time.time() - start_time
    )

@app.get("/health")
def health_check():
    """K8s/AWS Load Balancer health check endpoint"""
    if retrieval_service and generation_service:
        return {"status": "healthy"}
    else:
        raise HTTPException(status_code=503, detail="Services not initialized")