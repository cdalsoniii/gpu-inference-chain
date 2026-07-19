#!/usr/bin/env python3
"""
Entrypoint service for distributing requests to workers.
This runs inside the entrypoint container.
"""

import asyncio
import logging
import os
import time
from typing import List
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
BASETEN_API_KEY = os.getenv("BASETEN_API_KEY")
WORKER_SERVICE_NAME = os.getenv("WORKER_SERVICE_NAME", "text-processing-worker")

if not BASETEN_API_KEY:
    raise ValueError("BASETEN_API_KEY environment variable is required")

# FastAPI app
app = FastAPI(title="Text Processing Entrypoint")

# Request/Response models
class ProcessRequest(BaseModel):
    prompt: str

class ProcessResponse(BaseModel):
    id: str
    choices: list
    created: int
    model: str
    object: str
    usage: dict

# Entrypoint that distributes requests to workers
class Entrypoint:
    def __init__(self, worker_service_name: str):
        self.worker_service_name = worker_service_name
        # In a real deployment, this would use service discovery
        # For now, we'll use a placeholder - in practice, this would be resolved
        # by the service mesh or Kubernetes DNS
        self.worker_url = f"http://{worker_service_name}:8000"
    
    async def process_request(self, request_data: dict) -> dict:
        """Process a single request by forwarding to a worker."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.worker_url}/process",
                    json=request_data,
                    timeout=30.0
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as e:
                raise Exception(f"Worker service error: {str(e)}")
    
    async def process_batch(self, requests: List[dict]) -> List[dict]:
        """Process a batch of requests by distributing to workers."""
        # Create tasks for each request
        tasks = []
        for request in requests:
            task = asyncio.create_task(self.process_request(request))
            tasks.append(task)
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "error": str(result),
                    "input": requests[i] if i < len(requests) else None
                })
            else:
                processed_results.append(result)
                
        return processed_results

# Global entrypoint
entrypoint = Entrypoint(WORKER_SERVICE_NAME)

# API endpoints
@app.post("/process", response_model=ProcessResponse)
async def process_request(request: ProcessRequest):
    """Process a single request."""
    try:
        result = await entrypoint.process_request(request.dict())
        return ProcessResponse(**result)
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process_batch")
async def process_batch(requests: List[ProcessRequest]):
    """Process a batch of requests."""
    try:
        request_dicts = [req.dict() for req in requests]
        results = await entrypoint.process_batch(request_dicts)
        return results
    except Exception as e:
        logger.error(f"Error processing batch: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.get("/ready")
async def readiness_check():
    """Readiness check endpoint."""
    return {"status": "ready"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)