#!/usr/bin/env python3
"""
Worker service for processing requests with batching.
This runs inside the worker container.
"""

import asyncio
import json
import logging
import os
import time
from typing import Dict, List
import aiohttp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
BASETEN_API_KEY = os.getenv("BASETEN_API_KEY")
BASETEN_ENDPOINT = "https://model-qelg6953.api.baseten.co/environments/production/predict"
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "4"))
MAX_WAIT_TIME = float(os.getenv("MAX_WAIT_TIME", "0.1"))

if not BASETEN_API_KEY:
    raise ValueError("BASETEN_API_KEY environment variable is required")

# FastAPI app
app = FastAPI(title="Text Processing Worker")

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

# Batch processor
class BatchProcessor:
    def __init__(self, max_batch_size: int, max_wait_time: float):
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.queue = []
        self.results = {}
        self.processing = False
    
    async def add_request(self, request_id: str, data: dict) -> dict:
        """Add a request to the batch queue and wait for its result."""
        future = asyncio.Future()
        self.queue.append((request_id, data, future))
        
        # Start processing if not already running
        if not self.processing:
            asyncio.create_task(self._process_batch())
            
        return await future
    
    async def _process_batch(self):
        """Process a batch of requests."""
        if self.processing or not self.queue:
            return
            
        self.processing = True
        
        # Wait for more requests up to max_wait_time or until we reach max_batch_size
        start_time = time.time()
        while (len(self.queue) < self.max_batch_size and 
               (time.time() - start_time) < self.max_wait_time and
               len(self.queue) > 0):
            await asyncio.sleep(0.01)
        
        # Take all available requests up to max_batch_size
        batch = self.queue[:self.max_batch_size]
        self.queue = self.queue[self.max_batch_size:]
        
        if not batch:
            self.processing = False
            return
            
        # Process the batch
        try:
            request_ids, batch_data, futures = zip(*batch)
            results = await self._process_batch_internal(batch_data)
            
            # Set results for each request
            for request_id, result in zip(request_ids, results):
                if not futures[request_ids.index(request_id)].done():
                    futures[request_ids.index(request_id)].set_result(result)
        except Exception as e:
            # Set exception for all requests in the batch
            for _, _, future in batch:
                if not future.done():
                    future.set_exception(e)
        finally:
            self.processing = False
            # Process any remaining requests
            if self.queue:
                asyncio.create_task(self._process_batch())
    
    async def _process_batch_internal(self, batch_data: List[Dict]) -> List[Dict]:
        """Process a batch of data by making concurrent calls to Baeten API."""
        # For this API, we'll make concurrent individual calls
        # In a future version, we could try true batching if the API supports it
        tasks = []
        for data in batch_data:
            task = self._process_single_item(data)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "error": str(result),
                    "input": batch_data[i]
                })
            else:
                processed_results.append(result)
                
        return processed_results
    
    async def _process_single_item(self, data: Dict) -> Dict:
        """Process a single item with the Baeten API."""
        headers = {
            "Authorization": f"Api-Key {BASETEN_API_KEY}",
            "Content-Type": "application/json"
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    BASETEN_ENDPOINT,
                    json=data,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result
                    else:
                        error_text = await response.text()
                        raise Exception(f"Baeten API error {response.status}: {error_text}")
        except Exception as e:
            raise e

# Global batch processor
batch_processor = BatchProcessor(MAX_BATCH_SIZE, MAX_WAIT_TIME)

# API endpoints
@app.post("/process", response_model=ProcessResponse)
async def process_request(request: ProcessRequest):
    """Process a single request."""
    try:
        request_id = f"req_{int(time.time()*1000000)}_{id(request)}"
        result = await batch_processor.add_request(request_id, request.dict())
        return ProcessResponse(**result)
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process_batch")
async def process_batch(requests: List[ProcessRequest]):
    """Process a batch of requests."""
    try:
        request_dicts = [req.dict() for req in requests]
        results = await batch_processor.process_batch(request_dicts)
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