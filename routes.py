import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

import state
from dependencies import get_pipeline

# Import custom exception base class to catch pipeline-specific errors
from lipsync_pipeline_optimized_current_yash import LipSyncPipeline
from schemas import FineTuningRequest, InferenceRequest

router = APIRouter(
    prefix="/flamai-lipsync-fintune",
)

logger = logging.getLogger("Lipsync v3")

@router.get("/health")
async def health_endpoint():
    return {"status": "ok"}

@router.post("/run-fine-tuning")
async def run_fine_tuning_endpoint(
    req: FineTuningRequest, 
    pipeline: LipSyncPipeline = Depends(get_pipeline)
):
    """
    BLOCKING Endpoint.
    Sequential Execution: Uses async lock.
    """
    logger.info(f"Received Fine-Tuning Request for {req.project_id}. Waiting for lock...")
    
    async with state.fine_tuning_lock:
        logger.info(f"Lock acquired. Starting Fine-Tuning for {req.project_id}")
        
        try:
            req_dict = req.model_dump()
            
            # Run blocking code
            result = await run_in_threadpool(pipeline.run_fine_tuning, req_dict)
            
            # Note: If run_fine_tuning hasn't been updated to raise exceptions yet, 
            # we keep the None check. If it has, this check is redundant but harmless.
            if result is None:
                raise HTTPException(status_code=500, detail="Pipeline returned None")
            
            return result
        except Exception as e:
            # Catch unexpected system errors
            logger.error(f"System Error during fine-tuning {req.project_id}: {e}")
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            logger.info(f"Fine-Tuning finished for {req.project_id}. Lock released.")


# @router.post("/run-optimized-inference")
# async def run_inference_endpoint(
#     req: InferenceRequest, 
#     pipeline: LipSyncPipeline = Depends(get_pipeline)
# ):
#     """
#     BLOCKING Endpoint.
#     Parallel Execution: Uses ThreadPool.
#     """
#     logger.info(f"Received Inference Request for {req.project_id}")
    
#     try:
#         req_dict = req.model_dump()
        
#         # 1. Run blocking code in threadpool
#         # The pipeline now RAISES exceptions on failure, so we don't need to check for None
#         inference_response = await run_in_threadpool(pipeline.run_optimized_inference, req_dict)
        
#         # 2. Return result directly
#         # The pipeline returns the standard {"status": 200, "data": ...} format now
#         return inference_response
#     except Exception as e:
#         # Catch generic crashes
#         logger.error(f"Critical Error during inference {req.project_id}: {e}", exc_info=True)
#         raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")