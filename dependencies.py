from fastapi import HTTPException
from lipsync_pipeline_optimized_current_yash import LipSyncPipeline
import state

def get_pipeline():
    """
    Dependency that creates a new Pipeline instance 
    but injects the globally loaded DeepSpeech model.
    """
    if state.ds_model_instance is None:
        raise HTTPException(status_code=500, detail="DeepSpeech model not initialized")
    
    # Pass the pre-loaded global model into the new pipeline instance
    return LipSyncPipeline(ds_model=state.ds_model_instance)
