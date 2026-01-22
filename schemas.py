from pydantic import BaseModel
from typing import List, Dict, Optional

class FineTuningRequest(BaseModel):
    project_id: str
    source_video_url: str

class AudioAnswerItem(BaseModel):
    answer_id: str
    audio_answer: str

class InferenceRequest(BaseModel):
    project_id: str
    rag_item_id: str
    question_id: str
    
    # --- NEW: URL Fields (Required) ---
    sample_video_url: str
    checkpoint_url: str
    checkpoint_csv_url: str
    
    # --- Audio Fields ---
    # Default to empty dict/list if not provided
    default_audio_urls: Optional[Dict[str, str]] = {}
    answer_audio_urls: Optional[List[AudioAnswerItem]] = []

    # --- OLD: Legacy Fields (Optional) ---
    # Keeping these as optional prevents 422 errors if they are missing
    local_video_path: Optional[str] = None
    checkpoint_local_path: Optional[str] = None
    path_to_csv: Optional[str] = None