"""
Modal Deployment Script for flamai-lipsync-fintune

This script demonstrates how to deploy the lipsync inference service to Modal.
It includes:
- CUDA 12.4 + PyTorch + TensorFlow setup
- Model downloads during image build
- FastAPI web endpoint deployment with job queue processing
- GPU configuration

To deploy:
1. Install Modal: pip install modal
2. Authenticate: modal setup
3. Deploy: modal deploy modal_app.py
4. Test: modal run modal_app.py::test_inference

For production: modal deploy modal_app.py

Job Queue Pattern:
- POST /run-fine-tuning-dev: Submit a fine-tuning job, returns job_id
- GET /result-dev/{call_id}: Poll for job result (202 = pending, 200 = complete, 404 = expired)
"""

import os
from pathlib import Path

import modal

# =============================================================================
# Configuration
# =============================================================================

APP_NAME = "flamai-lipsync-finetune-dev"
CUDA_VERSION = "12.4.1"  # Match your Dockerfile
PYTHON_VERSION = "3.10"

# Model URLs (as specified by user)
MODEL_URLS = {
    "netG": "https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth",
    "netS": "https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth",
    "deepspeech": "https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/output_graph.pb",
    "pipnet": "https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/pipnet_resnet18_10x68x32x256_300w.pth",
}

# =============================================================================
# Modal Image Definition
# =============================================================================

# Start with CUDA base image (matching your Dockerfile)
image = modal.Image.from_registry(
    f"nvidia/cuda:{CUDA_VERSION}-cudnn-devel-ubuntu22.04",
    add_python=PYTHON_VERSION
)

# Install system dependencies (FFmpeg, image libraries)
image = image.apt_install(
    # FFmpeg and video processing
    "ffmpeg",
    "libavcodec-dev",
    "libavformat-dev", 
    "libavutil-dev",
    "libswscale-dev",
    "libswresample-dev",
    "libavfilter-dev",
    # Image processing libraries
    "zlib1g-dev",
    "libjpeg-dev",
    "libtiff-dev",
    "libfreetype6-dev",
    "liblcms2-dev",
    "libwebp-dev",
    "libopenjp2-7-dev",
    # OpenCV dependencies
    "libgl1-mesa-glx",
    "libglib2.0-0",
    "libsm6",
    "libxext6",
    "libxrender-dev",
    "libgomp1",
    # Utilities
    "wget",
    "curl",
    "ca-certificates",
)

# Install Python dependencies
# Note: Using pip_install for better dependency resolution
image = image.pip_install(
    # Core FastAPI
    "fastapi>=0.116.1",
    "uvicorn>=0.35.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.11.0",
    "python-multipart>=0.0.6",
    "python-dotenv>=1.0.0",
    # Deep Learning - PyTorch (CUDA 12.8 compatible)
    "torch==2.8.0",
    "torchvision==0.23.0", 
    "torchaudio==2.8.0",
    "torchcodec==0.7.0",
    extra_index_url="https://download.pytorch.org/whl/cu128",
)

# Install TensorFlow and other dependencies
image = image.pip_install(
    "tensorflow==2.20.0",
    "opencv-python",
    "Pillow>=11.0.0",
    "timm",
    "torchlm",
    # Audio processing
    "librosa",
    "soundfile",
    "pydub",
    "python-speech-features",
    "resampy",
    # Scientific computing
    "numpy",
    "scipy==1.13.1",
    "pandas",
    # Video processing
    "moviepy",
    # Google Cloud (for GCS integration)
    "google-cloud-storage>=3.4.0",
    "google-auth>=2.40.3",
    # Utilities
    "psutil>=7.1.0",
    "pyyaml>=6.0.0",
    "tqdm",
    # Other ML dependencies
    "transparent-background",
    "lpips",
    "httpx>=0.9.0",
    "nats-py",
)

# Create directory structure and download models
# This happens during image BUILD, so models are cached in the container
model_download_commands = [
    "mkdir -p /app/data/models/lipsync",
]

for model_name, url in MODEL_URLS.items():
    filename = url.split("/")[-1]
    model_download_commands.append(
        f"wget -q {url} -O /app/data/models/lipsync/{filename}"
    )

image = image.run_commands(*model_download_commands)

# Set working directory and environment variables
image = image.workdir("/app")
image = image.env({
    "PYTHONPATH": "/app",
    "PYTHONUNBUFFERED": "1",
    "CUDA_HOME": "/usr/local/cuda",
    
    # Application Settings
    "APP_ENV": "production",
    "DEBUG": "false",
    "LOG_LEVEL": "INFO",
    "HOST": "0.0.0.0",
    "PORT": "8000",
    
    # Service Mode
    "ENABLE_FINE_TUNING": "true",
    "ENABLE_INFERENCE": "false",
    
    # GPU & System Configuration
    "TF_XLA_FLAGS": "--tf_xla_enable_xla_devices=false",
    "CUDA_VISIBLE_DEVICES": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
    
    # Security
    "API_KEY": "12AZPNsO3X8Rr7ejrRZs74ZOrUXeN04i",
    
    # NATS Configuration
    "NATS_HOST": "nats://0.0.0.0:4222",
    "NATS_STREAM_NAME": "LIPSYNC",
    "NATS_STREAM_SUBJECTS": "lipsync.job.>",
})

# Copy application code
# NOTE: This copies files from your local directory to the Modal image
image = image.add_local_dir(
    local_path="./dinet_utils",
    remote_path="/app/dinet_utils"
)
image = image.add_local_dir(
    local_path="./sync_batchnorm", 
    remote_path="/app/sync_batchnorm"
)
image = image.add_local_dir(
    local_path="./utils",
    remote_path="/app/utils"
)
image = image.add_local_dir(
    local_path="./config",
    remote_path="/app/config"
)
image = image.add_local_dir(
    local_path="./models",
    remote_path="/app/models"
)
image = image.add_local_dir(
    local_path="./asserts",
    remote_path="/app/asserts"
)
image = image.add_local_dir(
    local_path="./dataset",
    remote_path="/app/dataset"
)

# Copy main application files
image = image.add_local_file(
    local_path="./lipsync_pipeline_optimized_current_yash.py",
    remote_path="/app/lipsync_pipeline_optimized_current_yash.py"
)
image = image.add_local_file(
    local_path="./settings.py",
    remote_path="/app/settings.py"
)
image = image.add_local_file(
    local_path="./state.py",
    remote_path="/app/state.py"
)
image = image.add_local_file(
    local_path="./schemas.py",
    remote_path="/app/schemas.py"
)
image = image.add_local_file(
    local_path="./dependencies.py",
    remote_path="/app/dependencies.py"
)
image = image.add_local_file(
    local_path="./routes.py",
    remote_path="/app/routes.py"
)
image = image.add_local_file(
    local_path="./gcs_manager.py",
    remote_path="/app/gcs_manager.py"
)
image = image.add_local_file(
    local_path="./data_processing.py",
    remote_path="/app/data_processing.py"
)
image = image.add_local_file(
    local_path="./data_processing_crop_face.py",
    remote_path="/app/data_processing_crop_face.py"
)
image = image.add_local_file(
    local_path="./data_processing_deepspeech.py",
    remote_path="/app/data_processing_deepspeech.py"
)
image = image.add_local_file(
    local_path="./genie_animation.py",
    remote_path="/app/genie_animation.py"
)
image = image.add_local_file(
    local_path="./separate_streams.py",
    remote_path="/app/separate_streams.py"
)
image = image.add_local_file(
    local_path="./train_DINet_clip_original_DS_AMP_FT_parallel_detach.py",
    remote_path="/app/train_DINet_clip_original_DS_AMP_FT_parallel_detach.py"
)
image = image.add_local_file(
    local_path="./webhook_listener.py",
    remote_path="/app/webhook_listener.py"
)
image = image.add_local_file(
    local_path="./lipsync_consumer_nats.py",
    remote_path="/app/lipsync_consumer_nats.py"
)
image = image.add_local_file(
    local_path="./lipsync_pipeline_optimized_current_yash_nats.py",
    remote_path="/app/lipsync_pipeline_optimized_current_yash_nats.py"
)



# =============================================================================
# Modal App Definition
# =============================================================================

app = modal.App(APP_NAME, image=image)

# Create a volume for temporary storage (optional)
temp_volume = modal.Volume.from_name("lipsync-temp", create_if_missing=True)

# =============================================================================
# Job Processing Function - Fine-Tuning
# =============================================================================

@app.function(
    gpu=["H100", "A100-80GB"],  # Can use: "T4", "L4", "A10G", "A100", "H100"
    cpu=16,
    memory=32768,  # 32GB RAM
    timeout=7200,  # 2 hours timeout for fine-tuning jobs
    retries=1,  # Retry once on failure
)
def process_fine_tuning_job(request_dict: dict):
    """
    Process a fine-tuning job asynchronously.
    
    This function is called via .spawn() from the FastAPI endpoint.
    Each job gets its own GPU instance and processes independently.
    
    Args:
        request_dict: Dictionary containing fine-tuning request parameters
            - project_id: str
            - source_video_url: str
            - (other optional parameters)
    
    Returns:
        dict: Result dictionary with project_id and other metadata
    """
    import sys
    sys.path.insert(0, "/app")
    
    import logging

    from lipsync_pipeline_optimized_current_yash import DeepSpeech, LipSyncPipeline

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger("LipSync-JobProcessor")
    
    project_id = request_dict.get("project_id", "unknown")
    logger.info(f"🚀 Starting fine-tuning job for project: {project_id}")
    
    try:
        # Initialize DeepSpeech model
        model_path = "/app/data/models/lipsync/output_graph.pb"
        logger.info(f"Loading DeepSpeech model from: {model_path}")
        
        ds_model = DeepSpeech(model_path)
        logger.info("DeepSpeech model loaded successfully")
        
        # Initialize pipeline
        pipeline = LipSyncPipeline(ds_model)
        logger.info("LipSync Pipeline initialized")
        
        # Run fine-tuning
        logger.info(f"Running fine-tuning for project: {project_id}")
        result = pipeline.run_fine_tuning(request_dict)
        
        if result is None:
            raise Exception("Pipeline returned None - fine-tuning failed")
        
        logger.info(f"✅ Fine-tuning completed successfully for project: {project_id}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Fine-tuning failed for project {project_id}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise e

# =============================================================================
# Web Endpoint - Job Queue API
# =============================================================================

@app.function(
    cpu=2,  # Lightweight web server
    memory=2048,  # 2GB RAM for web server
    timeout=300,  # 5 minutes timeout for web requests
    scaledown_window=60,  # Keep warm for 1 minute
)
@modal.asgi_app()
@modal.concurrent(max_inputs=20)  # Handle up to 20 concurrent requests
def fastapi_app():
    """
    Deploy FastAPI app as Modal web endpoint with job queue.
    
    This creates a serverless HTTPS endpoint that auto-scales.
    URL will be: https://<username>--flamai-lipsync-finetune-dev-fastapi-app.modal.run
    
    Job Queue Pattern:
    - POST /run-fine-tuning-dev: Submit job, returns call_id
    - GET /result-dev/{call_id}: Poll for job result
    """
    import sys
    sys.path.insert(0, "/app")
    
    import logging

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    from schemas import FineTuningRequest

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger("LipSync-Modal-API")
    
    # Create FastAPI app
    web_app = FastAPI(
        title="LipSync DINet API (Modal - Job Queue)",
        description="GPU-accelerated lipsync fine-tuning on Modal with async job processing",
        version="2.0.0"
    )
    
    @web_app.get("/")
    async def root():
        return {
            "service": "flamai-lipsync-finetune-dev",
            "version": "2.0.0",
            "platform": "Modal",
            "mode": "job-queue",
            "endpoints": [
                "/health",
                "/run-fine-tuning-dev (POST) - Submit job",
                "/result-dev/{call_id} (GET) - Poll job result",
                "/docs"
            ]
        }
    
    @web_app.get("/health")
    async def health():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "service": "flamai-lipsync-finetune-dev",
            "mode": "job-queue"
        }
    
    @web_app.post("/run-fine-tuning-dev")
    async def submit_fine_tuning_job(request: FineTuningRequest):
        """
        Submit a fine-tuning job to the queue.
        
        Returns a job ID (call_id) that can be used to poll for results.
        The actual fine-tuning runs asynchronously in a separate GPU instance.
        
        Example response:
        {
            "call_id": "fc-abc123xyz",
            "status": "submitted",
            "project_id": "my-project"
        }
        """
        logger.info(f"📥 Received fine-tuning job submission for project: {request.project_id}")
        
        try:
            # Look up the deployed job processing function
            process_job = modal.Function.from_name(APP_NAME, "process_fine_tuning_job")
            
            # Convert request to dict
            req_dict = request.model_dump()
            
            # Submit job asynchronously
            call = await process_job.spawn.aio(req_dict)
            
            logger.info(f"✅ Job submitted for project {request.project_id}, call_id: {call.object_id}")
            
            return {
                "call_id": call.object_id,
                "status": "submitted",
                "project_id": request.project_id,
                "message": "Job submitted successfully. Use /result-dev/{call_id} to poll for results."
            }
            
        except Exception as e:
            logger.error(f"❌ Failed to submit job for {request.project_id}: {e}")
            return JSONResponse(
                status_code=500,
                content={
                    "status": 500,
                    "error": str(e),
                    "message": "Failed to submit job"
                }
            )
    
    @web_app.get("/result-dev/{call_id}")
    async def get_job_result(call_id: str):
        """
        Poll for the result of a fine-tuning job.
        
        Status codes:
        - 200: Job completed successfully, returns result
        - 202: Job still processing (pending)
        - 404: Job expired (results only available for 7 days) or not found
        - 500: Job failed with error
        
        Args:
            call_id: The job ID returned from /run-fine-tuning-dev
        
        Returns:
            - If pending (202): {"status": "pending", "call_id": "..."}
            - If completed (200): {"status": "completed", "data": {...}}
            - If expired (404): {"status": "expired", "call_id": "..."}
            - If failed (500): {"status": "failed", "error": "..."}
        """
        logger.info(f"🔍 Polling job result for call_id: {call_id}")
        
        try:
            # Get function call by ID
            function_call = modal.FunctionCall.from_id(call_id)
            
            # Try to get result with timeout=0 (non-blocking poll)
            try:
                result = await function_call.get.aio(timeout=0)
                
                # Job completed successfully
                logger.info(f"✅ Job {call_id} completed successfully")
                return {
                    "status": "completed",
                    "call_id": call_id,
                    "data": result
                }
                
            except TimeoutError:
                # Job still processing
                logger.info(f"⏳ Job {call_id} still processing")
                return JSONResponse(
                    status_code=202,
                    content={
                        "status": "pending",
                        "call_id": call_id,
                        "message": "Job is still being processed. Poll again later."
                    }
                )
                
            except modal.exception.OutputExpiredError:
                # Job result expired (older than 7 days)
                logger.warning(f"⏰ Job {call_id} result expired")
                return JSONResponse(
                    status_code=404,
                    content={
                        "status": "expired",
                        "call_id": call_id,
                        "message": "Job result expired. Results are only available for 7 days after completion."
                    }
                )
                
            except Exception as inner_e:
                # Job failed during execution
                logger.error(f"❌ Job {call_id} failed: {inner_e}")
                return JSONResponse(
                    status_code=500,
                    content={
                        "status": "failed",
                        "call_id": call_id,
                        "error": str(inner_e)
                    }
                )
                
        except Exception as e:
            # Error getting function call (e.g., invalid call_id)
            logger.error(f"❌ Error accessing job {call_id}: {e}")
            return JSONResponse(
                status_code=404,
                content={
                    "status": "not_found",
                    "call_id": call_id,
                    "error": str(e)
                }
            )
    
    return web_app

# # =============================================================================
# # Optional: Fine-Tuning Function (Queue-based)
# # =============================================================================

# @app.function(
#     gpu=["H100!", "A100-80GB"],  # Use more powerful GPU for training
#     cpu=16,
#     memory=65536,  # 32GB RAM
#     timeout=3600,  # 1 hour timeout
#     max_containers=1,  # Only one fine-tuning job at a time
# )
# def run_fine_tuning_job(request_dict: dict):
#     """
#     Alternative: Run fine-tuning as a separate Modal function.
    
#     This can be called asynchronously via:
#     - Modal Queue
#     - Direct function call: run_fine_tuning_job.remote(request_dict)
    
#     Benefits:
#     - Separate GPU allocation
#     - Better resource isolation
#     - Can use different GPU types
#     """
#     import sys
#     sys.path.insert(0, "/app")
    
#     from lipsync_pipeline_optimized_current_yash import DeepSpeech, LipSyncPipeline
    
#     # Initialize models
#     model_path = "/app/data/models/lipsync/output_graph.pb"
#     ds_model = DeepSpeech(model_path)
#     pipeline = LipSyncPipeline(ds_model)
    
#     # Run fine-tuning
#     result = pipeline.run_fine_tuning(request_dict)
#     return result

# # =============================================================================
# # CLI Test Functions
# # =============================================================================

# @app.local_entrypoint()
# def main():
#     """
#     Test the deployment locally.
    
#     Run with: modal run modal_app.py
#     """
#     print("🔍 Testing Modal deployment...")
#     print(f"📦 Image: {image}")
#     print(f"🌐 App: {app}")
#     print("\nConfiguration looks good!")
#     print("\nNext steps:")
#     print("1. Deploy: modal deploy modal_app.py")
#     print("2. View logs: modal app logs flamai-lipsync-inference")
#     print("3. Get URL: modal app list")

# @app.function(image=image, gpu="A10G")
# def test_gpu():
#     """
#     Test GPU availability.
    
#     Run with: modal run modal_app.py::test_gpu
#     """
#     import torch
#     import tensorflow as tf
    
#     print("🔍 Testing GPU setup...")
#     print(f"PyTorch version: {torch.__version__}")
#     print(f"TensorFlow version: {tf.__version__}")
#     print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
#     print(f"PyTorch CUDA version: {torch.version.cuda}")
#     print(f"GPU count: {torch.cuda.device_count()}")
    
#     if torch.cuda.is_available():
#         print(f"GPU name: {torch.cuda.get_device_name(0)}")
#         print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
#     # Test TensorFlow GPU
#     print(f"\nTensorFlow GPUs: {tf.config.list_physical_devices('GPU')}")
    
#     return {
#         "pytorch_cuda": torch.cuda.is_available(),
#         "tensorflow_gpu": len(tf.config.list_physical_devices('GPU')) > 0,
#     }

# @app.function(image=image, gpu="A10G")
# def test_models():
#     """
#     Test model loading.
    
#     Run with: modal run modal_app.py::test_models
#     """
#     import os
#     from pathlib import Path
    
#     print("🔍 Testing model downloads...")
    
#     model_dir = Path("/app/data/models/lipsync")
    
#     if not model_dir.exists():
#         print(f"Model directory not found: {model_dir}")
#         return False
    
#     expected_models = [
#         "netG_model_epoch_2_AMP_DS_LPIPS.pth",
#         "netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth",
#         "output_graph.pb",
#         "pipnet_resnet18_10x68x32x256_300w.pth",
#     ]
    
#     for model_name in expected_models:
#         model_path = model_dir / model_name
#         if model_path.exists():
#             size_mb = model_path.stat().st_size / (1024 * 1024)
#             print(f"{model_name}: {size_mb:.2f} MB")
#         else:
#             print(f"Missing: {model_name}")
    
#     # Test DeepSpeech loading
#     print("\n🔍 Testing DeepSpeech model loading...")
#     try:
#         import sys
#         sys.path.insert(0, "/app")
#         from lipsync_pipeline_optimized_current_yash import DeepSpeech
        
#         ds = DeepSpeech("/app/data/models/lipsync/output_graph.pb")
#         print("DeepSpeech model loaded successfully!")
#         return True
#     except Exception as e:
#         print(f"Failed to load DeepSpeech: {e}")
#         return False

# @app.function(
#     image=image, 
#     gpu="A10G", 
#     timeout=3600,
#     memory=16384
# )
# def test_fine_tuning():
#     """
#     Test the fine-tuning logic directly.
    
#     Run with: modal run modal_app.py::test_fine_tuning
#     """
#     import sys
#     import os
#     sys.path.insert(0, "/app")
    
#     print("🚀 Starting Fine-Tuning Test...")
    
#     # Import pipeline
#     try:
#         from lipsync_pipeline_optimized_current_yash import DeepSpeech, LipSyncPipeline
#     except ImportError as e:
#         print(f"Failed to import pipeline: {e}")
#         return False

#     # Payload
#     payload = {
#         "project_id": "my-local-test",
#         "source_video_url": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/trupthi_speaking_half_shot_HD_5s.mp4",
#         # Add default parameters if needed, though pipeline should handle defaults
#         "max_iterations": 50, # Reduced for testing
#         "batch_size": 4,
#     }
    
#     print(f"📋 Test Payload: {payload}")
    
#     # Initialize Pipeline
#     print("📦 Loading DeepSpeech model...")
#     try:
#         model_path = "/app/data/models/lipsync/output_graph.pb"
#         if not os.path.exists(model_path):
#             print(f"Model file not found: {model_path}")
#             return False
            
#         ds_model = DeepSpeech(model_path)
#         print("DeepSpeech model loaded")
        
#         pipeline = LipSyncPipeline(ds_model)
#         print("Pipeline initialized")
        
#     except Exception as e:
#         print(f"Initialization failed: {e}")
#         return False
    
#     # Run Fine-Tuning
#     print(f"🔄 Running fine-tuning for project: {payload['project_id']}")
#     try:
#         # The pipeline expects a dict
#         result = pipeline.run_fine_tuning(payload)
#         print("Fine-tuning completed successfully!")
#         print("Result:", result)
#         return True
#     except Exception as e:
#         print(f"Fine-tuning failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#         import traceback
#         traceback.print_exc()
#         return False
