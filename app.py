import logging
import time
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from lipsync_pipeline_optimized_current_yash import DeepSpeech
import state
from routes import router

import uvicorn
import asyncio
import os

# ======================================================================
# Environment Configuration Validation
# ======================================================================

def validate_and_load_config(max_retries=3, retry_delay=30):
    """
    Validate and load environment configuration.
    Retries on failure with delay.
    
    Args:
        max_retries: Maximum number of retry attempts
        retry_delay: Delay in seconds between retries
    
    Returns:
        settings object if successful
        
    Raises:
        SystemExit if validation fails after all retries
    """
    from settings import settings
    
    for attempt in range(1, max_retries + 1):
        try:
            # Validate critical settings
            logging.info(f"[Attempt {attempt}/{max_retries}] Validating environment configuration...")
            
            # Check service mode configuration
            if not settings.enable_fine_tuning and not settings.enable_inference:
                raise ValueError("At least one service mode must be enabled (ENABLE_FINE_TUNING or ENABLE_INFERENCE)")
            
            # Check model paths exist
            #deepspeech_model_path = "./asserts/training_model_weight/deep_speech_model/output_graph.pb"
            deepspeech_model_path = "/app/data/models/lipsync/output_graph.pb"
            if not os.path.exists(deepspeech_model_path):
                raise FileNotFoundError(f"DeepSpeech model not found at: {deepspeech_model_path}")
            
            # Log configuration summary
            logging.info("✓ Environment configuration validated successfully")
            logging.info(f"  - App Environment: {settings.app_env}")
            logging.info(f"  - Service Mode: Fine-tuning={settings.enable_fine_tuning}, Inference={settings.enable_inference}")
            logging.info(f"  - Host:Port: {settings.host}:{settings.port}")
            logging.info(f"  - DeepSpeech Model: {deepspeech_model_path}")
            logging.info(f"  - GPU: CUDA_VISIBLE_DEVICES={settings.cuda_visible_devices}")
            logging.info(f"  - TF_XLA_FLAGS: {settings.tf_xla_flags}")
            logging.info(f"  - PYTORCH_CUDA_ALLOC_CONF: {settings.pytorch_cuda_alloc_conf}")
            logging.info(f"  - Storage Bucket: {settings.gcs_bucket_name}")
            logging.info(f"  - NATS HOST: {settings.nats_host}")
            logging.info(f"  - NATS STREAM NAME: {settings.nats_stream_name}")
            logging.info(f"  - NATS STREAM SUBJECTS: {settings.nats_stream_subjects}")
            
            return settings
            
        except Exception as e:
            logging.error(f"✗ Environment validation failed: {e}")
            
            if attempt < max_retries:
                logging.warning(f"Retrying in {retry_delay} seconds... ({attempt}/{max_retries})")
                time.sleep(retry_delay)
            else:
                logging.critical(f"Failed to validate environment after {max_retries} attempts. Exiting.")
                sys.exit(1)
    
    return None


# ======================================================================
# Application Initialization
# ======================================================================

# Validate and load configuration on module import
try:
    settings = validate_and_load_config(max_retries=3, retry_delay=30)
except Exception as e:
    logging.critical(f"Failed to load configuration: {e}")
    sys.exit(1)

# Setup environment variables from config
os.environ['TF_XLA_FLAGS'] = settings.tf_xla_flags
os.environ['CUDA_VISIBLE_DEVICES'] = settings.cuda_visible_devices
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = settings.pytorch_cuda_alloc_conf

# Setup Logging with configured level
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("LipSync")

logger.info(f"Starting LipSync DINet API (Environment: {settings.app_env})")


# ======================================================================
# Application Lifespan
# ======================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for application startup and shutdown.
    """
    # --- STARTUP ---
    logger.info("=" * 70)
    logger.info("SERVER STARTUP: Initializing Resources...")
    logger.info("=" * 70)
    
    # 1. Initialize the Lock on the current running loop (if fine-tuning enabled)
    if settings.enable_fine_tuning:
        state.fine_tuning_lock = asyncio.Lock()
        logger.info("✓ Global fine-tuning lock initialized")
    else:
        state.fine_tuning_lock = None
        logger.info("⊗ Fine-tuning lock disabled (fine-tuning service not enabled)")
    
    # 2. Initialize the DeepSpeech Model
    try:
        #model_path = "./asserts/training_model_weight/deep_speech_model/output_graph.pb"
        model_path = "/app/data/models/lipsync/output_graph.pb"
        logger.info(f"Loading DeepSpeech model from: {model_path}")
        state.ds_model_instance = DeepSpeech(model_path)
        logger.info("✓ DeepSpeech model loaded successfully")
    except Exception as e:
        logger.error(f"✗ Critical Error: Failed to load DeepSpeech model: {e}")
        raise e
    
    # 3. Log service mode
    logger.info("=" * 70)
    logger.info("SERVICE MODE CONFIGURATION:")
    if settings.enable_fine_tuning and settings.enable_inference:
        logger.info("  Mode: FULL SERVICE (Fine-tuning + Inference)")
    elif settings.enable_fine_tuning:
        logger.info("  Mode: FINE-TUNING SERVICE ONLY")
    elif settings.enable_inference:
        logger.info("  Mode: INFERENCE SERVICE ONLY")
    logger.info("=" * 70)
    
    logger.info(f"✓ Server ready at http://{settings.host}:{settings.port}")
    logger.info("=" * 70)
    
    yield
    
    # --- SHUTDOWN ---
    logger.info("=" * 70)
    logger.info("SERVER SHUTDOWN: Cleaning up resources...")
    logger.info("=" * 70)
    state.ds_model_instance = None
    state.fine_tuning_lock = None
    logger.info("✓ Cleanup complete")


# ======================================================================
# FastAPI Application
# ======================================================================

def create_app() -> FastAPI:
    """
    Create and configure FastAPI application.
    """
    app = FastAPI(
        lifespan=lifespan,
        title="LipSync DINet API",
        debug=settings.debug,
        docs_url="/docs" if settings.debug or settings.app_env != "production" else None,
        redoc_url="/redoc" if settings.debug or settings.app_env != "production" else None,
    )
    
    # Include routes
    app.include_router(router)
    
    return app


# Create application instance
app = create_app()


# ======================================================================
# Application Entry Point
# ======================================================================

if __name__ == "__main__":
    logger.info(f"Starting Uvicorn server on {settings.host}:{settings.port}")
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        reload=False,
        workers=1,
        log_level=settings.log_level.lower()
    )
