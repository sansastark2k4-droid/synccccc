# state.py
import asyncio

# Global variable to hold the initialized DeepSpeech model
ds_model_instance = None

# Global lock to ensure Fine-Tuning runs sequentially
# DO NOT initialize asyncio objects here globally.
fine_tuning_lock = None
