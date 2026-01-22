import requests
import json
import time
from concurrent.futures import ThreadPoolExecutor

# --- Configuration ---
API_URL = "http://127.0.0.1:8000/run-optimized-inference"
# REMOVED: WEBHOOK_URL

# --- The Specific Audios to split across requests ---
audio_variations = []
for index in range(1, 9):
    audio_variations.append(
        {
            "answer_id": f"An{index}",
            "audio_answer": f"./asserts/inference_data/audios/Con_Edison_Project/An{index}.mp3"  
        }
    )

# --- Base Payload Template ---
base_request_data = {
    "local_video_path": "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4",
    "checkpoint_local_path": "./asserts/training_model_weight/clip_training_256/netG_model_epoch_ft_test_000_source_ft.pt",
    "path_to_csv": "./asserts/trupthi_ft_test_001_restricted_sampling.csv",
    # REMOVED: "webhook_url": WEBHOOK_URL,
    "default_audio_urls": {}
}

def send_split_request(index):
    """
    Constructs a request for a specific audio item and sends it.
    """
    audio_item = audio_variations[index]
    answer_id = audio_item['answer_id']
    
    # Create a fresh copy of the base data
    payload = base_request_data.copy()
    
    # 1. Set Unique Project ID
    payload["project_id"] = f"gen_parallel_test_{answer_id}"
    
    # 2. Set the specific answer audio (List of 1 item)
    payload["answer_audio_urls"] = [audio_item]
    
    print(f"[Client] Sending request for {answer_id}...")
    
    try:
        start_time = time.time()
        # TIMEOUT ADDED: Inference takes time, waiting up to 600s
        response = requests.post(API_URL, json=payload, timeout=600)
        elapsed = time.time() - start_time
        
        # CHANGED: Check for 200 OK (Blocking success)
        if response.status_code == 200:
            print(f"[Client] {answer_id} -> COMPLETED (200) in {elapsed:.4f}s")
            print(f"Response Data: {response.json()}")
        else:
            print(f"[Client] {answer_id} -> FAILED ({response.status_code})")
            print(response.text)
            
    except Exception as e:
        print(f"[Client] {answer_id} -> EXCEPTION: {e}")

if __name__ == "__main__":
    start_time = time.time()
    num_requests = len(audio_variations)
    print(f"--- Starting Split Parallel Test: Sending {num_requests} requests ---")
    print("Expected: All clients block. All should finish roughly at the same time (Parallel).")
    
    # Use ThreadPoolExecutor to simulate simultaneous client connections
    with ThreadPoolExecutor(max_workers=num_requests) as executor:
        # Submit tasks 0 to N
        futures = [executor.submit(send_split_request, i) for i in range(num_requests)]
        
        # Wait for all HTTP submissions to complete their blocking wait
        for future in futures:
            future.result()
            
    print(f"\n[Client] All requests sent. Time taken: {time.time() - start_time:.4f}s")