import requests
import time
from concurrent.futures import ThreadPoolExecutor

# --- Configuration ---
API_URL = "http://127.0.0.1:8000/flamai-lipsync-dinet-bare-metal/run-fine-tuning"

# We send 2 requests
TOTAL_REQUESTS = 2

# Use source_video_url with a public GCS link instead of local path
base_payload = {
    "source_video_url": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/trupthi_speaking_half_shot_HD.mp4"
}

def send_ft_request(index):
    project_id = f"ft_queue_test_v3_{index}"
    payload = base_payload.copy()
    payload["project_id"] = project_id
    
    print(f"[Client] Sending request for {project_id}...")
    
    start = time.time()
    try:
        # TIMEOUT ADDED: Fine-tuning takes time, so we allow 600s (10 mins) wait
        response = requests.post(API_URL, json=payload, timeout=600)
        elapsed = time.time() - start
        
        # Check for 200 OK (Blocking success)
        if response.status_code == 200:
            print(f"[Client] {project_id} -> COMPLETED (200) in {elapsed:.4f}s")
            try:
                # Unwrap the response structure: {"status": 200, "data": {...}}
                resp_json = response.json()
                inner_data = resp_json.get('data', {})
                
                print(f"   -> Checkpoint URL: {inner_data.get('checkpoint_url')}")
                print(f"   -> CSV URL: {inner_data.get('path_to_csv')}")
            except Exception as e:
                print(f"   -> Error parsing JSON: {e}")
        else:
            print(f"[Client] {project_id} -> FAILED ({response.status_code})")
            print(response.text)
    except Exception as e:
        print(f"[Client] {project_id} -> ERROR: {e}")

if __name__ == "__main__":
    print(f"--- Sending {TOTAL_REQUESTS} Fine-Tuning requests simultaneously ---")
    print("Expected: Client blocks. Request 1 finishes first. Request 2 waits for lock, then finishes.\n")

    # Fire requests in parallel threads so they hit the server at the same time
    with ThreadPoolExecutor(max_workers=TOTAL_REQUESTS) as executor:
        futures = [executor.submit(send_ft_request, i) for i in range(1, TOTAL_REQUESTS + 1)]
        
        # Wait for all requests to finish blocking and return
        for future in futures:
            future.result()

    print("\n[Client] All requests finished.")