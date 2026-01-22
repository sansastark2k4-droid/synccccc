import requests
import time
import json
import sys

# --- Configuration ---
# Make sure this matches your running server URL
API_URL = "http://127.0.0.1:8000//flamai-lipsync-dinet-bare-metal/run-optimized-inference" 

# --- Assets ---
BASE_BUCKET = "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data"
AUDIO_BASE = f"{BASE_BUCKET}/Con_Edison_Project"

SAMPLE_VIDEO = f"{BASE_BUCKET}/trupthi_speaking_half_shot_HD.mp4"
CHECKPOINT = f"{BASE_BUCKET}/netG_model_epoch_ft_test_000_source_ft.pt"
CSV_PATH = f"{BASE_BUCKET}/ft_test_000.csv"

# --- Test Range ---
indices_to_test = range(1, 3) 

def run_sequential_test():
    total_start_time = time.time()
    num_requests = len(indices_to_test)

    print(f"--- Starting Debug Test: Sending {num_requests} requests ---")
    print(f"Target URL: {API_URL}")

    for i, index in enumerate(indices_to_test):
        answer_id = f"An{index}"
        
        # 1. Prepare Payload
        # We ensure all fields expected by the pipeline are present
        payload = {
            "project_id": f"gen_seq_test_url_{answer_id}",
            "sample_video_url": SAMPLE_VIDEO,
            "checkpoint_url": CHECKPOINT,
            "checkpoint_csv_url": CSV_PATH,
            "rag_item_id": "rag_000",
            "question_id": "36462374",
            "default_audio_urls": {
                "welcome_audio": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/Con_Edison_Project/An11.mp3",
                #"no_answer_audio": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/Con_Edison_Project/An12.mp3",
                #"acknowledgement_audio": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/Con_Edison_Project/An13.mp3"
            },
            "answer_audio_urls": [
                {
                    "answer_id": answer_id,
                    "audio_answer": f"{AUDIO_BASE}/{answer_id}.mp3"
                }
            ]
        }

        print(f"\n[Request {i+1}/{num_requests}] Sending {answer_id}...")
        
        req_start_time = time.time()
        
        try:
            response = requests.post(API_URL, json=payload, timeout=600)
            elapsed = time.time() - req_start_time
            
            # 2. Handle Response
            if response.status_code == 200:
                print(f"   -> SUCCESS in {elapsed:.2f}s")
                try:
                    data = response.json()
                    print(f"   -> Response: {json.dumps(data, indent=2)}")
                except:
                    print(f"   -> Raw Response: {response.text}")
            
            elif response.status_code == 422:
                print(f"   -> VALIDATION ERROR (422) in {elapsed:.2f}s")
                try:
                    # FastAPI sends validation details in the 'detail' key
                    err_detail = response.json().get('detail')
                    print(f"   -> Details: {json.dumps(err_detail, indent=2)}")
                except:
                    print(f"   -> Raw Error: {response.text}")

            else:
                print(f"   -> FAILED ({response.status_code}) in {elapsed:.2f}s")
                print(f"   -> Raw Error: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"   -> EXCEPTION: Could not connect to {API_URL}. Check if server is running.")
        except Exception as e:
            print(f"   -> EXCEPTION: {e}")

    total_time = time.time() - total_start_time
    print(f"\n--- Finished. Total time: {total_time:.2f}s ---")

if __name__ == "__main__":
    run_sequential_test()