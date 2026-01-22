import base64
import json
import logging
import os
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from google.cloud import storage
from google.cloud.exceptions import Conflict, NotFound
from google.oauth2 import service_account

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from settings import settings


class GCSManager():
    def __init__(self):
        self.bucket_name = settings.gcs_bucket_name
        self.bucket_path = settings.gcs_bucket_path

    def _get_remote_path_from_gcs_url(self, gcs_url: str) -> Optional[str]:
        """Parse GCS URL and extract blob path with validation."""
        logger.debug(f"GCS_001: Parsing GCS URL: {gcs_url}")

        if not gcs_url.startswith(('https://', 'gs://')):
            logger.debug(f"GCS_002: URL is already a blob path: {gcs_url}")
            return gcs_url

        try:
            parsed_url = urlparse(gcs_url)
            path_parts = parsed_url.path.lstrip('/').split('/')
            bucket_in_url = path_parts[0]
            remote_path = '/'.join(path_parts[1:])
            
            logger.debug(f"GCS_003: Parsed URL - bucket_in_url={bucket_in_url}, remote_path={remote_path}")
            logger.debug(f"GCS_004: Successfully extracted blob path: {remote_path}")
            return remote_path
        except Exception as e:
            logger.error(f"GCS_005: Failed to parse GCS URL {gcs_url}: {str(e)}")
            print(f"Error parsing GCS URL '{gcs_url}': {e}")
            return None

    def _get_gcp_storage_client(self):
        """Initialize GCP Storage client - supports RunPod with service account credentials"""
        try:
            # Method 1: Try GKE service account environment variables (for your specific setup)
            google_creds_json = None
            if os.getenv('GKE_SA_DEV'):
                google_creds_json = os.getenv('GKE_SA_DEV')
                logger.info("Using GKE_SA_DEV credentials")
            elif os.getenv('GKE_SA_PROD'):
                google_creds_json = os.getenv('GKE_SA_PROD')
                logger.info("Using GKE_SA_PROD credentials")
            elif os.getenv('GOOGLE_CREDENTIALS_JSON'):
                google_creds_json = os.getenv('GOOGLE_CREDENTIALS_JSON')
                logger.info("Using GOOGLE_CREDENTIALS_JSON credentials")
            
            if google_creds_json:
                try:
                    # Parse JSON directly (not base64 encoded)
                    if google_creds_json.startswith('{'):
                        json_creds = json.loads(google_creds_json)
                    else:
                        # Try base64 decode if it doesn't look like JSON
                        creds_json = base64.b64decode(google_creds_json).decode('utf-8')
                        json_creds = json.loads(creds_json)
                    
                    credentials = service_account.Credentials.from_service_account_info(json_creds)
                    logger.info("Successfully created service account credentials")
                    return storage.Client(credentials=credentials)
                except Exception as e:
                    logger.warning(f"Failed to parse service account JSON: {e}")
            
            # Method 2: Try file path
            creds_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
            if creds_path and os.path.exists(creds_path):
                logger.info(f"Using service account credentials from file: {creds_path}")
                return storage.Client.from_service_account_json(creds_path)
            
            # Method 3: Try default credentials (fallback)
            logger.info("Attempting to use default GCP credentials")
            return storage.Client()
            
        except Exception as e:
            logger.error(f"Failed to initialize GCP storage client: {e}")
            raise ConnectionError(f"GCP authentication failed. Make sure service account credentials are properly set. Error: {e}") from e

    def upload_file(self, local_file_path: str, remote_path: str) -> str:
        """
        Upload a file to a GCP bucket using signed URL API and return the resource URL.
        
        This method:
        1. Makes an API call to get signed URL and resource URL
        2. Uploads the file to signed URL using PUT request
        3. Returns the resource URL
        
        Args:
            local_file_path (str): Path to local file to upload
            remote_path (str): Destination path in GCS (can be full URL or blob path)
        
        Returns:
            str: Resource URL where the file is accessible after upload
        """
        # Extract filename from remote_path or local_file_path
        if "https://storage.googleapis.com" in remote_path:
            parsed_url = urlparse(remote_path)
            path_with_bucket = parsed_url.path.lstrip('/')
            try:
                bucket_name, object_path = path_with_bucket.split('/', 1)
                filename = os.path.basename(object_path)
            except ValueError:
                filename = os.path.basename(remote_path)
        else:
            filename = os.path.basename(remote_path)
        
        # Fallback to local filename if we couldn't extract from remote_path
        if not filename:
            filename = os.path.basename(local_file_path)
        
        # Determine file type from extension
        file_ext = os.path.splitext(filename)[1].lower()
        file_type = "application/octet-stream"  # Empty string as per API requirement
        
        if not os.path.exists(local_file_path):
            raise FileNotFoundError(f"File not found at: {local_file_path}")
        
        # API endpoint
        api_url = "https://fi.production.flamapis.com/resource-svc/api/v1/resources"
        
        # Step 1: Get signed URL and resource URL from API
        logger.info(f"Requesting signed URL for file: {filename}")
        
        try:
            payload = {
                "file_name": filename,
                "type": file_type
            }
            
            headers = {
                "Content-Type": "application/json"
            }
            
           
            
            response = requests.post(api_url, json=payload, headers=headers)
            response.raise_for_status()
            
            api_response = response.json()
            
            if api_response.get("status") != 200 or api_response.get("error", False):
                error_msg = api_response.get("error", "Unknown error")
                raise ConnectionError(f"API returned error: {error_msg}")
            
            data = api_response.get("data", {})
            signed_url = data.get("signed_url")
            resource_url = data.get("resource_url")
            
            if not signed_url or not resource_url:
                raise ValueError("API response missing signed_url or resource_url")
            
            logger.info(f"Received signed URL from API")
            logger.debug(f"Resource URL will be: {resource_url}")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get signed URL from API: {e}", exc_info=True)
            raise ConnectionError(f"Failed to get signed URL from API: {e}") from e
        
        # Step 2: Upload file to signed URL using PUT request
        logger.info(f"Uploading file to signed URL: {local_file_path}")
        
        try:
            # Read file content
            with open(local_file_path, 'rb') as f:
                file_content = f.read()
            
            # Determine content type for upload
            
            
            content_type =  'application/octet-stream'
            
            # Upload via PUT request
            upload_headers = {
                'Content-Type': content_type
            }
            
            upload_response = requests.put(signed_url, data=file_content, headers=upload_headers)
            upload_response.raise_for_status()
            
            logger.info(f"Successfully uploaded file to: {resource_url}")
            
            return resource_url
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to upload file to signed URL: {e}", exc_info=True)
            raise ConnectionError(f"Failed to upload file to signed URL: {e}") from e
        except Exception as e:
            logger.error(f"Unexpected error during upload: {e}", exc_info=True)
            raise ConnectionError(f"Unexpected error during upload: {e}") from e


    def download_file(self, filename: str, local_path: str) -> str:
        """
        Download a file from the configured GCP bucket to a local path.
        
        Args:
            filename (str): The filename on GCS.
            local_path (str): The local file system path where the file should be saved.
            
        Returns:
            str: The absolute path to the downloaded local file.
        """
        gcs_path = os.path.join("https://storage.googleapis.com", self.bucket_name, self.bucket_path, filename)

        if not self.bucket_name:
            logger.error(f"BUCKET NAME: {self.bucket_name} not configured.")
            raise ValueError("GCP bucket configuration missing")
            
        clean_bucket_name = self.bucket_name.split('/')[0]
        
        # Extract the relative blob path using the existing helper
        remote_path = self._get_remote_path_from_gcs_url(gcs_path)
        
        # Fallback if the helper returns None (e.g., if it's already a clean path)
        if remote_path is None:
            remote_path = gcs_path
            
        logger.info(f"Downloading from bucket: {clean_bucket_name}, blob path: {remote_path}")

        try:
            # Ensure local directory exists
            local_dir = os.path.dirname(local_path)
            if local_dir and not os.path.exists(local_dir):
                os.makedirs(local_dir, exist_ok=True)
                logger.debug(f"Created local directory: {local_dir}")

            storage_client = self._get_gcp_storage_client()
            bucket = storage_client.bucket(clean_bucket_name)
            blob = bucket.blob(remote_path)

            if not blob.exists():
                raise NotFound(f"File not found in GCS: {remote_path}")

            blob.download_to_filename(local_path)
            logger.info(f"Successfully downloaded to: {local_path}")

            return os.path.abspath(local_path)

        except Exception as e:
            logger.error(f"Failed to download file from GCP: {e}", exc_info=True)
            raise ConnectionError(f"Failed to download file from GCP: {e}") from e

if __name__ == "__main__":
    """
    gcs_manager = GCSManager()
    bucket_path = "team-data/arif/avatar_test"
    local_file_path = "./swarna_speaking_half_shot_HD_storage_test.mp4"
    filename = "swarna_speaking_half_shot_HD_storage_test.mp4"

    storage_gcs_path = os.path.join("https://storage.googleapis.com", gcs_manager.bucket_name, bucket_path, filename)
    
    #gcs_remote_path = gcs_manager._get_remote_path_from_gcs_url(os.path.join(bucket_path, filename))
    gcs_remote_path = os.path.join(bucket_path, filename)

    print("*"*20)
    #print(storage_gcs_path)
    print("*"*20)
    gcs_manager.upload_file(local_file_path, gcs_remote_path)
    #gcs_manager.upload_file(local_file_path, storage_gcs_path)

    print("GCS blob path: ", gcs_remote_path)
    print("GCS storage path: ", storage_gcs_path)
    """
    gcs_manager = GCSManager()
    local_file_path = "/workspace/flamai-lipsync-dinet-bare-metal/lipsync/asserts/inference_data/videos/test_download.mp4"
    remote_filename = "trupthi_speaking_half_shot_HD.mp4"
    
    gcs_manager.download_file(remote_filename, local_file_path)

    # flamai/team-data/arif/bare_metal_data_dinet/test_data/trupthi_speaking_half_shot_HD.mp4
    #gcs_remote_path = gcs_manager._get_remote_path_from_gcs_url(os.path.join(bucket_path, filename))
    #gcs_remote_path = os.path.join(bucket_path, filename)

    #print("*"*20)
    #print(storage_gcs_path)
    #print("*"*20)
    #gcs_manager.upload_file(local_file_path, gcs_remote_path)
    #gcs_manager.upload_file(local_file_path, storage_gcs_path)

    #print("GCS blob path: ", gcs_remote_path)
    #print("GCS storage path: ", storage_gcs_path)

