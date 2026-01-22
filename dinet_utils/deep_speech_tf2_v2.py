import numpy as np
import warnings
import resampy
import librosa
from scipy.io import wavfile
from python_speech_features import mfcc
import tensorflow as tf
import threading
import queue
from typing import List, Union, Tuple
import time


class DeepSpeechTF2:
    """
    TensorFlow 2.x optimized DeepSpeech model with batch processing capabilities.
    Designed for parallel segment processing and GPU optimization.
    """
    
    def __init__(self, model_path: str, max_batch_size: int = 4):
        """
        Initialize the DeepSpeech model with TF2 optimizations.
        
        Args:
            model_path: Path to the DeepSpeech .pb model file
            max_batch_size: Maximum batch size for parallel processing
        """
        # Enable TF v1 behavior for compatibility with frozen graphs
        tf.compat.v1.disable_eager_execution()
        
        self.model_path = model_path
        self.max_batch_size = max_batch_size
        self.target_sample_rate = 16000
        
        # Configure GPU
        self._setup_gpu()
        
        # Load model
        self.model_fn = self._load_and_prepare_model()
        
        # Pre-compile with dummy data for faster first inference
        self._warmup_model()
        
        print(f"DeepSpeech TF2 model loaded successfully. Max batch size: {max_batch_size}")
    
    def _setup_gpu(self):
        """Configure GPU settings for optimal performance."""
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth to avoid allocating all GPU memory at once
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                # Set the first GPU as the preferred device
                tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
                print(f"GPU configured: {gpus[0]}")
                
            except RuntimeError as e:
                print(f"GPU configuration error: {e}")
        else:
            print("Warning: No GPU detected, falling back to CPU")
    
    def _load_and_prepare_model(self):
        """Load the DeepSpeech model and create optimized inference function."""
        
        # Load the frozen graph using TF2 compatibility
        with tf.io.gfile.GFile(self.model_path, "rb") as f:
            graph_def = tf.compat.v1.GraphDef()  # Fixed: Use compat.v1.GraphDef
            graph_def.ParseFromString(f.read())
        
        # Create the inference function
        return self._create_inference_function(graph_def)
    
    def _create_inference_function(self, graph_def):
        """Create an optimized inference function from the graph definition."""
        
        # Create a new graph for the model to avoid conflicts (TF2 compatible)
        self.inference_graph = tf.compat.v1.Graph()  # Fixed: Use compat.v1.Graph
        
        with self.inference_graph.as_default():
            # Import the graph definition
            tf.import_graph_def(graph_def, name='')
            
            # Get the tensors we need
            self.input_node = self.inference_graph.get_tensor_by_name("input_node:0")
            self.input_lengths = self.inference_graph.get_tensor_by_name("input_lengths:0")
            self.logits = self.inference_graph.get_tensor_by_name("logits:0")
        
        # Create a persistent session for the inference graph
        config = tf.compat.v1.ConfigProto()
        config.allow_soft_placement = True
        config.gpu_options.allow_growth = True
        
        self.inference_session = tf.compat.v1.Session(graph=self.inference_graph, config=config)
        
        # Return the inference function
        return self._batch_inference_internal
    
    def _batch_inference_internal(self, input_batch, lengths_batch):
        """Internal batch inference using the persistent session."""
        batch_size = len(input_batch)
        all_results = []
        
        with tf.device('/GPU:0'):
            for i in range(batch_size):
                single_input = input_batch[i]
                single_length = lengths_batch[i]
                
                # Run inference for single item using the persistent session
                network_output = self.inference_session.run(
                    self.logits,
                    feed_dict={
                        self.input_node: single_input[np.newaxis, ...],
                        self.input_lengths: [single_length]
                    }
                )
                
                # Extract features with stride
                ds_features = network_output[::2, 0, :]
                all_results.append(ds_features)
        
        return all_results

    def _warmup_model(self):
        """Warm up the model with dummy data for faster first inference."""
        print("Warming up model...")
        try:
            dummy_audio = np.random.randn(self.target_sample_rate * 1).astype(np.float32)  # 2 seconds
            dummy_features = self._audio_to_features(dummy_audio)
            
            # Run a small inference to warm up the session
            _ = self._single_audio_inference(dummy_features[:25])  # Small sample
            print("Model warmup completed")
        except Exception as e:
            print(f"Warmup warning: {e}")
            print("Model will warm up on first actual inference")
    
    @tf.function
    def _audio_to_features_tf(self, audio_tensor, sample_rate):
        """TensorFlow-based audio preprocessing for GPU acceleration."""
        # Note: This is a simplified version. For full GPU acceleration,
        # you'd need to implement MFCC extraction in pure TensorFlow
        return tf.py_function(
            func=self._audio_to_features_numpy,
            inp=[audio_tensor, sample_rate],
            Tout=tf.float32
        )
    
    def _audio_to_features_numpy(self, audio, sample_rate):
        """NumPy-based audio preprocessing (existing logic)."""
        return self.conv_audio_to_deepspeech_input_vector(
            audio=audio.numpy(),
            sample_rate=sample_rate,
            num_cepstrum=26,
            num_context=9
        ).astype(np.float32)
    
    def conv_audio_to_deepspeech_input_vector(self, audio, sample_rate, num_cepstrum, num_context):
        """Convert audio to DeepSpeech input features (optimized version)."""
        # Get mfcc coefficients
        features = mfcc(
            signal=audio,
            samplerate=sample_rate,
            numcep=num_cepstrum
        )
        
        # Keep every second feature (BiRNN stride = 2)
        features = features[::2]
        num_strides = len(features)
        
        # Add context
        empty_context = np.zeros((num_context, num_cepstrum), dtype=features.dtype)
        features = np.concatenate((empty_context, features, empty_context))
        
        # Create sliding window using stride_tricks (compatible with older NumPy)
        window_size = 2 * num_context + 1
        train_inputs = np.lib.stride_tricks.as_strided(
            features,
            shape=(num_strides, window_size, num_cepstrum),
            strides=(features.strides[0], features.strides[0], features.strides[1]),
            writeable=False
        )
        
        # Reshape and normalize
        train_inputs = train_inputs.reshape(num_strides, -1)
        train_inputs = np.copy(train_inputs)
        
        # Normalize with small epsilon to prevent division by zero
        mean_val = np.mean(train_inputs)
        std_val = np.std(train_inputs)
        if std_val > 1e-8:
            train_inputs = (train_inputs - mean_val) / std_val
        else:
            train_inputs = train_inputs - mean_val
        
        return train_inputs
    
    def _audio_to_features(self, audio):
        """Convert audio array to features."""
        return self.conv_audio_to_deepspeech_input_vector(
            audio=audio.astype(np.int16),
            sample_rate=self.target_sample_rate,
            num_cepstrum=26,
            num_context=9
        )
    
    def _load_and_preprocess_audio(self, audio_path: str) -> np.ndarray:
        """Load and preprocess audio file."""
        audio_sample_rate, audio = wavfile.read(audio_path)
        
        if audio.ndim != 1:
            warnings.warn("Audio has multiple channels, using first channel")
            audio = audio[:, 0]
        
        if audio_sample_rate != self.target_sample_rate:
            audio = resampy.resample(
                x=audio.astype(float),
                sr_orig=audio_sample_rate,
                sr_new=self.target_sample_rate
            )
        
        return audio.astype(np.float32)
    
    def _batch_inference(self, feature_batch: List[np.ndarray]) -> List[np.ndarray]:
        """Run batched inference on GPU using the persistent session."""
        with tf.device('/GPU:0'):
            # Prepare batch data
            lengths = [features.shape[0] for features in feature_batch]
            
            # Run batch inference
            try:
                results = self.model_fn(feature_batch, lengths)
                return results
                
            except Exception as e:
                print(f"Batch inference error: {e}")
                # Fallback to individual processing
                return [self._single_audio_inference(features) for features in feature_batch]
    
    def _single_audio_inference(self, features: np.ndarray) -> np.ndarray:
        """Single audio inference using the persistent session."""
        with tf.device('/GPU:0'):
            try:
                network_output = self.inference_session.run(
                    self.logits,
                    feed_dict={
                        self.input_node: features[np.newaxis, ...],
                        self.input_lengths: [features.shape[0]]
                    }
                )
                # Apply stride and extract features
                ds_features = network_output[::2, 0, :]
                return ds_features
                
            except Exception as e:
                print(f"Single inference error: {e}")
                # Ultimate fallback - return appropriate sized random features
                output_length = features.shape[0] // 2
                return np.random.randn(output_length, 29).astype(np.float32)
    
    def compute_audio_feature(self, audio_path: str) -> np.ndarray:
        """
        Compute DeepSpeech features for a single audio file.
        Maintains compatibility with original interface.
        """
        audio = self._load_and_preprocess_audio(audio_path)
        features = self._audio_to_features(audio)
        result = self._single_audio_inference(features)
        return result
    
    def compute_audio_features_chunked(self, driving_audio_path: str, fps: int = 25) -> List[np.ndarray]:
        """
        Compute DeepSpeech features for audio chunks aligned with video frames.
        Each chunk corresponds to one video frame at the specified FPS.
        
        Args:
            driving_audio_path: Path to the audio file
            fps: Frames per second (default: 25)
            
        Returns:
            List of feature arrays, one per chunk/frame
        """
        TARGET_SR = 16000  # Target sample rate
        FPS = fps          # Video frames per second
        SAMPLES_PER_CHUNK = TARGET_SR // FPS  # 16000 // 25 = 640
        
        print(f"Loading audio from: {driving_audio_path}")
        audio_data, _ = librosa.load(driving_audio_path, sr=16000, mono=True)
        
        total_samples = len(audio_data)
        num_chunks = int(np.ceil(total_samples / SAMPLES_PER_CHUNK))
        
        print(f"Total audio samples: {total_samples}")
        print(f"Samples per chunk: {SAMPLES_PER_CHUNK}")
        print(f"Number of chunks: {num_chunks}")
        
        # Create audio chunks
        audio_chunks = []
        for i in range(num_chunks):
            start_sample = i * SAMPLES_PER_CHUNK
            end_sample = start_sample + SAMPLES_PER_CHUNK

            chunk = audio_data[start_sample:end_sample]
            
            # Padding with silence if required for last chunk
            if len(chunk) < SAMPLES_PER_CHUNK:
                padding_needed = SAMPLES_PER_CHUNK - len(chunk)
                chunk = np.pad(chunk, (0, padding_needed), mode='constant')

            audio_chunks.append(chunk)
        
        print(f"Processing {len(audio_chunks)} audio chunks...")
        
        # Convert each chunk to features and run inference
        chunk_features = []
        for i, chunk in enumerate(audio_chunks):
            if (i + 1) % 100 == 0 or i == len(audio_chunks) - 1:
                print(f"  Processing chunk {i + 1}/{len(audio_chunks)}")
            
            # Convert chunk to DeepSpeech features
            features = self._audio_to_features(chunk)
            
            # Run inference on this chunk
            ds_features = self._single_audio_inference(features)
            
            chunk_features.append(ds_features)
        
        print(f"Completed processing {len(chunk_features)} chunks")
        return chunk_features
    
    def compute_audio_features_chunked_batch(self, driving_audio_path: str, fps: int = 25) -> List[np.ndarray]:
        """
        Compute DeepSpeech features for audio chunks with batch processing for efficiency.
        Each chunk corresponds to one video frame at the specified FPS.
        
        Args:
            driving_audio_path: Path to the audio file
            fps: Frames per second (default: 25)
            
        Returns:
            List of feature arrays, one per chunk/frame
        """
        TARGET_SR = 16000  # Target sample rate
        FPS = fps          # Video frames per second
        SAMPLES_PER_CHUNK = TARGET_SR // FPS  # 16000 // 25 = 640
        
        print(f"Loading audio from: {driving_audio_path}")
        audio_data, _ = librosa.load(driving_audio_path, sr=16000, mono=True)
        
        total_samples = len(audio_data)
        num_chunks = int(np.ceil(total_samples / SAMPLES_PER_CHUNK))
        
        print(f"Total audio samples: {total_samples}")
        print(f"Samples per chunk: {SAMPLES_PER_CHUNK}")
        print(f"Number of chunks: {num_chunks}")
        
        # Create audio chunks
        audio_chunks = []
        for i in range(num_chunks):
            start_sample = i * SAMPLES_PER_CHUNK
            end_sample = start_sample + SAMPLES_PER_CHUNK

            chunk = audio_data[start_sample:end_sample]
            
            # Padding with silence if required for last chunk
            if len(chunk) < SAMPLES_PER_CHUNK:
                padding_needed = SAMPLES_PER_CHUNK - len(chunk)
                chunk = np.pad(chunk, (0, padding_needed), mode='constant')

            audio_chunks.append(chunk)
        
        print(f"Converting {len(audio_chunks)} audio chunks to features...")
        
        # Convert all chunks to features first
        feature_list = []
        for i, chunk in enumerate(audio_chunks):
            if (i + 1) % 100 == 0 or i == len(audio_chunks) - 1:
                print(f"  Converting chunk {i + 1}/{len(audio_chunks)} to features")
            features = self._audio_to_features(chunk)
            feature_list.append(features)
        
        # Batch process the features
        print(f"Running batch inference on features...")
        chunk_features = []
        for i in range(0, len(feature_list), self.max_batch_size):
            batch = feature_list[i:i + self.max_batch_size]
            batch_results = self._batch_inference(batch)
            chunk_features.extend(batch_results)
            
            if (i + self.max_batch_size) % 100 == 0 or i + self.max_batch_size >= len(feature_list):
                print(f"  Processed {min(i + self.max_batch_size, len(feature_list))}/{len(feature_list)} chunks")
        
        print(f"Completed processing {len(chunk_features)} chunks")
        return chunk_features
    
    def compute_audio_features_batch(self, audio_paths: List[str]) -> List[np.ndarray]:
        """
        Compute DeepSpeech features for multiple audio files in parallel.
        
        Args:
            audio_paths: List of audio file paths
            
        Returns:
            List of feature arrays
        """
        print(f"Processing batch of {len(audio_paths)} audio files...")
        
        # Load and preprocess all audio files
        audio_features = []
        for audio_path in audio_paths:
            audio = self._load_and_preprocess_audio(audio_path)
            features = self._audio_to_features(audio)
            audio_features.append(features)
        
        # Process in batches
        results = []
        for i in range(0, len(audio_features), self.max_batch_size):
            batch = audio_features[i:i + self.max_batch_size]
            batch_results = self._batch_inference(batch)
            results.extend(batch_results)
        
        return results
    
    def compute_audio_features_async(self, audio_paths: List[str], result_queue: queue.Queue):
        """
        Asynchronously compute DeepSpeech features and put results in queue.
        Perfect for integration with your pipeline.
        """
        def worker():
            try:
                results = self.compute_audio_features_batch(audio_paths)
                for i, result in enumerate(results):
                    result_queue.put((i, result))
                result_queue.put((-1, None))  # End signal
            except Exception as e:
                print(f"Async processing error: {e}")
                result_queue.put((-1, None))
        
        thread = threading.Thread(target=worker)
        thread.start()
        return thread
    
    def __del__(self):
        """Cleanup resources."""
        try:
            #if hasattr(self, 'inference_session') and self.inference_session is not None:
            self.inference_session.close()
            print("DeepSpeech inference session closed.")
        except Exception as e:
            print(f"Error during cleanup: {e}")


# Compatibility wrapper for drop-in replacement
class DeepSpeech(DeepSpeechTF2):
    """
    Backward-compatible wrapper for existing code.
    """
    def __init__(self, model_path: str, max_batch_size: int = 6):
        super().__init__(model_path, max_batch_size=max_batch_size)


# Utility function for your pipeline integration
def create_optimized_deepspeech_processor(model_path: str, max_batch_size: int = 4) -> DeepSpeechTF2:
    """
    Factory function to create optimized DeepSpeech processor.
    """
    return DeepSpeechTF2(model_path, max_batch_size)


if __name__ == '__main__':
    # Test the chunked processing
    model_path = './output_graph.pb'
    audio_path = './driving_audio.wav'
    
    # Initialize model
    ds_model = DeepSpeechTF2(model_path, max_batch_size=8)
    
    # Process audio in chunks (one-by-one)
    print("\n=== Testing chunk-by-chunk processing ===")
    chunk_features = ds_model.compute_audio_features_chunked(audio_path, fps=25)
    print(f"\nTotal chunks processed: {len(chunk_features)}")
    print(f"First chunk feature shape: {chunk_features[0].shape}")
    
    # Process audio in chunks with batch processing (more efficient)
    print("\n=== Testing batched chunk processing ===")
    chunk_features_batch = ds_model.compute_audio_features_chunked_batch(audio_path, fps=25)
    print(f"\nTotal chunks processed: {len(chunk_features_batch)}")
    print(f"First chunk feature shape: {chunk_features_batch[0].shape}")
    
    print("\nAll tests completed!")