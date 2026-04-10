import soundcard as sc
import numpy as np
import queue
import threading
import torch
import torchaudio
import json
from importlib import import_module
from collections import deque

# --- THE NUMPY 2.0 FIX ---
if not hasattr(np, '_patched_fromstring'):
    np._patched_fromstring = True
    _original_fromstring = getattr(np, 'fromstring', None)
    
    def _safe_fromstring(string, dtype=float, count=-1, sep=''):
        if sep == '':
            return np.frombuffer(string, dtype=dtype, count=count)
        if _original_fromstring:
            return _original_fromstring(string, dtype=dtype, count=count, sep=sep)
        raise ValueError("fromstring with sep is not supported in this patch")
        
    np.fromstring = _safe_fromstring


# ==========================================
# 1. AASIST MODEL SETUP
# ==========================================
print("[System] Loading AASIST Model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load config (Ensure this path points to your config file)
config_path = "./config/AASIST-L.conf" # Or AASIST-L.conf
with open(config_path, "r") as f:
    config = json.load(f)

# Dynamically load the architecture just like main.py does
module = import_module(config["model_config"]["architecture"])
model = module.Model(config["model_config"]).to(device)

# Load your downloaded weights (UPDATE THIS PATH to where your .pth file is)
weights_path = "./models/weights/AASIST.pth" 
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval() # Very important: disables dropout and batchnorm updates

# Initialize the resampler to convert system 48kHz to AASIST 16kHz
resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000).to(device)

print(f"[System] Model loaded successfully on {device}!")


# ==========================================
# 2. AUDIO PIPELINE SETUP
# ==========================================
audio_queue = queue.Queue()

def capture_loopback():
    """Captures audio playing from the system speakers at 48kHz."""
    try:
        default_speaker = sc.default_speaker()
        print(f"\n[System] Found default output: {default_speaker.name}")
        
        loopback_mic = sc.get_microphone(default_speaker.id, include_loopback=True)
        print(f"[System] Loopback microphone successfully attached!")
        
        with loopback_mic.recorder(samplerate=48000) as mic:
            while True:
                # 100ms chunks (4800 frames)
                chunk = mic.record(numframes=4800)
                mono_chunk = np.mean(chunk, axis=1) 
                audio_queue.put(mono_chunk) 
    except Exception as e:
        print(f"\nProducer Error: {e}")

producer_thread = threading.Thread(target=capture_loopback, daemon=True)
producer_thread.start()


# ==========================================
# 3. THE CONSUMER (INFERENCE LOOP)
# ==========================================
# 100ms per chunk. 5 seconds = 50 chunks.
MAX_CHUNKS = 50 
audio_buffer = deque(maxlen=MAX_CHUNKS)
chunks_since_last_pred = 0

print("\nListening to SYSTEM AUDIO... Go play a YouTube video!")
print("Waiting 5 seconds to fill the initial buffer...")
print("Press Ctrl+C to stop.\n")

try:
    while True:
        chunk = audio_queue.get()
        audio_buffer.append(chunk)
        chunks_since_last_pred += 1
        
        # Volume visualizer
        volume = np.linalg.norm(chunk) * 10 
        if volume > 0.5: 
            print("|" * int(volume))

        # Once we have 5 full seconds of audio, run inference.
        # Then, wait 10 chunks (1 second) before running inference again.
        if len(audio_buffer) == MAX_CHUNKS and chunks_since_last_pred >= 10:
            chunks_since_last_pred = 0 # Reset counter
            
            # 1. Stitch the last 5 seconds together
            full_audio = np.concatenate(audio_buffer)
            
            # 2. Convert to PyTorch Tensor: Shape (1, seq_len)
            audio_tensor = torch.tensor(full_audio, dtype=torch.float32).unsqueeze(0).to(device)
            
            # 3. Resample 48kHz -> 16kHz
            resampled_audio = resampler(audio_tensor)
            
            # 4. Forward Pass through AASIST
            with torch.no_grad():
                # AASIST returns (logits, hidden_states). We only want logits.
                logits, _ = model(resampled_audio) 
                
                # Convert raw logits to percentages
                probs = torch.softmax(logits, dim=1)
                
                # ASVspoof 2019 convention: Index 0 is Spoof, Index 1 is Bonafide (Real)
                spoof_prob = probs[0][0].item() * 100
                real_prob = probs[0][1].item() * 100

            # 5. Print the verdict
            print("\n" + "="*50)
            print(f"🕵️ AI PREDICTION: {real_prob:.1f}% REAL | {spoof_prob:.1f}% AI/SPOOF")
            print("="*50 + "\n")

except KeyboardInterrupt:
    print("\nStopped listening. Pipeline closed cleanly.")