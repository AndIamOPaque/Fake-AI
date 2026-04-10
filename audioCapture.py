import soundcard as sc
import numpy as np
import queue
import threading
import torch
import torchaudio
import json
from importlib import import_module
from collections import deque
import pyqtgraph as pg
from PyQt5 import QtWidgets, QtCore
import sys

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

config_path = "./config/AASIST.conf" # Or AASIST-L.conf
with open(config_path, "r") as f:
    config = json.load(f)

module = import_module(f'models.{config["model_config"]["architecture"]}')
model = module.Model(config["model_config"]).to(device)

weights_path = "./models/weights/AASIST.pth" 
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval() 

resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000).to(device)
print(f"[System] Model loaded successfully on {device}!")

# ==========================================
# 2. THREADING SHARED VARIABLES
# ==========================================
audio_queue = queue.Queue()
# Global variables to pass data to the GUI safely
latest_chunk_for_gui = np.zeros(4800)
current_prediction = "BUFFERING 15 SECONDS..."
prediction_color = "#FFA500" # Orange for buffering

# ==========================================
# 3. PRODUCER: AUDIO CAPTURE
# ==========================================
def capture_loopback():
    global latest_chunk_for_gui
    try:
        default_speaker = sc.default_speaker()
        loopback_mic = sc.get_microphone(default_speaker.id, include_loopback=True)
        
        with loopback_mic.recorder(samplerate=48000) as mic:
            while True:
                chunk = mic.record(numframes=4800)
                mono_chunk = np.mean(chunk, axis=1) 
                
                # Send to AI queue
                audio_queue.put(mono_chunk) 
                # Send to GUI for the live graph
                latest_chunk_for_gui = mono_chunk 
    except Exception as e:
        print(f"\nProducer Error: {e}")

producer_thread = threading.Thread(target=capture_loopback, daemon=True)
producer_thread.start()

# ==========================================
# 4. CONSUMER: AI INFERENCE THREAD
# ==========================================
def inference_loop():
    global current_prediction, prediction_color
    SECONDS_TO_BUFFER = 15
    MAX_CHUNKS = SECONDS_TO_BUFFER * 10 
    audio_buffer = [] 

    while True:
        chunk = audio_queue.get()
        audio_buffer.append(chunk)

        if len(audio_buffer) == MAX_CHUNKS:
            current_prediction = "ANALYZING..."
            prediction_color = "#FFFF00" # Yellow
            
            full_audio = np.concatenate(audio_buffer)
            audio_tensor = torch.tensor(full_audio, dtype=torch.float32).unsqueeze(0).to(device)
            resampled_audio = resampler(audio_tensor)
            
            with torch.no_grad():
                logits, _ = model(resampled_audio) 
                probs = torch.softmax(logits, dim=1)
                spoof_prob = probs[0][0].item() * 100
                real_prob = probs[0][1].item() * 100

            # Update the GUI text and color based on the verdict
            if spoof_prob > 50:
                current_prediction = f"⚠️ DEEPFAKE DETECTED ({spoof_prob:.1f}%)"
                prediction_color = "#FF0000" # Red
            else:
                current_prediction = f"✅ REAL AUDIO ({real_prob:.1f}%)"
                prediction_color = "#00FF00" # Green

            audio_buffer.clear()

inference_thread = threading.Thread(target=inference_loop, daemon=True)
inference_thread.start()

# ==========================================
# 5. THE GUI (MAIN THREAD)
# ==========================================
app = QtWidgets.QApplication(sys.argv)

# Setup Window
win = pg.GraphicsLayoutWidget(show=True, title="Live Deepfake Audio Detector")
win.resize(1000, 600)

# Setup Plot (The "Heat Map / Waveform")
plot = win.addPlot(title="Live Audio Feed (48kHz)")
plot.setYRange(-0.5, 0.5) # Lock Y axis so the graph doesn't violently bounce
curve = plot.plot(pen=pg.mkPen('c', width=2)) # 'c' is cyan

# Setup the Verdict Text
verdict_text = pg.TextItem(text="INITIALIZING...", anchor=(0.5, 0))
verdict_text.setPos(2400, 0.4) # Center it roughly
font = verdict_text.textItem.font()
font.setPointSize(24)
font.setBold(True)
verdict_text.textItem.setFont(font)
plot.addItem(verdict_text)

# GUI Update Loop
def update_gui():
    global latest_chunk_for_gui, current_prediction, prediction_color
    
    # 1. Update the scrolling graph
    curve.setData(latest_chunk_for_gui)
    
    # 2. Update the prediction text
    html_format = f'<div style="text-align: center"><span style="color: {prediction_color};">{current_prediction}</span></div>'
    verdict_text.setHtml(html_format)

# Run the GUI update every 30 milliseconds (~30 FPS)
timer = QtCore.QTimer()
timer.timeout.connect(update_gui)
timer.start(30)

print("\n[System] GUI Started. Press Ctrl+C in terminal or close the window to stop.")
sys.exit(app.exec_())