import os
import torch
import librosa
import numpy as np
from flask import Flask, render_template, request, jsonify
from model import RespiratoryCNN, RespiratoryCRNN

app = Flask(__name__)

# --- Model & Config ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "respiratory_crnn_model.pth"
CLASSES = ['Asthma', 'Bronchiectasis', 'Bronchiolitis', 'COPD', 'Healthy', 'LRTI', 'Pneumonia', 'URTI']

model = None

def load_model():
    global model
    try:
        model = RespiratoryCRNN(num_classes=len(CLASSES)).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

load_model()

# --- Helper Functions ---
def preprocess_audio(audio_path, target_sample_rate=16000, duration=5.0):
    try:
        signal, sr = librosa.load(audio_path, sr=target_sample_rate)
        num_samples = int(target_sample_rate * duration)
        if len(signal) > num_samples:
            signal = signal[:num_samples]
        else:
            padding = num_samples - len(signal)
            signal = np.pad(signal, (0, padding), 'constant')
            
        mel_spectrogram = librosa.feature.melspectrogram(
            y=signal, sr=target_sample_rate, n_mels=128, n_fft=2048, hop_length=512
        )
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        mean = np.mean(mel_spectrogram_db)
        std = np.std(mel_spectrogram_db)
        mel_spectrogram_db = (mel_spectrogram_db - mean) / (std + 1e-6)
        
        input_tensor = torch.tensor(mel_spectrogram_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return input_tensor
    except Exception as e:
        print(f"Preprocessing Error: {e}")
        return None

# --- Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    # Save temp file
    temp_path = "temp_audio.wav"
    try:
        file.save(temp_path)
        
        input_tensor = preprocess_audio(temp_path)
        if input_tensor is None:
             return jsonify({'error': 'Error processing audio file'}), 500

        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted_idx = torch.max(outputs, 1)

        predicted_label = CLASSES[predicted_idx.item()]
        confidence = probabilities[0][predicted_idx.item()].item() * 100
        
        # Prepare detailed probabilities for chart
        probs_dict = {
            cls: round(prob.item() * 100, 2) 
            for cls, prob in zip(CLASSES, probabilities[0])
        }

        return jsonify({
            'prediction': predicted_label,
            'confidence': round(confidence, 2),
            'probabilities': probs_dict
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    # Debug mode is useful for development
    app.run(debug=True)
