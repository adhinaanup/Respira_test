import torch
import librosa
import numpy as np
import sys
import os
from model import RespiratoryCNN, RespiratoryCRNN

def preprocess_audio(audio_path, target_sample_rate=16000, duration=5.0):
    try:
        # Load audio
        signal, sr = librosa.load(audio_path, sr=target_sample_rate)
        
        # Ensure fixed length
        num_samples = int(target_sample_rate * duration)
        if len(signal) > num_samples:
            signal = signal[:num_samples]
        else:
            padding = num_samples - len(signal)
            signal = np.pad(signal, (0, padding), 'constant')
            
        # Generate Mel-Spectrogram
        mel_spectrogram = librosa.feature.melspectrogram(
            y=signal, 
            sr=target_sample_rate, 
            n_mels=128,
            n_fft=2048,
            hop_length=512
        )
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        # Standardize (using roughly the same stats as training if possible, 
        # but here we use instance normalization which is often robust enough for inference 
        # or we could use the hardcoded mean/std from the dataset if we calculated them globally.
        # In data_loader.py, standardization was done per-sample:
        # mean = np.mean(mel_spectrogram_db)
        # std = np.std(mel_spectrogram_db)
        # mel_spectrogram_db = (mel_spectrogram_db - mean) / (std + 1e-6)
        
        mean = np.mean(mel_spectrogram_db)
        std = np.std(mel_spectrogram_db)
        mel_spectrogram_db = (mel_spectrogram_db - mean) / (std + 1e-6)
        
        # Convert to tensor and add batch/channel dims: (1, 1, 128, time)
        input_tensor = torch.tensor(mel_spectrogram_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return input_tensor
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def predict_disease(audio_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Model
    # Determine num_classes based on training. We know it matches the dataset.
    # From training output: 8 classes.
    model = RespiratoryCRNN(num_classes=8).to(device)
    
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return
        
    model.eval()
    
    # Process Audio
    input_tensor = preprocess_audio(audio_path)
    if input_tensor is None:
        return
        
    input_tensor = input_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted_idx = torch.max(outputs, 1)
        
    # Class Mapping (Sorted Alphabetically as per LabelEncoder default)
    classes = ['Asthma', 'Bronchiectasis', 'Bronchiolitis', 'COPD', 'Healthy', 'LRTI', 'Pneumonia', 'URTI']
    
    predicted_label = classes[predicted_idx.item()]
    confidence = probabilities[0][predicted_idx.item()].item() * 100
    
    print("-" * 30)
    print(f"Audio File: {os.path.basename(audio_path)}")
    print(f"Prediction: {predicted_label}")
    print(f"Confidence: {confidence:.2f}%")
    print("-" * 30)
    
    # Print all probabilities for debugging/info
    print("Class Probabilities:")
    for i, class_name in enumerate(classes):
        print(f"{class_name}: {probabilities[0][i].item()*100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_wav_file>")
        sys.exit(1)
        
    audio_file_path = sys.argv[1]
    
    # Assume model is in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_file_path = os.path.join(script_dir, "respiratory_crnn_model.pth")
    
    predict_disease(audio_file_path, model_file_path)
