import os
import torch
import librosa
import numpy as np
from flask import Flask, render_template, request, jsonify
from model import RespiratoryCRNN
from data_loader import FINAL_CLASSES

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "best_model.pth"

CLASSES = FINAL_CLASSES

model = None


def load_model():

    global model

    model = RespiratoryCRNN(num_classes=len(CLASSES)).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    model.eval()

    print("Model Loaded")


load_model()


# -------------------------
# AUDIO PREPROCESSING
# -------------------------
def preprocess_audio(file):

    y, sr = librosa.load(file, sr=22050)

    y = librosa.util.normalize(y)

    y, _ = librosa.effects.trim(y)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=64,
        n_fft=1024,
        hop_length=512,
        fmax=8000
    )

    mel = librosa.power_to_db(mel, ref=np.max)

    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)

    if mel.shape[1] < 128:
        mel = np.pad(mel, ((0,0),(0,128-mel.shape[1])))
    else:
        mel = mel[:,:128]

    mel = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float()

    return mel


# -------------------------
# ROUTES
# -------------------------
@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=["POST"])
def predict():

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files['file']

    temp_path = "temp.wav"

    file.save(temp_path)

    mel = preprocess_audio(temp_path)

    mel = mel.to(device)

    with torch.no_grad():

        output = model(mel)

        probs = torch.softmax(output, dim=1)

        pred = torch.argmax(output, 1).item()

    result = CLASSES[pred]

    confidence = probs[0][pred].item() * 100

    os.remove(temp_path)

    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 2)
    })


if __name__ == "__main__":
    app.run(debug=True)