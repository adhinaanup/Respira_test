import torch
import librosa
import numpy as np
from model import RespiratoryCRNN

CLASS_NAMES = [
    "Healthy",
    "COPD",
    "Asthma",
    "URTI",
    "LRTI",
    "Bronchiectasis",
    "Bronchiolitis",
    "Pneumonia"
]


def extract_features(file):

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


def predict(file):

    model = RespiratoryCRNN(num_classes=8)

    model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))

    model.eval()

    mel = extract_features(file)

    with torch.no_grad():

        output = model(mel)

        pred = torch.argmax(output, 1).item()

    return CLASS_NAMES[pred]


if __name__ == "__main__":

    file = "C:\Users\HP\main project\Respira\ICBHI_final_database\101_1b1_Pr_sc_Meditron.wav"

    disease = predict(file)

    print("Predicted Disease:", disease)