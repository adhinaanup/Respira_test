import os
import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


CLASS_MAP = {
    "Healthy":0,
    "COPD":1,
    "Asthma":2,
    "URTI":3,
    "LRTI":4,
    "Bronchiectasis":5,
    "Bronchiolitis":6,
    "Pneumonia":7
}

FINAL_CLASSES = [
"Healthy",
"COPD",
"Asthma",
"URTI",
"LRTI",
"Bronchiectasis",
"Bronchiolitis",
"Pneumonia"
]


class RespiratoryDataset(Dataset):

    def __init__(self,audio_dir,diagnosis_file):

        self.audio_dir = audio_dir

        diagnosis = pd.read_csv(diagnosis_file)

        self.diagnosis_dict = dict(zip(diagnosis.ID,diagnosis.CLASS))

        self.files = []

        for file in os.listdir(audio_dir):

            if file.endswith(".wav"):

                try:
                    patient_id = int(file.split("_")[0])
                except:
                    continue

                if patient_id in self.diagnosis_dict:

                    label = self.diagnosis_dict[patient_id]

                    if label in CLASS_MAP:

                        self.files.append((file,CLASS_MAP[label]))

        print("Total Samples:",len(self.files))

    def __len__(self):
        return len(self.files)

    def extract_features(self,file_path):

        y,sr = librosa.load(file_path,sr=22050)

        y = librosa.util.normalize(y)

        y,_ = librosa.effects.trim(y)

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=64,
            n_fft=1024,
            hop_length=512,
            fmax=8000
        )

        mel = librosa.power_to_db(mel,ref=np.max)

        mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)

        if mel.shape[1] < 128:
            mel = np.pad(mel,((0,0),(0,128-mel.shape[1])))
        else:
            mel = mel[:,:128]

        return mel

    def __getitem__(self,idx):

        file,label = self.files[idx]

        file_path = os.path.join(self.audio_dir,file)

        mel = self.extract_features(file_path)

        mel = torch.tensor(mel).unsqueeze(0).float()

        label = torch.tensor(label).long()

        return mel,label