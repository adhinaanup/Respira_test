import os
import pandas as pd
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

class RespiratoryDataset(Dataset):
    def __init__(self, audio_dir, diagnosis_file, target_sample_rate=16000, duration=5.0, augmentation=False):
        """
        Args:
            audio_dir (str): Path to the directory containing .wav files.
            diagnosis_file (str): Path to the patient_diagnosis.csv file.
            target_sample_rate (int): Sample rate to resample audio to.
            duration (float): Fixed duration in seconds for padding/truncating.
            augmentation (bool): Whether to apply data augmentation (not implemented yet).
        """
        self.audio_dir = audio_dir
        self.target_sample_rate = target_sample_rate
        self.num_samples = int(target_sample_rate * duration)
        self.augmentation = augmentation

        # Load diagnosis
        self.diagnosis_df = pd.read_csv(diagnosis_file, names=['pId', 'diagnosis'])
        # diagnosis file usually has no header or specific header, we force names
        
        # Check if first row is header
        if not str(self.diagnosis_df.iloc[0]['pId']).isdigit():
             self.diagnosis_df = pd.read_csv(diagnosis_file)
             # If columns are not what we expect, rename them
             if 'pId' not in self.diagnosis_df.columns:
                 # Assumption: First column is ID, second is Diagnosis based on standard file
                 self.diagnosis_df.columns = ['pId', 'diagnosis']

        self.diagnosis_map = dict(zip(self.diagnosis_df['pId'].astype(str), self.diagnosis_df['diagnosis']))
        
        # Collect file paths and labels
        self.file_list = []
        self.labels = []
        
        # List all wav files
        for filename in os.listdir(audio_dir):
            if filename.endswith(".wav"):
                # Extract Patient ID (first 3 digits of filename)
                pid = filename.split('_')[0]
                if pid in self.diagnosis_map:
                    self.file_list.append(os.path.join(audio_dir, filename))
                    self.labels.append(self.diagnosis_map[pid])
        
        # Encode labels
        self.le = LabelEncoder()
        self.encoded_labels = self.le.fit_transform(self.labels)
        self.num_classes = len(self.le.classes_)
        print(f"Found {len(self.file_list)} audio files.")
        print(f"Classes: {dict(zip(range(len(self.le.classes_)), self.le.classes_))}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        audio_path = self.file_list[idx]
        label = self.encoded_labels[idx]

        # Load audio
        # We load with original SR then resample to target
        try:
            signal, sr = librosa.load(audio_path, sr=self.target_sample_rate)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return torch.zeros((1, 128, 128)), torch.tensor(label) # Return dummy on error

        # Pad or Truncate
        if len(signal) > self.num_samples:
            signal = signal[:self.num_samples]
        else:
            padding = self.num_samples - len(signal)
            signal = np.pad(signal, (0, padding), 'constant')

        # Generate Mel-Spectrogram
        # Frequencies are key here.
        # n_mels=128, fmax=8000 (Nyquist for 16k)
        mel_spectrogram = librosa.feature.melspectrogram(
            y=signal, 
            sr=self.target_sample_rate, 
            n_mels=128,
            n_fft=2048,
            hop_length=512
        )
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        # Standardize for better training
        mean = np.mean(mel_spectrogram_db)
        std = np.std(mel_spectrogram_db)
        mel_spectrogram_db = (mel_spectrogram_db - mean) / (std + 1e-6)

        # Add channel dimension (C, H, W) for CNN
        # PyTorch expects [Channel, Freq, Time]
        mel_spectrogram_db = torch.tensor(mel_spectrogram_db, dtype=torch.float32).unsqueeze(0)
        
        return mel_spectrogram_db, torch.tensor(label, dtype=torch.long)
