import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from data_loader import RespiratoryDataset
from model import RespiratoryCNN, RespiratoryCRNN
import numpy as np

def train_model():
    print("Starting execution of train_model...")
    # Configuration
    # Get the directory where the script is located (src/)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to the project root and point to the database
    AUDIO_DIR = os.path.join(SCRIPT_DIR, '..', 'ICBHI_final_database')
    DIAGNOSIS_FILE = os.path.join(AUDIO_DIR, 'patient_diagnosis.csv')
    BATCH_SIZE = 16
    EPOCHS = 25
    LEARNING_RATE = 0.001
    
    # Check if data exists
    if not os.path.exists(AUDIO_DIR):
        print(f"Error: Directory {AUDIO_DIR} not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    print("Initializing Dataset...")
    full_dataset = RespiratoryDataset(AUDIO_DIR, DIAGNOSIS_FILE)
    
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training on {len(train_dataset)} samples, Testing on {len(test_dataset)} samples.")
    print(f"Number of classes: {full_dataset.num_classes}")

    # Model
    model = RespiratoryCRNN(num_classes=full_dataset.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}, Train Acc: {epoch_acc:.2f}%")
        
        # Save checkpoint
        torch.save(model.state_dict(), "respiratory_crnn_checkpoint.pth")

        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Validation Acc: {val_acc:.2f}%")

    print("Training Complete.")
    torch.save(model.state_dict(), "respiratory_crnn_model.pth")
    print("Model saved to respiratory_crnn_model.pth")

if __name__ == "__main__":
    train_model()
