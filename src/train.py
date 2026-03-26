import torch
import torch.nn as nn
from torch.utils.data import DataLoader,random_split
from model import RespiratoryCRNN
from data_loader import RespiratoryDataset
from collections import Counter


AUDIO_DIR = "../ICBHI_final_database"
DIAGNOSIS_FILE = "patient_diagnosis.csv"

EPOCHS = 30
BATCH_SIZE = 32
LR = 0.0003


def train_model():

    dataset = RespiratoryDataset(
        audio_dir=AUDIO_DIR,
        diagnosis_file=DIAGNOSIS_FILE
    )

    train_size = int(0.8*len(dataset))
    val_size = len(dataset)-train_size

    train_dataset,val_dataset = random_split(dataset,[train_size,val_size])

    train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    val_loader = DataLoader(val_dataset,batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RespiratoryCRNN(num_classes=8).to(device)

    labels = [label for _,label in dataset.files]

    class_count = Counter(labels)

    weights = []

    for i in range(8):
        weights.append(1.0/class_count[i])

    weights = torch.tensor(weights).float().to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=3,
        factor=0.5
    )

    best_acc = 0

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for x,y in train_loader:

            x,y = x.to(device),y.to(device)

            optimizer.zero_grad()

            outputs = model(x)

            loss = criterion(outputs,y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            _,pred = torch.max(outputs,1)

            total += y.size(0)

            correct += (pred==y).sum().item()

        train_acc = 100*correct/total

        val_acc = evaluate(model,val_loader,device)

        scheduler.step(val_acc)

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print("Loss:",round(total_loss,4))
        print("Train Acc:",round(train_acc,2))
        print("Val Acc:",round(val_acc,2))

        if val_acc > best_acc:

            best_acc = val_acc

            torch.save(model.state_dict(),"best_model.pth")

            print("Best Model Saved")

    print("Best Accuracy:",best_acc)


def evaluate(model,loader,device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x,y in loader:

            x,y = x.to(device),y.to(device)

            outputs = model(x)

            _,pred = torch.max(outputs,1)

            total += y.size(0)

            correct += (pred==y).sum().item()

    return 100*correct/total


if __name__ == "__main__":
    train_model()