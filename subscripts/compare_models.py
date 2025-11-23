import sys
import os

# Ajouter le dossier parent au path pour pouvoir importer projet.py
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import torch
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from PIL import Image
from projet import AnimalClassifier
import matplotlib.pyplot as plt

def load_and_preprocess_data(data_path):
    # Transformations similaires à celles du CNN
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    
    # Chargement des données
    dataset = ImageFolder(root=data_path, transform=transform)
    
    # Conversion en format compatible sklearn
    X = []
    y = []
    for img, label in dataset:
        # Convertir le tenseur en array et aplatir l'image
        flat_img = img.numpy().flatten()
        X.append(flat_img)
        y.append(label)
    
    return np.array(X), np.array(y)

def evaluate_cnn(model_path, val_loader, device):
    model = AnimalClassifier().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return accuracy_score(all_labels, all_preds)

# Chemins des données
train_path = "./data/archive/afhq/train/"
val_path = "./data/archive/afhq/val/"

# Préparation des données
X_train, y_train = load_and_preprocess_data(train_path)
X_val, y_val = load_and_preprocess_data(val_path)

# Entraînement du Decision Tree
dt_classifier = DecisionTreeClassifier(max_depth=10)
dt_classifier.fit(X_train, y_train)

# Évaluation du Decision Tree
dt_predictions = dt_classifier.predict(X_val)
dt_accuracy = accuracy_score(y_val, dt_predictions)

# Évaluation du CNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
val_dataset = ImageFolder(root=val_path, transform=transform)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=256, shuffle=False)

epochs_list = [1, 5, 10, 25, 50, 100]
cnn_accuracies = []

for epochs in epochs_list:
    model_path = f"models_pth/animal_classifier_{epochs}epoch.pth"
    try:
        cnn_acc = evaluate_cnn(model_path, val_loader, device)
        cnn_accuracies.append(cnn_acc)
        print(f"CNN avec {epochs} epochs - Précision: {cnn_acc:.4f}")
    except:
        print(f"Erreur avec le modèle {epochs} epochs")
        cnn_accuracies.append(0)

print(f"\nPrécision Decision Tree: {dt_accuracy:.4f}")

# Visualisation comparative
plt.figure(figsize=(10, 6))
plt.plot(epochs_list, cnn_accuracies, 'bo-', label='CNN')
plt.axhline(y=dt_accuracy, color='r', linestyle='--', label='Decision Tree')
plt.xlabel('Nombre d\'époques (CNN)')
plt.ylabel('Précision')
plt.title('Comparaison CNN vs Decision Tree')
plt.legend()
plt.grid(True)
plt.savefig('assets/cnn_vs_dt_comparison.png')
plt.close()