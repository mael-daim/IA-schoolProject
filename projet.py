import os
import pandas as pd
import numpy as np
import sklearn as sk
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset


# Définition du modèle classificateur
class AnimalClassifier(nn.Module):
    def __init__(self):
        super(AnimalClassifier, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    # Chemin des données
    data_path = "./data/archive/afhq/"

    #Chemin des données d'entrainement
    train_path = data_path + "train/"
    train_cat_path = train_path + "cat/"
    train_dog_path = train_path + "dog/"
    train_wild_path = train_path + "wild/"

    # Chemin des données de validation
    val_path = data_path + "val/"
    val_cat_path = val_path + "cat/"
    val_dog_path = val_path + "dog/"
    val_wild_path = val_path + "wild/"

    # Création des différentes classes d'animaux
    classes = ['cat','dog','wild']


    # Remplissage des données dans le dataframe d'entrainement
    data_images = [{'path': image, 'classe': currentClass} for currentClass in classes for image in os.listdir(train_path + currentClass + '/')]
    train_df = pd.DataFrame(data_images)

    # Remplissage des données dans le dataframe de validation
    val_df = pd.DataFrame()
    val_df['path'] = os.listdir(val_cat_path) + os.listdir(val_dog_path) + os.listdir(val_wild_path)

# Nettoyage -------------------------------------------------------------------

    # S'assurer qu'aucune data n'est manquante
    if (train_df.isna().sum().any()):
        raise Exception("Des données d'entrainement sont manquantes")
    if (val_df.isna().sum().any()):
        raise Exception("Des données de validation sont manquantes")

    # Passage des images en 128*128 afin de les rendre plus facile et rapide à traiter 
    for index, row in train_df.iterrows(): 
        image_path = train_path + row['classe'] + '/' + row['path'] 
        image = Image.open(image_path) 
        image = image.resize((128, 128)) 
        train_df.at[index, 'image'] = image 

# --------------------------------------------------------------------------------


    # Transformations pour les images
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Chargement des données
    dataset_train = datasets.ImageFolder(root=train_path, transform=transform)
    dataset_val = datasets.ImageFolder(root=val_path, transform=transform)

    train_loader = DataLoader(dataset_train, batch_size=256, shuffle=True)
    val_loader = DataLoader(dataset_val, batch_size=256, shuffle=False)

    
    # Initialisation du modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnimalClassifier().to(device)

    # Définition de la fonction de perte et de l'optimiseur
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Entraînement du modèle
    epochs_list = [1, 5, 10, 25, 50, 100]
    for epochs in epochs_list:
        print(f"\nTraining for {epochs} epochs:")
        model = AnimalClassifier().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

        torch.save(model.state_dict(), f"models_pth/animal_classifier_{epochs}epoch.pth")