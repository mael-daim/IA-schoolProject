import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from projet import AnimalClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_path = "./data/archive/afhq/val/"
classes = ['cat', 'dog', 'wild']
epochs_list = [1, 5, 10, 25, 50, 100]

# Transformations pour les images
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Chargement des données de validation
dataset_val = datasets.ImageFolder(root=val_path, transform=transform)
val_loader = DataLoader(dataset_val, batch_size=256, shuffle=False)

def validate_model(model_path):
    # Chargement du modèle
    model = AnimalClassifier().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
    
    accuracy = 100 * correct / total
    return accuracy, all_labels, all_predictions

def do_confusion_matrix(all_labels, all_predictions, classes, epochs):
    # Création de la matrice de confusion pour le modèle standard
    conf_matrix = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Prédictions")
    plt.ylabel("Vraies classes")
    plt.title(f"Matrice de Confusion - Modèle standard {epochs} epochs")
    plt.show()

# Validation de tous les modèles
accuracies = []
accuracies_90_10 = []  # Pour stocker les précisions du modèle 90_10

for epochs in epochs_list:
    # Test du modèle standard
    model_path = f"models_pth/animal_classifier_{epochs}epoch.pth"
    try:
        accuracy, all_labels, all_predictions = validate_model(model_path)
        accuracies.append(accuracy)
        print(f"Modèle standard {epochs} epochs - Précision: {accuracy:.2f}%")
        
        do_confusion_matrix(all_labels, all_predictions, classes, epochs)
    except:
        print(f"Erreur avec le modèle standard {epochs} epochs")
        accuracies.append(0)
    
    # Test du modèle 90_10
    model_90_10_path = f"models_pth/animal_classifier_{epochs}epoch_90_10.pth"
    try:
        accuracy_90_10, all_labels, all_predictions = validate_model(model_90_10_path)
        accuracies_90_10.append(accuracy_90_10)
        print(f"Modèle 90_10 {epochs} epochs - Précision: {accuracy_90_10:.2f}%")
    except:
        print(f"Erreur avec le modèle 90_10 {epochs} epochs")
        accuracies_90_10.append(0)

# Création du graphique comparatif
plt.figure(figsize=(12, 7))
plt.plot(epochs_list, accuracies, 'bo-', label='Modèle standard')
plt.plot(epochs_list, accuracies_90_10, 'ro-', label='Modèle 90/10')
plt.xlabel('Nombre d\'epochs')
plt.ylabel('Précision (%)')
plt.title('Comparaison des modèles : Standard vs 90/10')
plt.grid(True)
plt.legend()

# Ajout des valeurs sur les points
for i, (acc, acc_90_10) in enumerate(zip(accuracies, accuracies_90_10)):
    plt.annotate(f'{acc:.1f}%', 
                (epochs_list[i], acc),
                textcoords="offset points",
                xytext=(0,10),
                ha='center',
                color='blue')
    plt.annotate(f'{acc_90_10:.1f}%', 
                (epochs_list[i], acc_90_10),
                textcoords="offset points",
                xytext=(0,-15),
                ha='center',
                color='red')

# Sauvegarde du graphique
plt.savefig('assets/accuracy_comparison.png')
plt.close()

# Affichage des meilleures performances
best_accuracy = max(accuracies)
best_epochs = epochs_list[accuracies.index(best_accuracy)]
print(f"\nMeilleure performance modèle standard : {best_accuracy:.2f}% avec {best_epochs} epochs")

best_accuracy_90_10 = max(accuracies_90_10)
best_epochs_90_10 = epochs_list[accuracies_90_10.index(best_accuracy_90_10)]
print(f"Meilleure performance modèle 90/10 : {best_accuracy_90_10:.2f}% avec {best_epochs_90_10} epochs")