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

# print(train_df.tail())
# print(val_df.tail())


# S'assurer qu'aucune data n'est manquante
if (train_df.isna().sum().any()):
    raise Exception("Des données d'entrainement sont manquantes")
if (val_df.isna().sum().any()):
    raise Exception("Des données de validation sont manquantes")


counts = train_df['classe'].value_counts()
plt.pie(counts, labels=[f'{label}\n{count} ({count/len(train_df)*100:.1f}%)' 
    for label, count in zip(counts.index, counts)],
    autopct='%1.1f%%')
plt.title('Distribution des classes dans les données d\'entrainement')
plt.show()

train_count = len(train_df)
val_count = len(val_df)
total_count = train_count + val_count

plt.pie([train_count, val_count], 
    labels=[f'Entrainement\n{train_count} ({train_count/total_count*100:.1f}%)',
        f'Validation\n{val_count} ({val_count/total_count*100:.1f}%)'],
    autopct='%1.1f%%')
plt.title('Distribution des données entre entrainement et validation')
plt.show()