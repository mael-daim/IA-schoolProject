import os
import shutil
import random


# Script permettant de bien répartir les images

def move_images(train_path, val_path, class_name):
    train_class_path = os.path.join(train_path, class_name)
    val_class_path = os.path.join(val_path, class_name)

    # Liste des fichiers dans le dossier d'entraînement
    train_files = os.listdir(train_class_path)

    # Calculer le nombre de fichiers à déplacer (25%)
    num_files_to_move = int(len(train_files) * 0.25)

    # Sélectionner aléatoirement les fichiers à déplacer
    files_to_move = random.sample(train_files, num_files_to_move)

    # Déplacer les fichiers
    for file_name in files_to_move:
        src_path = os.path.join(train_class_path, file_name)
        dest_path = os.path.join(val_class_path, f"moved_{file_name}")
        shutil.move(src_path, dest_path)

    print(f"{num_files_to_move} fichiers déplacés de {train_class_path} vers {val_class_path}")

# Chemins des dossiers
train_path = "./data/archive/afhq/train/"
val_path = "./data/archive/afhq/val/"

# Classes d'animaux
classes = ['cat', 'dog', 'wild']

# Déplacer les images pour chaque classe
for class_name in classes:
    move_images(train_path, val_path, class_name)