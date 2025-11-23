# 📊 Projet de Classification d'Animaux

Ce projet a pour but de classifier des images d'animaux en **3 catégories** :  
- 🐶 **Chien (dog)**  
- 🐱 **Chat (cat)**  
- 🦁 **Animal sauvage (wild)**  

Nous utilisons un modèle de **CNN (Convolutional Neural Network)** pour effectuer cette tâche de classification. 

[**Lien des données Kaggle**](https://www.kaggle.com/datasets/andrewmvd/animal-faces/)

---
## 🚨Data🚨

Les données ne sont pas présentes dans le zip rendu de par le poids de ce dernier qui rend le dépôt impossible sur moodle. 

---
## 🫂 Live Share

Nous travaillons avec l'extension Visual Code **Live Share** lors des séances de tp. Vivien a donc tous les commit car host la session. 

---

## 📥 Données

[**Lien des données Kaggle**](https://www.kaggle.com/datasets/andrewmvd/animal-faces/)

C'est une base de données connue pour l'entraînement à la classification d'images.  
- **Presque pas de prétraitement nécessaire :** les images sont déjà normalisées.  
- **Format d'origine :** plan serré sur le visage des animaux, bien cadré, avec une résolution de **512x512 pixels**.
- **16 130** images d'animaux
- Nous avons aussi déplacer certaines données pour avoir **70% test et 30% validation**

---

## 🖼️ Prétraitement des Images

Nous avons néanmoins réduit la taille des images à **128x128 pixels**.  
Cela permet de :  
- ✅ Se concentrer sur les **traits importants** de l'animal.  
- 🚫 **Éliminer les détails inutiles** qui pourraient perturber l'apprentissage.  
- ⚡ **Accélérer le temps de calcul** grâce à un nombre de pixels réduit.  
- 🔉 **Réduire le bruit** : dans un cas où le change est plus significatif cela permet de limiter la capacité du modèle à "mémoriser" des détails spécifiques à certaines images, favorisant ainsi la généralisation.

---


## 📂 Organisation du Projet

- **`projet.py`** : contient tout le code pour l'entraînement, la validation et la visualisation des résultats.  
- **`models_pth`** : sauvegardes de l’état du modèle selon *N* epoch.  
- **`data/`** : dossier des données d’entraînement (`train/`) et de validation (`val/`), organisées par classe.
- **`subsripts`** : contient les scripts python qui servent à certains traitements spécifiques comme la génération de statistiques, corrections des données, etc...
- **̀̀`assets/`** : répertoire contenant les images utilisées dans ce readme et les statistiques 
- **`presentation/`** : slides pour la présentation du projet

---

## 🧠 Modèle Enregistré

Le fichier **`animal_classifier.pth`** correspond à un modèle déjà entraîné.  
Cela permet de :  
- ⚡ Reprendre rapidement l'entraînement si nécessaire.  
- 🔍 Effectuer des tests ou des inférences sans devoir réentraîner le modèle.

---

## ⚙️ Prérequis du projet

Nous utilisons des librairies python spécifiques vous aurez peut-être besoin de taper une de ces commandes 
```bash
pip install pandas
pip install matplotlib
pip install torch
pip install torchvision
pip install scikit-learn
pip install numpy
pip install pillow
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install os
pip install seaborn
```

🐍🔥 L'installation de **PyTorch** pour les gpu avec cuda dépend de la carte graphique, par exemple, dans notre cas, nous avons installé la **version 12.1** pour une **Nvidia RTX 4070 laptop**

---

## 🚀 Lancer le Projet

Pour exécuter le projet :  
```bash
python3 projet.py
```
---
## 📈 Performance

**À l'UCA (Intel® Core™ i7-8700)** : ~ 7,5 mins par epoch


Réalisé avec un **SSD NVME M.2 et 32Go de RAM** :

- **Intel® Core™ i9-14900HX** : ~ 2 mins par epoch

- **En ajoutant RTX 4070 Laptop (25% usage et 3.5Go VRAM sur 8)** : ~ 30 secondes par epoch, le processeur n'est plus qu'utilisé à ~15-20%

---

## 📊 Statistiques

![Distribution des données entre entraînement et validation avant changement](./assets/Repartition_Image_TrainVal.png)

![Distribution des données entre les différentes classes](./assets/Repartition_Image.png)

![Performance du modèle 70/30%](./assets/accuracy_vs_epochs.png)

![Performance du modèle 70/30% vs 90/10%](./assets/accuracy_comparison.png)

![Evolution du Loss](./assets/training_loss_evolution.png)

![CNN vs DT](./assets/cnn_vs_dt_comparison.png)

![matrice de confustion](./assets/matrice_confusion_100epochs.png)

Utilisation des ressources sur **Intel® Core™ i9-14900HX** :

![Intel® Core™ i9-14900HX stat](./assets/cpu.png)

Utilisation des ressources en ajoutant **RTX 4070 Laptop** :

![RTX 4070 Laptop](./assets/gpu.png)

---

## 🚨 Erreurs et Apprentissages

Durant ce projet, nous avons rencontré plusieurs difficultés :

- **Répartition des données inadéquate (90/10)** :
    - ❌ Trop peu de données de validation
    - ❌ Surapprentissage sur les données d'entraînement
    - ✅ Correction vers 70/30 pour plus de robustesse

- **Infrastructure sous-dimensionnée** :
    - ❌ Utilisation initiale des PC de l'IUT (7.5 min/epoch)
    - ❌ Temps de développement ralenti
    - ✅ Migration vers hardware plus puissant (30s/epoch)

- **Architecture du code** :
    - ❌ Code dans un seul fichier
    - ❌ Redémarrage complet à chaque modification
    - ✅ Séparation des différentes tâches en plusieurs fichiers

---