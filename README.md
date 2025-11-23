# 📊 Animal Classification Project

This project aims to classify animal images into three categories:  
- 🐶 **Dog**  
- 🐱 **Cat**  
- 🦁 **Wild animal**

I use a Convolutional Neural Network (CNN) to perform this classification task.

[**Kaggle dataset link**](https://www.kaggle.com/datasets/andrewmvd/animal-faces/)

---
## 🚨 Data

The dataset is not included in the repository due to its size, which prevented uploading it on github.

---
## 📥 Dataset

[**Kaggle dataset link**](https://www.kaggle.com/datasets/andrewmvd/animal-faces/)

This is a well-known dataset for image classification training.  
- **Almost no preprocessing required:** images are already normalized.  
- **Original format:** close-up, well-framed animal faces at **512×512 pixels**.  
- **16,130** animal images.  
- I also moved some data to obtain **70% test and 30% validation**.

---
## 🖼️ Image Preprocessing

I reduced image size to **128×128 pixels**. This enables:  
- ✅ Focus on the animal’s **salient features**.  
- 🚫 Remove **irrelevant details** that may hinder learning.  
- ⚡ Speed up computation due to fewer pixels.  
- 🔉 Reduce noise: when background variation is significant, downscaling helps limit the model’s ability to memorize image-specific details, thereby improving generalization.

---
## 📂 Project Structure

- **`projet.py`**: contains the code for training, validation and result visualization.  
- **`models_pth`**: saved model states for various epochs.  
- **`subsripts`**: contains Python scripts used for specific tasks such as generating statistics, correcting data, etc.  
- **`assets/`**: directory containing images used in this README and the statistics.

---
## 🧠 Saved Model

The file **`animal_classifier.pth`** corresponds to a pre-trained model. It allows you to:  
- ⚡ Quickly resume training if needed.  
- 🔍 Run tests or inference without retraining from scratch.

---
## ⚙️ Project Requirements

I use several Python packages. You may need to run the following commands:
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

🐍🔥 Installing PyTorch with GPU support (CUDA) depends on your GPU. In our case we installed **version 12.1** for an **Nvidia RTX 4070 Laptop**.

---
## 🚀 Running the Project

To run the project:
```bash
python3 projet.py
```
---
## 📈 Performance

- On an UCA machine (Intel® Core™ i7-8700): ~7.5 minutes per epoch.

Tested with an NVMe M.2 SSD and 32 GB of RAM:

- **Intel® Core™ i9-14900HX**: ~2 minutes per epoch.
- Adding an **RTX 4070 Laptop** (25% usage, ~3.5 GB VRAM of 8 GB): ~30 seconds per epoch; CPU utilization drops to ~15–20%.

---
## 🚨 Issues and Lessons Learned

During this project we encountered several challenges:

- **Inadequate data split (90/10)**:
    - ❌ Too few validation examples.
    - ❌ Overfitting on the training set.
    - ✅ Adjusted to 70/30 for greater robustness.

- **Underpowered infrastructure**:
    - ❌ Initial use of IUT PCs (7.5 min/epoch).
    - ❌ Slower development cycles.
    - ✅ Migrated to more powerful hardware (30 s/epoch).

- **Code architecture**:
    - ❌ All code in a single file.
    - ❌ Full restart required after each change.
    - ✅ Split tasks across multiple files.

---
## 📊 Statistics

![Distribution between training and validation before change](./assets/Repartition_Image_TrainVal.png)

![Class distribution](./assets/Repartition_Image.png)

![Model performance 70/30%](./assets/accuracy_vs_epochs.png)

![Model performance 70/30% vs 90/10%](./assets/accuracy_comparison.png)

![Loss evolution](./assets/training_loss_evolution.png)

![CNN vs DT](./assets/cnn_vs_dt_comparison.png)

![Confusion matrix](./assets/matrice_confusion_100epochs.png)

Resource usage on **Intel® Core™ i9-14900HX**:

![Intel® Core™ i9-14900HX stats](./assets/cpu.png)

Resource usage with **RTX 4070 Laptop**:

![RTX 4070 Laptop](./assets/gpu.png)
