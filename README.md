# 200 Bird Species Classification Based on Multi-Layer Perceptron (MLP)

[![Open In Colab](https://img.shields.io/badge/Open_in_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/17gR-6dKkGaMKa5m0BPayyzc39jCIZgjJ?usp=sharing)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

## 📌 Project Overview
This repository contains the implementation and evaluation of custom Artificial Neural Networks (ANNs) built from scratch using PyTorch. Developed for the MCPEO615 Neural Networks course at Mapúa University, this project progresses from a foundational neural network trained on synthetic data to a deep, fully connected feedforward network designed to classify 200 distinct bird species from high-resolution images. 

The primary objective is to demonstrate the end-to-end pipeline of deep learning in PyTorch—encompassing data acquisition, custom DataLoaders, architectural design, mixed-precision training, and model evaluation—while critically analyzing the limitations of MLPs on complex spatial data.

## 🛠️ Technical Competencies
* **Deep Learning Framework:** PyTorch, Torchvision
* **Language:** Python
* **Optimization & Training:** Mixed Precision Training (`torch.amp`), Adam Optimizer, Data Augmentation
* **Core Architectures:** Multi-Layer Perceptron (MLP), Fully Connected Feedforward Networks
* **Evaluation & Visualization:** Scikit-learn, Matplotlib, Seaborn

## 📊 Datasets Used
1. **Synthetic Dataset:** A custom PyTorch `Dataset` generating multi-dimensional random features for baseline model validation.
2. **[200 Bird Species Dataset](https://www.kaggle.com/datasets/kedarsai/bird-species-classification-220-categories):** A complex Kaggle dataset containing high-resolution images. 
   * **Preprocessing:** Training data utilizes active augmentation (random horizontal flips, rotations, and color jitter) to artificially expand the dataset and combat overfitting, while evaluation data is strictly standardized.

## 🧠 Network Architecture
### The BirdClassifierNN
To process 3D image tensors (224x224 RGB pixels), the architecture flattens the input into a 1D vector of 150,528 features. To actively mitigate the severe overfitting inherent in applying standard linear layers to high-dimensional spatial data, the network integrates advanced regularization:
* **Hidden Layers:** Two dense blocks (1024 and 512 neurons).
* **Regularization:** Batch Normalization (`nn.BatchNorm1d`) and Dropout layers (p=0.5).
* **Activation:** ReLU.

## 🚀 Methodology & Training
* **Hardware Acceleration:** Trained using CUDA with optimized data transfer (`pin_memory=True`, `num_workers=2`).
* **Efficiency:** Utilized PyTorch's `GradScaler` and `autocast` for automatic mixed-precision (AMP) training, significantly reducing memory footprint and accelerating computation.
* **Loss & Optimization:** Trained over 50 epochs using Cross-Entropy Loss and the Adam optimizer.

## 📈 Results & Key Findings
The final optimized MLP architecture achieved a **5.52% test accuracy** on the 200-class dataset. 

While numerically low, this performance is over **11 times better than random probability** (0.5%). More importantly, the empirical results successfully highlight a profound architectural limitation: fully connected networks fundamentally fail to preserve the vital spatial hierarchies present in 2D images. 

**Conclusion:** This experiment validates that deploying specialized architectures—specifically Convolutional Neural Networks (CNNs) optimized for spatial feature extraction—is absolutely imperative for high-dimensional image classification tasks.

## 💻 Getting Started

To run this project locally or in Google Colab:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ejramirez525/simple-bird-species-classifier-architecture-based-on-multi-layer-perceptron.git
   cd simple-bird-species-classifier-architecture-based-on-multi-layer-perceptron