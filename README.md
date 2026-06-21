# 🌱 Cross-Resolution Consistency Learning for Robust Bean Disease Classification

## Overview

Deep learning models often experience significant performance degradation when images are presented at resolutions different from those used during training. Such sensitivity limits their deployment in real-world environments where image quality, scale, and resolution frequently vary.

This project investigates **Cross-Resolution Consistency Learning (CRCL)**, a training strategy designed to improve robustness against resolution changes by encouraging models to produce consistent predictions across multiple scaled versions of the same image.

Using bean disease classification as a case study, we compare the performance of three widely used deep learning architectures:

* VGG-Style CNN
* ResNet18
* Vision Transformer (ViT-B/16)

The proposed framework combines standard classification loss with a consistency regularization term based on Kullback-Leibler Divergence, allowing models to maintain stable predictions across varying image resolutions.

---

## Problem Statement

Deep learning models often fail when images appear at different resolutions or scales. The objective of this project is to train image classification models that maintain consistent predictions across multiple image resolutions using an additional consistency loss term.

For each input image:

* Multiple scaled versions are generated.
* Predictions are obtained for each resolution.
* A consistency loss enforces agreement between predictions.
* Model robustness to scale variation is evaluated.
* Generalization is assessed using an unseen external dataset.

---

## Datasets

### Training Dataset

**Bean Disease Dataset (Kaggle)**

Dataset Link:

https://www.kaggle.com/datasets/therealoise/bean-disease-dataset

Classes:

* Angular Leaf Spot
* Bean Rust
* Healthy

Dataset Split:

* Training: 70%
* Validation: 15%
* Testing: 15%

---

### External Evaluation Dataset

**Bean Disease Dataset (Mendeley Data)**

Dataset Link:

https://data.mendeley.com/datasets/3km9d246z2/3

Classes Used for Testing:

* Angular Leaf Disease
* Healthy (No Disease)

This dataset was never used during training and serves as an unseen benchmark for evaluating model robustness and cross-dataset generalization.

---

## Methodology

### Multi-Resolution Training

For every image, multiple resolutions are generated:

```text
224 × 224
160 × 160
96 × 96
```

The model simultaneously processes different resolutions of the same image during training.

---

### Cross-Resolution Consistency Learning

The training objective combines classification and consistency losses.

#### Classification Loss

```math
L_{CE}
```

Standard Cross-Entropy Loss for supervised learning.

#### Consistency Loss

```math
D_{KL}(P_{low} || P_{high})
```

Kullback-Leibler Divergence is used to align low-resolution predictions with high-resolution predictions.

#### Total Loss Function

```math
L = L_{CE}^{high} + 0.5L_{CE}^{low} + \alpha D_{KL}(P_{low} || P_{high})
```

Where:

* α = 2.0 (Consistency Weight)
* Temperature T = 2

This encourages the model to produce stable predictions across image resolutions.

---

## Model Architectures

### 1. VGG-Style CNN

A custom convolutional neural network inspired by the VGG architecture.

Features:

* Four convolutional blocks
* ReLU activations
* MaxPooling layers
* Dropout regularization
* Fully connected classifier

---

### 2. ResNet18

Pretrained on ImageNet and fine-tuned for bean disease classification.

Features:

* Residual Skip Connections
* Improved Gradient Flow
* Better Feature Reuse
* Strong Generalization Performance

---

### 3. Vision Transformer (ViT-B/16)

Pretrained Vision Transformer fine-tuned on the Bean Disease Dataset.

Features:

* Self-Attention Mechanism
* Global Context Understanding
* Patch-Based Image Representation
* Superior Robustness to Resolution Variations

---

## Experimental Setup

| Parameter                | Value        |
| ------------------------ | ------------ |
| Framework                | PyTorch      |
| Platform                 | Google Colab |
| Optimizer                | Adam         |
| Learning Rate (VGG)      | 1e-4         |
| Learning Rate (ResNet18) | 1e-4         |
| Learning Rate (ViT-B/16) | 3e-5         |
| Batch Size               | 32           |
| Input Resolution         | 224 × 224    |
| Temperature (T)          | 2            |
| Consistency Weight (α)   | 2.0          |

---

## Results

### Classification Performance

| Model         | High Resolution Accuracy | Low Resolution Accuracy |
| ------------- | ------------------------ | ----------------------- |
| VGG-Style CNN | 61.7%                    | 63.8%                   |
| ResNet18      | 94.6%                    | 92.6%                   |
| ViT-B/16      | 98.0%                    | 96.6%                   |

---

## Key Observations

* Vision Transformer (ViT-B/16) achieved the highest classification accuracy.
* ViT-B/16 demonstrated the strongest robustness to image resolution degradation.
* ResNet18 provided an excellent balance between accuracy and computational efficiency.
* Cross-Resolution Consistency Learning successfully reduced performance degradation across varying image scales.
* Consistency regularization improved prediction stability without requiring architectural changes during inference.

---

## Repository Structure

```text
Cross-Resolution-Consistency-Learning/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   ├── train/
│   ├── validation/
│   ├── test/
│   └── unseen_dataset/
│
├── notebooks/
│   └── crl_dl_GRP4.ipynb
│
├── models/
│   ├── vgg_model.py
│   ├── resnet18_model.py
│   └── vit_model.py
│
├── results/
│   ├── training_curves/
│   ├── confusion_matrices/
│   └── evaluation_results/
│
└── report/
    └── Project_Report.pdf
```

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn
* Google Colab

---

## Future Work

* Multi-Scale Feature Fusion
* Self-Supervised Consistency Learning
* Contrastive Learning Approaches
* Lightweight Vision Transformers
* Cross-Crop Disease Classification

---

## Conclusion

This project demonstrates that Cross-Resolution Consistency Learning is an effective strategy for improving robustness in image classification tasks. By enforcing prediction agreement across multiple image resolutions, models become less sensitive to scale variations and exhibit improved generalization. Among the evaluated architectures, ViT-B/16 achieved the best overall performance and the highest resistance to resolution degradation, making it the most effective model for robust bean disease classification.

---

## Authors

**Madhavi**
Deep Learning Laboratory Project
2026

---

## References

1. Bean Disease Dataset (Kaggle)
   https://www.kaggle.com/datasets/therealoise/bean-disease-dataset

2. Bean Disease Dataset (Mendeley Data)
   https://data.mendeley.com/datasets/3km9d246z2/3

3. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.

4. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.

5. Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015.
