# GenDetect
### Explainable and Generalizable Deep Learning for AI-Generated Image Detection

GenDetect is a deep learning project designed to distinguish between **REAL images and AI-GENERATED images** using convolutional neural networks and transfer learning.

The project focuses on detecting AI-generated images, evaluating model robustness under different image conditions, and understanding model predictions through explainability techniques.

---

## Project Objectives

- Develop a deep learning model to classify real and AI-generated images.
- Compare a custom CNN with a fine-tuned ResNet50 model.
- Evaluate model performance using classification metrics.
- Investigate robustness under different image transformations.
- Evaluate cross-dataset generalization.
- Apply Grad-CAM to understand model predictions.

## Datasets

The project uses two datasets:

**1. CIFAKE**

A dataset containing real and AI-generated images.

**2. 140k Faces**

A dataset containing real and AI-generated face images.

Both datasets were explored, inspected and preprocessed before model evaluation.

Preprocessing included image resizing, normalization and training data augmentation.

## Deep Learning Models

### 1. Custom CNN

A baseline convolutional neural network developed for binary image classification.

### 2. Fine-tuned ResNet50

A pretrained ResNet50 architecture fine-tuned to distinguish real and AI-generated images.

### Model Comparison Results

| Metric | Custom CNN | Fine-tuned ResNet50 |
|---|---:|---:|
| Accuracy | 93.86% | 97.51% |
| Precision | 93.71% | 98.18% |
| Recall | 94.02% | 96.81% |
| F1-score | 93.87% | 97.49% |
| ROC-AUC | Not available | 99.74% |

**Result:** Fine-tuned ResNet50 outperformed the custom CNN across all four directly comparable classification metrics.

## Robustness Experiments

The model was evaluated under different image conditions to investigate its reliability.

| Experiment | Evaluation |
|---|---|
| JPEG Compression | Different JPEG quality levels |
| Gaussian Noise | Effect of noise on classification |
| Blur | Effect of image blurring |
| Brightness | Changes in image brightness |
| Contrast | Changes in image contrast |
| Color | Changes in colour saturation |
| Cross-Dataset Evaluation | Generalization on an independent dataset |
| Combined Robustness | Comparison across multiple image conditions |

## Explainability – Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to visualize image regions influencing model predictions.

This provides a visual approach to investigating which image regions contribute to the model's classification decisions.

## Technology Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Jupyter Notebook
- Kaggle GPU

## Project Structure

```text
GenDetect/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── Day22_Model_Comparison.md
│
├── experiments/
│   └── Day21_Experimental_Analysis.ipynb
│
├── models/
│
├── notebooks/
│   └── dataset_analysis/
│
├── results/
│   ├── blur_robustness/
│   ├── JPEG_Robustness/
│   ├── Brightness_Robustness/
│   ├── Contrast_Robustness/
│   ├── Color_Robustness/
│   ├── evaluation/
│   ├── explainability/
│   └── model_comparison/
│
├── src/
├── requirements.txt
├── seed.py
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Philomina942/GenDetect.git
```

Navigate to the project directory:

```bash
cd GenDetect
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

**Note:** Dataset files and trained model checkpoint files are excluded from this public repository. They must be obtained separately to reproduce the experiments or run model inference.

---

**Project:** GenDetect

**Focus Areas:** Deep Learning | Computer Vision | Explainable AI | AI-Generated Image Detection