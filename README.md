# Segmentation-Guided and Uncertainty-Aware Deep Learning for Chest X-ray Classification and Clinical Report Generation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.1-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-DenseNet121-red)
![Medical AI](https://img.shields.io/badge/Domain-Medical%20Imaging-green)
![RAG](https://img.shields.io/badge/AI-RAG-purple)

## Overview

This project presents a segmentation-guided and uncertainty-aware deep learning framework for automated chest X-ray classification and clinical report generation.

The proposed framework integrates a pretrained DenseNet121 backbone, lung segmentation, segmentation-guided attention, dual-head classification, and evidential deep learning to estimate predictive uncertainty.

A Retrieval-Augmented Generation (RAG) module further enhances the system by retrieving visually similar historical cases using FAISS and generating contextual clinical consultation notes using Google's Gemini large language model.

The system is designed as a clinical decision-support research prototype, with high-uncertainty predictions referred for further radiologist review.

## Key Features

- **DenseNet121 Feature Extraction:** Uses ImageNet-pretrained DenseNet121 to learn discriminative radiographic features.
- **Lung Segmentation:** Includes a segmentation branch to identify diagnostically relevant lung regions.
- **Segmentation-Guided Attention:** Uses predicted lung masks to guide the classification feature representations.
- **Dual-Head Classification:** Combines a conventional softmax classification head with an evidential classification head.
- **Evidential Deep Learning:** Uses a Dirichlet-based formulation to estimate predictive uncertainty.
- **Uncertainty-Aware Decision Making:** Automatically identifies high-uncertainty cases for additional review.
- **Explainable AI:** Supports Grad-CAM heatmap visualization for understanding model attention.
- **Retrieval-Augmented Generation:** Uses 512-dimensional feature embeddings and a FAISS vector index to retrieve similar historical cases.
- **Clinical Report Generation:** Integrates Google's Gemini model to generate contextual consultation notes based on retrieved cases.

## System Architecture

The proposed framework consists of the following stages:

1. Chest X-ray image acquisition.
2. Image preprocessing and CLAHE enhancement.
3. DenseNet121-based feature extraction.
4. Lung segmentation branch.
5. Segmentation-guided attention mechanism.
6. Dual-head classification using softmax and evidential outputs.
7. Dirichlet-based uncertainty estimation.
8. Uncertainty-aware acceptance or referral.
9. Feature embedding extraction.
10. FAISS-based retrieval of similar historical cases.
11. Gemini-based clinical consultation report generation.

## Dataset

The project uses the **COVID-19 Radiography Database**.

Dataset source:

https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

The four classification categories are:

| Class | Description |
|---|---|
| COVID | COVID-19 |
| Lung_Opacity | Lung opacity |
| Normal | Normal chest X-ray |
| Viral Pneumonia | Viral pneumonia |

The dataset contains chest X-ray images and corresponding lung segmentation masks.

Expected directory structure:

```text
COVID-19_Radiography_Dataset/
│
├── COVID/
│   ├── images/
│   └── masks/
│
├── Lung_Opacity/
│   ├── images/
│   └── masks/
│
├── Normal/
│   ├── images/
│   └── masks/
│
└── Viral Pneumonia/
    ├── images/
    └── masks/
```

Only images with corresponding masks are included by the current data-loading implementation.

## Data Preprocessing

The preprocessing pipeline includes:

- Image resizing to 224 × 224.
- Grayscale image loading.
- CLAHE-based contrast enhancement.
- Conversion of grayscale images into three-channel inputs.
- Lung mask normalization.
- One-hot encoding of classification labels.
- Synchronized horizontal flipping of images and segmentation masks.
- Random brightness and contrast augmentation.
- Class-weight-based training.

The dataset is divided into:

- Training: 70%
- Validation: 15%
- Testing: 15%

Stratified splitting is used to preserve class distributions.

## Model Architecture

### 1. Feature Extraction

DenseNet121 pretrained on ImageNet is used as the shared feature extraction backbone.

### 2. Lung Segmentation Branch

A segmentation decoder uses transposed convolution layers to generate lung segmentation masks.

### 3. Segmentation-Guided Attention

The predicted segmentation map is resized and integrated with the high-level DenseNet121 feature maps to emphasize pulmonary regions.

### 4. Dual-Head Classification

The classification module contains two outputs:

- Softmax head: Produces conventional multi-class probabilities.
- Evidential head: Produces evidence values used to construct Dirichlet distributions.

### 5. Uncertainty Estimation

The evidential output is transformed using the softplus activation.

Dirichlet parameters are calculated as:

\[
\alpha_i=e_i+1
\]

Predictive uncertainty is calculated as:

\[
U=\frac{K}{\sum_{i=1}^{K}\alpha_i}
\]

where K represents the number of classification categories.

Cases exceeding the selected uncertainty threshold are referred for additional review.

## Retrieval-Augmented Generation (RAG)

The RAG module uses the learned 512-dimensional feature representation to retrieve visually similar historical chest X-ray cases.

The retrieval pipeline consists of:

1. Extracting 512-dimensional embeddings.
2. Building a FAISS L2 vector index.
3. Storing corresponding training labels as retrieval metadata.
4. Retrieving the top-k similar cases.
5. Constructing a contextual clinical prompt.
6. Generating a consultation note using Google's Gemini API.

The generated text is intended to assist radiologists and should not be considered an independent medical diagnosis.

## Experimental Results

The following results are reported in the project abstract and should be reproduced using the final evaluation configuration.

### Classification Performance

| Class | F1-score |
|---|---:|
| COVID-19 | 0.98 |
| Lung Opacity | 0.93 |
| Normal | 0.96 |
| Viral Pneumonia | 0.98 |

Reported classification accuracy among accepted high-confidence predictions: **96%**.

### Segmentation Performance

| Metric | Score |
|---|---:|
| Dice Coefficient | 0.9542 |
| Mean IoU | 0.9125 |

### Uncertainty-Aware Evaluation

| Category | Cases | Percentage |
|---|---:|---:|
| Accepted | 3,051 | 96.09% |
| Flagged for review | 124 | 3.91% |
| Total | 3,175 | 100% |

**Note:** These are reported abstract-level results, not independently verified benchmark results. The final repository should include the exact evaluation outputs and threshold configuration used to obtain them.

## Explainable AI

The framework includes Grad-CAM visualization to highlight image regions contributing to classification predictions.

Additional evaluation visualizations include:

- Confusion matrices.
- Multi-class ROC curves.
- Calibration curves.
- Uncertainty distributions.
- Accuracy versus rejection curves.
- Lung segmentation overlays.
- t-SNE feature visualization.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/segmentation-guided-uncertainty-aware-chest-xray-rag.git

cd segmentation-guided-uncertainty-aware-chest-xray-rag
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Configuration

Download the COVID-19 Radiography Database from Kaggle and configure the dataset root directory.

Example:

```python
ROOT_DIR = "/path/to/COVID-19_Radiography_Dataset"
```

Ensure that every class contains its corresponding `images` and `masks` folders.

## Running the Project

The initial implementation is provided as a Jupyter Notebook.

Open:

```text
notebooks/chest_xray_evidential_rag.ipynb
```

Execute the notebook in the correct order:

1. Environment setup.
2. Dataset loading and preprocessing.
3. Dataset splitting.
4. Model architecture construction.
5. Model training.
6. Classification and segmentation evaluation.
7. Evidential uncertainty estimation.
8. Grad-CAM visualization.
9. FAISS indexing and retrieval.
10. Gemini-based report generation.

For Gemini integration, configure your API key using a secure environment variable or Kaggle Secrets. Never upload API keys to GitHub.

## Model Checkpoints

Trained model files should be stored separately from the source code.

Example checkpoint names:

```text
models/
├── densenet121_chest_model.keras
└── novel_evidential_mtl.keras
```

Large model files can be distributed through GitHub Releases or external storage.

## Technologies Used

- Python
- TensorFlow / Keras
- DenseNet121
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- FAISS
- Google Gemini API
- Jupyter Notebook

## Future Enhancements

- Development of an interactive clinical decision-support interface.
- Integration of radiologist-verified clinical findings.
- Improved uncertainty calibration.
- External validation using independent chest X-ray datasets.
- Incorporation of richer radiology reports into the retrieval database.
- Deployment as a research-oriented web application.

## Medical Disclaimer

This project is intended strictly for academic research and educational purposes.

It is not a certified medical device and must not be used as a replacement for radiologists, clinical assessment, or professional medical advice.

All generated reports and predictions require independent clinical verification.

## Acknowledgements

We acknowledge the contributors of the COVID-19 Radiography Database and the developers of TensorFlow, Keras, FAISS, and Google's Gemini API.

## License

This project is released under the MIT License, subject to the licenses and usage terms of the underlying datasets and third-party components.
