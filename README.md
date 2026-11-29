# Uncertainty-Aware Chest X-ray Diagnosis
## A Segmentation-Guided and Uncertainty-Aware Deep Learning Framework with Retrieval-Augmented Generation for Chest X-ray Classification and Clinical Report Generation


The proposed framework integrates a pretrained DenseNet121 backbone, lung segmentation, segmentation-guided attention, dual-head classification, and evidential deep learning to estimate predictive uncertainty.

A Retrieval-Augmented Generation (RAG) module further enhances the system by retrieving visually similar historical cases using FAISS and generating contextual clinical consultation notes using Google's Gemini API.

The system is designed as a clinical decision-support research prototype, with high-uncertainty predictions referred for further radiologist review.

## System Architecture

![System Architecture](/dual_head.jpeg)

## Key Features

- **DenseNet121 Feature Extraction:** Uses ImageNet-pretrained DenseNet121 to learn discriminative radiographic features.
- **Lung Segmentation:** Includes a segmentation branch to identify diagnostically relevant lung regions.
- **Segmentation-Guided Attention:** Uses predicted lung masks to guide classification feature representations.
- **Dual-Head Classification:** Combines a conventional softmax classification head with an evidential classification head.
- **Evidential Deep Learning:** Uses a Dirichlet-based formulation to estimate predictive uncertainty.
- **Uncertainty-Aware Decision Making:** Identifies high-uncertainty cases for additional review.
- **Explainable AI:** Supports Grad-CAM heatmap visualization to understand model predictions.
- **Retrieval-Augmented Generation:** Uses 512-dimensional feature embeddings and a FAISS vector index to retrieve similar historical cases.
- **Clinical Report Generation:** Integrates Google's Gemini API to generate contextual consultation notes based on retrieved cases.

## Dataset

The project uses the **COVID-19 Radiography Database**.

**Dataset source:**

[COVID-19 Radiography Database – Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

The dataset contains chest X-ray images belonging to four classification categories:

| Class | Description |
|---|---|
| COVID | COVID-19 |
| Lung_Opacity | Lung opacity |
| Normal | Normal chest X-ray |
| Viral Pneumonia | Viral pneumonia |

The dataset also provides corresponding lung segmentation masks, which are used by the segmentation branch of the proposed framework.

**Expected directory structure:**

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

Only images with corresponding segmentation masks are included by the current data-loading implementation.

The dataset should be downloaded separately from Kaggle and configured locally. The original dataset files are not included in this GitHub repository.

## Data Preprocessing

The preprocessing pipeline prepares chest X-ray images and segmentation masks for model training and evaluation.

The major preprocessing steps include:

- **Image Resizing:** All images are resized to 224 × 224 pixels.
- **Grayscale Image Loading:** Chest X-ray images are loaded in grayscale format.
- **CLAHE Enhancement:** Contrast Limited Adaptive Histogram Equalization is applied to improve local image contrast.
- **Three-Channel Conversion:** Grayscale images are converted into three-channel inputs compatible with the DenseNet121 backbone.
- **Lung Mask Normalization:** Segmentation masks are normalized before being passed to the segmentation branch.
- **Label Encoding:** Classification labels are converted into one-hot encoded representations.
- **Data Augmentation:** Synchronized horizontal flipping is applied to images and corresponding segmentation masks.
- **Brightness and Contrast Augmentation:** Random brightness and contrast transformations are used to improve model generalization.
- **Class Weighting:** Class weights are incorporated during training to address class imbalance.

The dataset is divided into three subsets:

| Dataset Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Stratified splitting is used to preserve class distributions across the three subsets.

## Model Architecture

### 1. DenseNet121 Feature Extraction

A pretrained DenseNet121 architecture, initialized with ImageNet weights, is used as the shared feature extraction backbone.

It learns discriminative visual representations from chest X-ray images and provides high-level feature maps for downstream segmentation and classification tasks.

### 2. Lung Segmentation Branch

A segmentation decoder consisting of transposed convolution layers is used to generate predicted lung segmentation masks.

The segmentation branch learns to identify lung regions and provides spatial information to guide the classification process.

### 3. Segmentation-Guided Attention

The predicted segmentation map is resized and integrated with the high-level DenseNet121 feature maps.

This mechanism emphasizes diagnostically relevant pulmonary regions and helps the classification network focus on lung-related image features.

### 4. Dual-Head Classification

The classification module contains two complementary output heads:

- **Softmax Head:** Produces conventional multi-class classification probabilities.
- **Evidential Head:** Produces evidence values used to construct Dirichlet distributions for uncertainty estimation.

This dual-head design combines conventional classification with an uncertainty-aware evidential formulation.

### 5. Evidential Uncertainty Estimation

The evidential output is transformed using the softplus activation to obtain non-negative evidence values.

The evidence values are converted into Dirichlet parameters:

\[
\alpha_i = e_i + 1
\]

where \(e_i\) represents the evidence for class \(i\).

Predictive uncertainty is calculated as:

\[
U = \frac{K}{\sum_{i=1}^{K}\alpha_i}
\]

where:

- \(U\) represents predictive uncertainty.
- \(K\) represents the number of classification categories.
- \(\alpha_i\) represents the Dirichlet parameter for class \(i\).

Cases exceeding the selected uncertainty threshold are flagged for additional review rather than being treated as confident predictions.

## Retrieval-Augmented Generation (RAG)

The RAG module enhances the framework by retrieving visually similar historical chest X-ray cases and using them as contextual information for clinical consultation note generation.

A 512-dimensional feature representation extracted from the trained network is used for similarity-based retrieval.

**RAG workflow:**

1. **Feature Extraction:** Extract 512-dimensional embeddings from chest X-ray images.
2. **FAISS Index Construction:** Build a FAISS L2 vector index using the extracted training embeddings.
3. **Metadata Storage:** Store corresponding training labels and retrieval information.
4. **Similarity Retrieval:** Retrieve the top-k visually similar historical cases for a given input image.
5. **Prompt Construction:** Construct a contextual prompt using the retrieved cases and classification information.
6. **Gemini Integration:** Pass the contextual information to Google's Gemini API.
7. **Report Generation:** Generate a clinical consultation note based on the retrieved information and model predictions.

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

**Reported classification accuracy among accepted high-confidence predictions: 96%.**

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
| **Total** | **3,175** | **100%** |

**Note:** These are reported abstract-level results, not independently verified benchmark results. The final repository should include the exact evaluation outputs and uncertainty threshold configuration used to obtain them.

## Explainable AI and Visualization

The framework includes Grad-CAM visualization to highlight image regions contributing to classification predictions.

Additional evaluation and visualization techniques include:

- Confusion matrices for classification performance.
- Multi-class ROC curves.
- Calibration curves.
- Predictive uncertainty distributions.
- Accuracy versus rejection curves.
- Lung segmentation overlays.
- t-SNE feature visualization.
- Inference time analysis.

These visualizations support the interpretation and evaluation of the proposed framework.

## Repository Structure

```text
uncertainty-aware-chest-xray-diagnosis/
│
├── assets/
│   └── architecture.png
│
├── your_notebook_name.ipynb
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

The project implementation is maintained in a **single Jupyter Notebook** containing the complete workflow, from data preprocessing and model development to classification, segmentation, uncertainty estimation, evaluation, FAISS retrieval, and Gemini-based report generation.

The architecture diagram is stored separately in the `assets/` directory and displayed in this README.

## Installation

Clone the repository:

```bash
git clone https://github.com/Suhani2705/uncertainty-aware-chest-xray-diagnosis.git

cd uncertainty-aware-chest-xray-diagnosis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Configuration

Download the COVID-19 Radiography Database from Kaggle:

[Download Dataset](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

Extract the dataset and configure its root directory in the notebook.

Example:

```python
ROOT_DIR = "/path/to/COVID-19_Radiography_Dataset"
```

Ensure that the dataset contains the expected class directories and their corresponding `images/` and `masks/` subdirectories.

## Running the Project

The complete implementation is provided in a single Jupyter Notebook.

Open the existing `.ipynb` file in Jupyter Notebook or Google Colab and execute the cells in the correct order.

The notebook covers the following stages:

1. Environment setup and dependency installation.
2. Dataset loading and preprocessing.
3. Dataset splitting and augmentation.
4. Model architecture construction.
5. Model training.
6. Classification and segmentation evaluation.
7. Evidential uncertainty estimation.
8. Uncertainty-aware prediction analysis.
9. Grad-CAM visualization.
10. FAISS indexing and similarity-based retrieval.
11. Gemini-based clinical consultation report generation.

For Gemini integration, configure your API key using a secure environment variable or Kaggle Secrets.

**Never upload API keys, credentials, or private configuration files to GitHub.**

## Model Checkpoints

Trained model checkpoints can be stored separately from the source code.

Example checkpoint names:

```text
models/
├── densenet121_chest_model.keras
└── novel_evidential_mtl.keras
```

Large model files can be distributed through GitHub Releases or external storage rather than committed directly to the repository.

## Technologies Used

## Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## Future Enhancements

- Development of an interactive clinical decision-support interface.
- Integration of radiologist-verified clinical findings.
- Improved uncertainty calibration and threshold selection.
- External validation using independent chest X-ray datasets.
- Incorporation of richer radiology reports into the retrieval database.
- Deployment as a research-oriented web application.

## Medical Disclaimer

This project is intended strictly for academic research and educational purposes.

It is not a certified medical device and must not be used as a replacement for radiologists, clinical assessment, or professional medical advice.

All generated reports and predictions require independent clinical verification.

## Acknowledgements

We acknowledge the contributors of the COVID-19 Radiography Database and the developers of TensorFlow, Keras, DenseNet121, FAISS, and Google's Gemini API.

## License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.

The dataset and third-party components remain subject to their respective licenses and usage terms.
