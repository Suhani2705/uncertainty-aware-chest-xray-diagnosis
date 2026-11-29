# Uncertainty-Aware Chest X-ray Diagnosis

A segmentation-guided and uncertainty-aware deep learning framework for chest X-ray classification and clinical report generation using DenseNet121, evidential deep learning, FAISS, and Google's Gemini API.


## Technologies Used

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logoColor=white" alt="FAISS"/>
  <img src="https://img.shields.io/badge/Google_Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Google Gemini"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white" alt="Matplotlib"/>
</p>

## System Architecture

![System Architecture](/dual_head.png)

## Key Features

- DenseNet121-based feature extraction.
- Lung segmentation and segmentation-guided attention.
- Dual-head classification using softmax and evidential outputs.
- Dirichlet-based predictive uncertainty estimation.
- Uncertainty-aware referral of low-confidence cases.
- Grad-CAM visualizations for model interpretability.
- FAISS-based retrieval of visually similar chest X-ray cases.
- Gemini-powered clinical consultation note generation.

## Dataset

This project uses the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

The four classification categories are:

- COVID
- Lung_Opacity
- Normal
- Viral Pneumonia

The implementation uses chest X-ray images and their corresponding lung segmentation masks. Only images with matching masks are included in the current data-loading pipeline.

## Methodology

The framework includes:

1. Image preprocessing and CLAHE enhancement.
2. DenseNet121 feature extraction.
3. Lung segmentation and segmentation-guided attention.
4. Dual-head classification.
5. Evidential uncertainty estimation using Dirichlet distributions.
6. Uncertainty-based prediction acceptance or referral.
7. Extraction of 512-dimensional feature embeddings.
8. FAISS similarity-based retrieval.
9. Gemini-based clinical consultation note generation.

## Experimental Results

The following results are reported in the project abstract.

| Metric | Result |
|---|---:|
| Accepted prediction accuracy | 96% |
| Dice coefficient | 0.9542 |
| Mean IoU | 0.9125 |
| Accepted cases | 3,051 (96.09%) |
| Cases flagged for review | 124 (3.91%) |

**Class-wise F1-scores**

| Class | F1-score |
|---|---:|
| COVID-19 | 0.98 |
| Lung Opacity | 0.93 |
| Normal | 0.96 |
| Viral Pneumonia | 0.98 |

*These are reported project results and should be interpreted alongside the final evaluation configuration.*

## Repository Structure

```text
uncertainty-aware-chest-xray-diagnosis/
│
├── assets/
│   └── architecture.png
│
├── <your-existing-notebook>.ipynb
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

The Jupyter Notebook contains the complete implementation, from data preprocessing and model development to evaluation, uncertainty estimation, retrieval, and report generation.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/Suhani2705/uncertainty-aware-chest-xray-diagnosis.git

cd uncertainty-aware-chest-xray-diagnosis
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and configure its root directory in the notebook:

```python
ROOT_DIR = "/path/to/COVID-19_Radiography_Dataset"
```

Open the existing `.ipynb` notebook in Jupyter Notebook or Google Colab and execute its cells in order.

For Gemini report generation, configure your API key securely using an environment variable or Kaggle Secrets. Do not upload API keys to GitHub.

## Technologies Used

Python, TensorFlow, Keras, DenseNet121, OpenCV, NumPy, Pandas, Scikit-learn, FAISS, Matplotlib, Seaborn, and Google Gemini API.

## Medical Disclaimer

This project is intended for academic research and educational purposes only. It is not a certified medical device and must not replace professional medical judgment or radiologist assessment. All predictions and generated consultation notes require independent clinical verification.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. Dataset and third-party components remain subject to their respective licenses and terms.
