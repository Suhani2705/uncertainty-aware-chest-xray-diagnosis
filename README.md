# 🩻 Uncertainty-Aware Chest X-ray Diagnosis

### A Segmentation-Guided and Uncertainty-Aware Deep Learning Framework with Retrieval-Augmented Generation for Chest X-ray Classification and Clinical Report Generation

---

## 📌 Overview

This project presents an uncertainty-aware deep learning framework for multi-class chest X-ray classification, lung segmentation, and clinical report generation.

The framework combines DenseNet121, segmentation-guided attention, dual-head classification, and Evidential Deep Learning (EDL) to improve prediction reliability through uncertainty estimation.

Additionally, a Retrieval-Augmented Generation (RAG) module uses FAISS-based similarity retrieval and Google's Gemini API to generate contextual clinical consultation notes.

The system is developed as an academic research prototype to support chest X-ray analysis and assist clinical decision-making.

## 🏗️ System Architecture

The proposed framework integrates deep learning-based feature extraction, lung segmentation, uncertainty-aware classification, and retrieval-augmented report generation.

![System Architecture](dual_head.jpeg)

## ✨ Key Features

- **Multi-Class Classification:** Classifies chest X-ray images into four categories.
- **Lung Segmentation:** Identifies relevant pulmonary regions.
- **Segmentation-Guided Attention:** Incorporates lung-region information into classification.
- **Dual-Head Classification:** Combines conventional and evidential prediction heads.
- **Evidential Deep Learning:** Estimates predictive uncertainty using Dirichlet distributions.
- **Uncertainty-Aware Prediction:** Flags uncertain cases for additional review.
- **Explainable AI:** Supports Grad-CAM-based visualization.
- **Similarity-Based Retrieval:** Retrieves visually similar cases using FAISS.
- **Clinical Report Generation:** Generates contextual consultation notes using Google's Gemini API.

## 📂 Dataset

The project uses the **COVID-19 Radiography Database**.

**Dataset Source:** [COVID-19 Radiography Database – Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

The dataset contains four classification categories:

| Class | Description |
|---|---|
| COVID | COVID-19 |
| Lung_Opacity | Lung opacity |
| Normal | Normal chest X-ray |
| Viral Pneumonia | Viral pneumonia |

Corresponding lung segmentation masks are also utilized for training the segmentation branch.

The dataset is divided into three subsets:

| Dataset Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The dataset must be downloaded separately from Kaggle and configured locally.

## ⚙️ Methodology

The framework uses a pretrained DenseNet121 backbone for extracting image features, while a segmentation branch identifies lung regions to guide the classification process.

A dual-head classification mechanism combines softmax-based predictions with an evidential approach to estimate predictive uncertainty. High-uncertainty predictions are flagged for further review.

The RAG module retrieves visually similar cases using 512-dimensional feature embeddings and FAISS. Retrieved information is then provided to Google's Gemini API to generate contextual clinical consultation notes.

## 📊 Experimental Results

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

**Note:** These are reported abstract-level results and have not been independently verified. Final evaluation outputs and the uncertainty threshold configuration should be included in the repository.

## 🔬 Explainability and Visualization

Grad-CAM is used to highlight image regions contributing to model predictions.

Additional evaluation techniques include:

- Confusion matrices.
- Multi-class ROC curves.
- Calibration curves.
- Predictive uncertainty distributions.
- Accuracy versus rejection curves.
- Lung segmentation overlays.
- t-SNE feature visualization.
- Inference time analysis.

## 📁 Repository Structure

```text
uncertainty-aware-chest-xray-diagnosis/
│
├── dual_head.jpeg
├── evidential_rag.ipynb.ipynb
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

**File Description:**

- `dual_head.jpeg` – Proposed model architecture diagram.
- `evidential_rag.ipynb.ipynb` – Complete project implementation in Jupyter Notebook.
- `requirements.txt` – Required Python dependencies.
- `README.md` – Project documentation.
- `LICENSE` – Project license.
- `.gitignore` – Specifies files excluded from Git tracking.

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/Suhani2705/uncertainty-aware-chest-xray-diagnosis.git

cd uncertainty-aware-chest-xray-diagnosis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 🗂️ Dataset Configuration

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

Extract the dataset and configure its root directory in the notebook.

```python
ROOT_DIR = "/path/to/COVID-19_Radiography_Dataset"
```

Ensure that the dataset contains the expected class directories with their corresponding `images/` and `masks/` subdirectories.

## 🚀 Running the Project

The complete implementation is provided in a single Jupyter Notebook.

1. Open the notebook in Jupyter Notebook or Google Colab.
2. Install the required dependencies.
3. Configure the dataset path.
4. Execute the notebook cells in the correct order.
5. Run the training and evaluation pipeline.
6. Explore classification, segmentation, and uncertainty results.
7. Run FAISS-based retrieval and Gemini-powered report generation.

For Gemini integration, configure your API key using a secure environment variable or Kaggle Secrets.

**Important:** Never upload API keys or credentials to GitHub.

## 🛠️ Technologies Used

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

## 🔭 Future Enhancements

- Development of an interactive clinical decision-support interface.
- Integration of radiologist-verified clinical findings.
- Improved uncertainty calibration.
- External validation using independent chest X-ray datasets.
- Incorporation of richer radiology reports into the retrieval database.
- Deployment as a research-oriented web application.

## ⚠️ Medical Disclaimer

This project is intended strictly for academic research and educational purposes.

It is not a certified medical device and must not be used as a replacement for radiologists, clinical assessment, or professional medical advice.

All generated reports and predictions require independent clinical verification.

## 🙏 Acknowledgements

We acknowledge the contributors of the COVID-19 Radiography Database and the developers of TensorFlow, Keras, DenseNet121, FAISS, and Google's Gemini API.

## 📜 License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.

The dataset and third-party components remain subject to their respective licenses and usage terms.
