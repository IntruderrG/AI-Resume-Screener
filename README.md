# AI-Based Resume Screening & Classification System

An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline built in Python to automate resume categorization and candidate screening using high-performance text classification algorithms.

---

## 📌 Project Overview
HR and recruitment teams handle hundreds of candidate applications per role, making manual resume evaluation extremely time-consuming. This project addresses the challenge by leveraging NLP techniques and Stochastic Gradient Descent (`SGDClassifier`) to automatically parse resume content and categorize candidates into their appropriate job domains with high precision.

---

## 🚀 Key Features
* **High Accuracy & Speed:** Achieves **80%+ accuracy** while executing in under **5 seconds** using sparse TF-IDF feature matrices.
* **Feature Extraction:** Incorporates word-level n-grams `(1, 2)` to capture domain-specific terminology (e.g., *"machine learning"*, *"data analysis"*).
* **Text Preprocessing:** Automated pipeline to clean special characters, normalize text, and remove low-value stop words.
* **Detailed Metrics:** Evaluates predictions using Precision, Recall, F1-Score, and overall accuracy.

---

## 📊 Dataset Information
* **Source:** Kaggle (`snehaanbhawal/resume-dataset`)
* **Volume:** 2,400+ real-world resumes across 24 distinct job categories (e.g., Information Technology, HR, Sales, Finance, Engineering).

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.x
* **Environment:** Google Colab / Jupyter Notebook
* **ML & NLP Libraries:** `scikit-learn`, `pandas`, `numpy`
* **Data Retrieval:** `kagglehub`

---

## 📈 Model Performance & Results
By optimizing the vectorizer vocabulary size (`max_features=15000`) and utilizing sublinear term-frequency scaling alongside Stochastic Gradient Descent, the model delivers strong predictive capabilities across diverse categories:

* **Model:** Stochastic Gradient Descent Classifier (`loss='log_loss'`)
* **Overall Accuracy:** ~80.5%
* **Training Time:** < 5 Seconds

---

## ⚙️ How to Run in Google Colab

1. **Open Google Colab:** Upload or import the `.ipynb` notebook file.
2. **Download Dataset:** Execute the `kagglehub` cell to automatically pull the dataset into your environment:
   ```python
   import kagglehub
   path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
