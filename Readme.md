# 🩺 Breast Cancer Detection using Deep Learning

A Deep Learning-based web application that predicts whether a breast tumor is **Benign** or **Malignant** using clinical diagnostic features. The application is built with **TensorFlow/Keras** for model training and **Streamlit** for deployment, allowing users to upload patient data in CSV format and receive instant predictions.

---

## 📌 Project Overview

Breast cancer is one of the leading causes of cancer-related deaths among women worldwide. Early diagnosis significantly improves treatment outcomes.

This project leverages a Neural Network trained on the Wisconsin Breast Cancer Dataset to classify tumors as:

- 🟢 **Benign**
- 🔴 **Malignant**

The deployed Streamlit application provides an easy-to-use interface for batch prediction using CSV files.

---

## 🚀 Features

- 🤖 Deep Learning-based prediction
- 📂 CSV file upload
- 📊 Batch prediction for multiple patients
- 📈 Prediction confidence score
- 📋 Interactive prediction table
- 📥 Download prediction results as CSV
- 🎨 Clean and responsive Streamlit interface

---

## 🛠️ Tech Stack

### Machine Learning

- TensorFlow / Keras
- Scikit-Learn
- NumPy
- Pandas

### Visualization

- Matplotlib

### Deployment

- Streamlit

---

## 📂 Project Structure

```
Breast-Cancer-Detection/
│
├── app.py
├── train.py
├── breast_cancer_model.keras
├── scaler.pkl
├── requirements.txt
├── README.md
├── data.csv
└── images/
```

---

## 📊 Dataset

This project uses the **Breast Cancer Wisconsin Diagnostic Dataset** available through **Scikit-Learn**.

Dataset Characteristics:

- Total Samples: **569**
- Features: **30**
- Classes:
  - Benign
  - Malignant

---

## ⚙️ Machine Learning Pipeline

```
Data Collection
        ↓
Data Preprocessing
        ↓
Feature Selection
        ↓
Train-Test Split
        ↓
Standardization
        ↓
Neural Network Training
        ↓
Model Evaluation
        ↓
Prediction
        ↓
Deployment using Streamlit
```

---

## 🧠 Model Architecture

```
Input Layer (30 Features)
        ↓
Dense Layer (10 Neurons, ReLU)
        ↓
Output Layer (2 Neurons, Sigmoid)
```

### Optimizer

- Adam

### Loss Function

- Sparse Categorical Crossentropy

### Evaluation Metric

- Accuracy

---

## 📈 Model Performance

| Metric | Value |
|---------|-------|
| Training Accuracy | ~99% |
| Validation Accuracy | ~98% |

---

## 🖥️ Running the Project

### Clone Repository

```bash
git clone https://github.com/yourusername/Breast-Cancer-Detection.git
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Run the Application

```bash
streamlit run app.py
```

---

## 📂 Input Format

Upload a CSV file containing the 30 diagnostic features used during model training.

The application automatically removes unnecessary columns such as:

- id
- diagnosis
- label
- Unnamed: 32

before making predictions.

---

## 📊 Output

The application displays:

- Prediction (Benign/Malignant)
- Prediction Confidence
- Summary Statistics
- Interactive Results Table
- Downloadable CSV Report

---

## 📸 Screenshots

> Add screenshots of your Streamlit dashboard here.

Example:

```
images/
    home.png
    prediction.png
    result.png
```

---

## 🔮 Future Improvements

- Upload single patient records
- Interactive medical dashboard
- PDF report generation
- Explainable AI (SHAP/LIME)
- ROC Curve & Confusion Matrix
- Docker deployment
- Cloud deployment (Streamlit Community Cloud)

---

## 👨‍💻 Author

**Amitava Mondal**

B.Tech CSE (Artificial Intelligence)

Passionate about Artificial Intelligence, Machine Learning, Deep Learning, Computer Vision, and Open Source.

---

## ⭐ If you found this project useful

Please consider giving the repository a ⭐ on GitHub.

It helps support the project and motivates future improvements.

---

## 📜 License

This project is intended for **educational and research purposes only**.

It is **not** a substitute for professional medical diagnosis or clinical decision-making.