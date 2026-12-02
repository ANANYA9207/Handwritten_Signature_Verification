# ✍️ AI-Based Handwritten Signature Verification

An AI-powered handwritten signature verification system that uses a **Siamese Neural Network with ResNet-18** to determine whether two handwritten signatures are sufficiently similar or likely forged.

## 🚀 Project Overview

Signature verification is an important biometric authentication technique used in banking, legal documents, financial transactions, and identity verification.

This project uses **deep learning and metric learning** to compare two signature images and calculate their similarity using learned feature embeddings.

The system takes:

- 📝 Reference Signature
- 📝 Signature to Verify

And produces:

- **Similarity Distance**
- **Verification Result**
- **Genuine / Forged Prediction**

## 🧠 Model Architecture

The project uses a **Siamese Neural Network** consisting of:

```text
Input Signature 1 ──┐
                    ├── ResNet-18 ── Feature Embedding ──┐
Input Signature 2 ──┘                                     │
                                                          ↓
                                                Euclidean Distance
                                                          ↓
                                                       Threshold
                                                          ↓
                                                  Genuine / Forged
```

## 🛠️ Technologies Used

- Python
- PyTorch
- ResNet-18
- Siamese Neural Network
- OpenCV
- Streamlit
- NumPy
- Scikit-learn

## ✨ Features

- Compare two handwritten signature images.
- Extract deep features using ResNet-18.
- Calculate similarity using Euclidean distance.
- Identify genuine and forged signatures.
- Interactive web interface using Streamlit.

## 📂 Project Structure

```text
Handwritten_Signature_Verification/
│
├── app.py
├── training.py
├── train_test_code.py
├── best_siamese_resnet_signature.pth
├── siamese_resnet_signature_final.pth
├── .gitignore
├── README.md
│
└── guide/
    ├── dataset information.png
    └── handwritten_signature_verification_project_guide.pdf
```

## ▶️ How to Run

1. Clone the repository:

```bash
git clone https://github.com/ANANYA9207/Handwritten_Signature_Verification.git
```

2. Navigate to the project folder:

```bash
cd Handwritten_Signature_Verification
```

3. Install the required dependencies:

```bash
pip install torch torchvision streamlit opencv-python numpy scikit-learn pillow
```

4. Run the application:

```bash
streamlit run app.py
```

## 🎯 Applications

- Banking and financial authentication
- Document verification
- Identity verification
- Fraud detection
- Legal document authentication
