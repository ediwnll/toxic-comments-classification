# Toxic Comment Classification Using BERT

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
  - [Data Preprocessing](#data-preprocessing)
  - [Model Architecture](#model-architecture)
  - [Training Procedure](#training-procedure)
  - [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Future Work](#future-work)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

This project focuses on building a **multi-label classification system** for identifying various forms of toxicity in online comments. Using **BERT** (Bidirectional Encoder Representations from Transformers), the system classifies comments into six categories:
- **Toxic**
- **Severe Toxic**
- **Obscene**
- **Threat**
- **Insult**
- **Identity Hate**

The project addresses challenges such as class imbalance and real-world deployment by leveraging modern NLP techniques and handling imbalanced datasets effectively.

---

## Features

- **BERT-based Architecture:** Utilizes Hugging Face's `bert-base-uncased` for robust text understanding.
- **Multi-Label Classification:** Simultaneously detects multiple toxic behaviors in a single comment.
- **Imbalanced Data Handling:** Implements class weighting and custom loss functions for better performance on underrepresented classes.

---

## Technologies Used

- **Programming Language:** Python 3.11
- **Libraries:**
  - **Machine Learning:** PyTorch, Hugging Face Transformers
  - **Data Processing:** Pandas, NumPy, NLTK
  - **Visualization:** Matplotlib, Seaborn
- **Version Control:** GitHub

---

## Dataset

The dataset consists of user-generated comments labeled with one or more toxicity categories. It includes:
- **Features:**
  - `comment_text`: The actual comment.
- **Labels:** Toxicity indicators (`toxic`, `severe_toxic`, etc.).

### Dataset Source
- [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) on Kaggle (requires a Kaggle account).

### Required Files
These files are not included in the repository. Place them in the project root before running the notebooks:

| File | Source |
|------|--------|
| `train.csv`, `test.csv` | Kaggle dataset linked above |
| `glove.42B.300d.txt` | [GloVe](https://github.com/stanfordnlp/GloVe): the 42B-token, 300d vectors (large download, unzip first) |
| `en.wiki.bpe.vs200000.model` | [BPEmb English model](https://bpemb.h-its.org/en/) (vocabulary size 200000) |

---

## Installation

### Prerequisites
- Python 3.11
- pip
- An NVIDIA GPU with CUDA for training (the notebook uses `fp16`)

### Steps to Install

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/ediwnll/toxic-comments-classification.git
   cd toxic-comments-classification
   ```
2. **Set Up a Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   On Windows, this installs the CPU-only version of PyTorch. To train on a GPU, first install a CUDA build using the [PyTorch install guide](https://pytorch.org/get-started/locally/).
   
---

## Usage

### Run Data Preprocessing
- Run `toxic-language-dataset.ipynb` to clean the dataset. It creates `train_preprocess.csv` and `test_preprocess.csv`.

### Train and Evaluate the Model
- Run `training_model.ipynb` to fine-tune BERT, save it to `./model`, and report metrics and confusion matrices on the validation split.
- The trained model is not included in the repository.

---

## Methodology

### Data preprocessing
- Cleaned text data using techniques like stopword removal, punctuation handling, and normalization.
- Tokenized text using BERT's tokenizer to create input IDs and attention masks.

### Model Architecture
- **Base Model:** bert-base-uncased from Hugging Face's Transformers library.
- **Classification Head:** A fully connected layer outputs six labels for multi-label classification.

### Training Procedure
- Used Binary Cross-Entropy with Logits Loss as the loss function, modified to include class weights.
- Enhanced training with:
    - Gradient Clipping
    - Dynamic learning rate scheduling
    - Mixed precision training (fp16)

### Evaluation Metrics:
- **F1-Score:** Assesses the balance between precision and recall for each label.
- **Precision/Recall:** Measures performance on minority classes.
- **Confusion Matrix:** Evaluates classification performance on individual labels.

---

## Results
| Model          | Precision | Recall | F1-Score |
|----------------|-----------|--------|----------|
| Toxic          | 0.81      | 0.85   | 0.83     |
| Severe Toxic   | 0.50      | 0.49   | 0.49     |
| Obscene        | 0.85      | 0.81   | 0.83     |
| Threat         | 0.61      | 0.57   | 0.59     |
| Insult         | 0.74      | 0.75   | 0.75     |
| Identity Hate  | 0.54      | 0.54   | 0.54     |

![Confusion Matrix - Toxic](./image_results/to.png)
![Confusion Matrix - Severe Toxic](./image_results/st.png)
![Confusion Matrix - Obscene](./image_results/os.png)
![Confusion Matrix - Threat](./image_results/th.png)
![Confusion Matrix - Insult](./image_results/is.png)
![Confusion Matrix - Identity Hate](./image_results/ih.png)


---

## Future Work
- Experiment with alternative architecture such as RoBERTa or DistilBERT
- Explore advanced techniques for imbalanced classes
- Integrate the model with an API or add it to an extension for real-time inference

---

## Acknowledgements

- **Hugging Face:** For providing pre-trained models and tools.
- **Pytorch:** For maching learning framework
- **Kaggle:** [Toxic Comment Classification dataset](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)
