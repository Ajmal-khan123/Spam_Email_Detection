# Spam_Email_Detection
Using machine and Deeplearning


# 📧 Spam Email Detection using LSTM

An end-to-end Natural Language Processing (NLP) and Deep Learning project that classifies emails/messages into **Spam** or **Ham** (Legitimate) using a Long Short-Term Memory (LSTM) neural network built with TensorFlow and Keras.

## 📌 Overview
Unsolicited spam emails waste time and pose security risks. This project demonstrates how to preprocess raw text data, handle class imbalance, visualize word frequencies, and train a recurrent neural network to accurately distinguish between spam and non-spam messages.

## 📊 Dataset
- **Source:** `Email.csv` (5,573 total records with `Category` and `Message` columns).
- **Class Distribution:** 
  - Original: 4,825 `ham` vs. 747 `spam`.
  - Balanced: Downsampled `ham` to match `spam`, resulting in **1,494 balanced records** (747 each).

## 🛠️ Tech Stack & Libraries
- **Python 3**
- **Data Manipulation & Visualization:** `NumPy`, `Pandas`, `Matplotlib`, `Seaborn`, `WordCloud`
- **NLP:** `NLTK` (Stopwords removal)
- **Deep Learning:** `TensorFlow` / `Keras` (Tokenizer, Pad Sequences, Embedding, LSTM, Dense)
- **Model Evaluation & Splitting:** `Scikit-Learn`

## ⚙️ Workflow & Architecture
1. **Exploratory Data Analysis (EDA):** Inspected dataset shape and visualized class imbalance using Seaborn countplots.
2. **Data Balancing:** Performed random undersampling on the `ham` class (`random_state=42`) to prevent model bias.
3. **Text Preprocessing & Visualization:** 
   - Lowercased text and removed English stopwords via `nltk.corpus.stopwords`.
   - Generated WordClouds for both Spam and Non-Spam categories to inspect frequent terms.
4. **Tokenization & Padding:** Converted text into integer sequences using Keras `Tokenizer` and standardized sequence lengths (`max_len=100`) with post-padding.
5. **Model Architecture:**
   - `Embedding` Layer (`output_dim=32`)
   - `LSTM` Layer (`16` units)
   - `Dense` Layer (`32` units, `relu` activation)
   - `Dense` Output Layer (`1` unit, `sigmoid` activation)
6. **Training & Optimization:** Compiled with `BinaryCrossentropy` loss and `adam` optimizer, utilizing `EarlyStopping` and `ReduceLROnPlateau` callbacks.

## 🚀 Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install numpy pandas seaborn matplotlib nltk wordcloud tensorflow scikit-learn
```

### Running the Notebook
1. Clone this repository and ensure `Email.csv` is in the root directory.
2. Download NLTK stopwords (if not already installed):
   ```python
   import nltk
   nltk.download('stopwords')
   ```
3. Open and run `Spam_Email_Detection_K2yYUj.ipynb` in Jupyter Notebook or JupyterLab.

## ⚠️ Known Issues / Bug Fixes Needed in Current Notebook
*(Note: Before publishing your final code, review these bugs present in the notebook cells)*:
- **Cell 107:** `balanced_data['Message'].str.replace("", " ")` inserts spaces between every single character, breaking words into individual letters. Remove this line before running stopword removal.
- **Cell 111:** The `return output` statement in `remove_stop_words()` is indented inside the `for` loop, causing the function to return after checking only the first character/word. Unindent `return output` so it sits outside the loop.
- **Cell 135:** `X_test = (X_test == 'space').astype(int)` overwrites `X_test` instead of encoding `y_test = (y_test == 'spam').astype(int)`.
- **Cell 153:** Missing closing parenthesis `)` at the end of the `EarlyStopping(...)` line.
