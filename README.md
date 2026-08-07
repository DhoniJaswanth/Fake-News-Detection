# 📰 Fake News Detection Using Machine Learning

A machine learning project that detects whether a given news article is **Fake News** or **Not Fake News** using Natural Language Processing (NLP) and multiple classification algorithms.

The project preprocesses news articles, converts text into numerical features using **TF-IDF Vectorization**, and compares predictions from four machine learning models:

* Logistic Regression
* Decision Tree Classifier
* Gradient Boosting Classifier
* Random Forest Classifier

---

## 📌 Project Overview

Fake news can spread rapidly through online platforms and social media. This project aims to automatically classify news articles based on their textual content.

The system takes a news article as input and predicts one of two classes:

| Class | Meaning         |
| ----- | --------------- |
| `0`   | Fake News       |
| `1`   | Not A Fake News |

The project also provides a manual testing function where users can enter their own news article and receive predictions from all four trained models.

---

## 🚀 Features

* Text preprocessing and cleaning
* TF-IDF based feature extraction
* Multiple machine learning classifiers
* Model performance evaluation
* Accuracy, precision, recall and F1-score
* Manual testing with custom news articles
* Comparison of predictions from multiple models

---

## 🧠 Machine Learning Workflow

The project follows the pipeline below:

News Dataset
     ↓
Data Loading
     ↓
Data Cleaning
     ↓
Text Preprocessing
     ↓
Train/Test Split
     ↓
TF-IDF Vectorization
     ↓
Machine Learning Models
     ↓
Prediction
     ↓
Fake News / Not A Fake News

---

## 📂 Dataset

The project uses two CSV files:

```text
fake.csv
True.csv
```

The datasets contain columns such as:

```text
title
text
subject
date
```

A class label is added during preprocessing:

```python
data_fake["class"] = 0
data_true["class"] = 1
```

The project then combines both datasets and uses the `text` column as the primary input feature. The `title`, `subject`, and `date` columns are removed before training.

---

## 🔧 Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Regex**
* **Matplotlib**
* **Seaborn**
* **Jupyter Notebook**

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
```

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## 🗃️ Project Structure

Recommended repository structure:

```text
Fake-News-Detection/
│
├── fake.csv
├── True.csv
├── Fake_News_Detection.ipynb
├── README.md
└── requirements.txt
```

If the datasets are not included in the repository, place `fake.csv` and `True.csv` in the project directory before running the notebook.

---

## 🧹 Data Preprocessing

The project applies a text-cleaning function before training.

The preprocessing includes:

* Converting text to lowercase
* Removing URLs
* Removing HTML tags
* Removing punctuation
* Removing special characters
* Removing newline characters
* Removing words containing numbers

Example:

```python
def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?]', '', text)
    text = re.sub(r"\W", " ", text)
    text = re.sub(r'https?://\s+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>+', ' ', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', ' ', text)
    return text
```

The cleaned text is then used for model training.

---

## 🔢 TF-IDF Feature Extraction

Since machine learning models cannot directly process raw text, the project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert news articles into numerical feature vectors.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorization = TfidfVectorizer()

xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)
```

The dataset is split into training and testing sets using a **75:25 ratio**.

---

## 🤖 Machine Learning Models

### 1. Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

LR = LogisticRegression()
LR.fit(xv_train, y_train)
```

Test accuracy obtained in the project:

**98.76%**

---

### 2. Decision Tree

```python
from sklearn.tree import DecisionTreeClassifier

DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)
```

The model achieved approximately **99% accuracy** on the test set.

---

### 3. Gradient Boosting

Gradient Boosting was also trained and evaluated. Its classification report shows approximately **99% accuracy**, with precision, recall and F1-score close to 0.99 for both classes.

---

### 4. Random Forest

```python
RF.fit(xv_train, y_train)
```

The Random Forest model achieved:

**98.86% accuracy**

with approximately 0.99 precision, recall and F1-score for both classes.

---

## 📊 Model Performance

| Model               |   Accuracy |
| ------------------- | ---------: |
| Logistic Regression | **98.76%** |
| Decision Tree       |   **~99%** |
| Gradient Boosting   |   **~99%** |
| Random Forest       | **98.86%** |

## The reported results are based on the train/test split used in the notebook.

## 🧪 Manual Testing

The project includes a `manual_testing()` function that accepts custom news text.

The input is first cleaned using the same preprocessing function and then transformed using the trained TF-IDF vectorizer.

The article is then passed to all four models:

```python
pred_LR = LR.predict(new_xv_test)
pred_DT = DT.predict(new_xv_test)
pred_GB = GB.predict(new_xv_test)
pred_RF = RF.predict(new_xv_test)
```

The final output is displayed as:

```text
LR Prediction: Fake News
DT Prediction: Fake News
GB Prediction: Fake News
RF Prediction: Fake News
```

or:

```text
LR Prediction: Not A Fake News
DT Prediction: Not A Fake News
GB Prediction: Not A Fake News
RF Prediction: Not A Fake News
```

The notebook demonstrates examples where all four models produce the same prediction.

---

## ▶️ How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Place `fake.csv` and `True.csv` in the project directory.
4. Open the Jupyter Notebook:

```bash
jupyter notebook
```

5. Open:

```text
Fake_News_Detection.ipynb
```

6. Run the cells sequentially.
7. Enter a news article when prompted for manual testing.

---

## 📈 Evaluation Metrics

The project evaluates the models using:

* Accuracy
* Precision
* Recall
* F1-score
* Classification Report

Example evaluation:

```python
print(classification_report(y_test, pred_rf))
```

The Random Forest classification report reports approximately 0.99 precision, recall and F1-score for both classes.

---

## ⚠️ Important Note

This project is a **machine learning classification system**, not a professional fact-checking system.

A prediction of `Not A Fake News` does not guarantee that a news article is factually true. Similarly, a `Fake News` prediction should not be treated as definitive proof that a claim is false.

The model learns patterns from the dataset used during training and may perform differently on newer or unrelated news sources.

---

## 🔮 Future Improvements

Possible improvements include:

* Use larger and more recent datasets
* Add advanced NLP techniques
* Experiment with Word2Vec or embeddings
* Use transformer-based models such as BERT
* Build a web interface using Flask or Streamlit
* Add probability/confidence scores
* Add explainable AI features
* Perform cross-validation
* Tune model hyperparameters
* Deploy the trained model as an API

---

## 📚 Learning Outcomes

This project demonstrates practical applications of:

* Natural Language Processing
* Text preprocessing
* TF-IDF feature extraction
* Supervised machine learning
* Binary classification
* Model evaluation
* Ensemble learning
* Manual prediction/testing

---

## 👨‍💻 Author

**DHONI JASWANTH**


This project is intended for educational and research purposes.
