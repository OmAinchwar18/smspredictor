# 📧 SMS Spam Detection System

An end-to-end Machine Learning project to classify SMS messages as either **Spam** or **Ham** (Not Spam). This project includes data analysis, text preprocessing, model training with hyperparameter tuning, and a Streamlit web application for real-time predictions.

## 📁 Project Structure

```
sms-spam-detection/
├── notebook.ipynb          # Main analysis notebook (EDA, Preprocessing, Model Training)
├── app.py                  # Streamlit web application
├── model.pkl               # Saved trained Machine Learning model (Random Forest)
├── vectorizer.pkl          # Saved TF-IDF vectorizer
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 📊 Dataset Information
- The dataset used is `spam_extended_2000.csv`, which contains two main columns:
  - `v1`: The target label (ham/spam).
  - `v2`: The raw SMS message.
- The dataset undergoes rigorous cleaning to remove nulls, duplicates, and unneeded columns.

## ✨ Features
1. **Comprehensive EDA**: Understand data distribution using Word Clouds, bar charts, and histograms.
2. **Text Preprocessing**: Includes lowercasing, punctuation removal, stopword removal, and stemming using `nltk`.
3. **Robust Modeling**: Compares Naive Bayes, Logistic Regression, Support Vector Machine, and Random Forest.
4. **Interactive Web App**: A user-friendly Streamlit interface to test custom SMS messages in real-time.

## 🛠️ Technologies Used
- **Language**: Python 3.x
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Natural Language Processing**: NLTK
- **Visualization**: Matplotlib, Seaborn, WordCloud
- **Web Framework**: Streamlit

## 🚀 Installation & Usage

### 1. Prerequisites
Make sure you have Python installed. It is recommended to use a virtual environment.

### 2. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

### 3. Running the Jupyter Notebook
To view the analysis, visualizations, and model training steps:
```bash
jupyter notebook notebook.ipynb
```
*Note: Run all cells to see the interactive outputs.*

### 4. Running the Streamlit App
To start the web application and test the model:
```bash
streamlit run app.py
```
This will open the app in your default web browser (usually at `http://localhost:8501`).

## 📈 Model Performance
After evaluating multiple models, **Random Forest** (and Naive Bayes) demonstrated excellent performance, particularly focusing on **Precision** (minimizing False Positives).
- **Accuracy**: ~97%
- **Precision**: ~99%
- **Recall**: ~85%

## 📸 Screenshots
*(Add your application screenshots here once deployed)*
- **Home Page**: (Screenshot of the Streamlit App)
- **Spam Prediction**: (Screenshot showing a Spam alert)
- **Ham Prediction**: (Screenshot showing a Ham alert)

## 🔮 Future Enhancements
1. Implement Deep Learning models (LSTM/BERT) to capture semantic meaning better.
2. Incorporate a larger and more diverse dataset to improve generalization.
3. Add more feature engineering techniques like counting special characters or URLs.

## 🎓 Author / Credits
Built as an end-to-end Machine Learning college mini-project.
