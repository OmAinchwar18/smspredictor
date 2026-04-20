import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os
st.write("Files in directory:", os.listdir())

# Ensure stopwords are downloaded.
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Load the vectorizer and model.
try:
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
except FileNotFoundError:
    st.error("Model or Vectorizer file not found. Please ensure they are in the correct directory.")
    st.stop()

# Initialize PorterStemmer
ps = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stopwords.words('english')]
    return " ".join(words)

# Streamlit App
st.set_page_config(page_title="SMS Spam Detection System", page_icon="📧", layout="wide")

# Sidebar
st.sidebar.title("📧 SMS Spam Detection System")
st.sidebar.markdown("""
### Project Information
This is an end-to-end Machine Learning project to classify SMS messages as Spam or Ham.
""")

st.sidebar.subheader("Model Metrics (Random Forest)")
st.sidebar.text("""
- Accuracy: ~97%
- Precision: ~99%
- Recall: ~85%
""")

st.sidebar.markdown("---")
st.sidebar.markdown("Built with ❤️ using Streamlit & Scikit-Learn.")

# Main content
st.title("📧 SMS Spam Detection System")
st.markdown("### Detect whether an SMS message is **Spam** or **Ham** (Not Spam)")

input_sms = st.text_area("Enter the SMS message here:", height=150)

if st.button("Predict"):
    if not input_sms.strip():
        st.warning("Please enter a message to predict.")
    else:
        # 1. Preprocess
        transformed_sms = preprocess_text(input_sms)
        
        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms]).toarray()
        
        # 3. Predict
        result = model.predict(vector_input)[0]
        prob = model.predict_proba(vector_input)[0]
        
        # 4. Display
        st.markdown("---")
        if result == 1:
            st.error("### ⚠️ This is SPAM")
            st.warning(f"Confidence: {prob[1]*100:.2f}%")
        else:
            st.success("### ✅ This is HAM (Not Spam)")
            st.info(f"Confidence: {prob[0]*100:.2f}%")
