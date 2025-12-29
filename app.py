import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- Download NLTK data ---
# This is necessary for the app to run on a new environment
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# --- Page Config (MOVED TO THE TOP) ---
# This MUST be the first Streamlit command
st.set_page_config(page_title="Spam Classifier", page_icon="📧")


# --- Load Models ---
# Use st.cache_resource to load models only once, speeding up the app
@st.cache_resource
def load_models():
    """Loads the saved TF-IDF vectorizer and SVC model from disk."""
    try:
        tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
        model = pickle.load(open('svc_model.pkl', 'rb'))
        return tfidf, model
    except FileNotFoundError:
        st.error("Model files not found. Please run the Jupyter notebook to create them.")
        return None, None
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

tfidf, model = load_models()

# --- Preprocessing Function (Copied from your notebook) ---
# We need the exact same text transformation you used for training.
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()  # Convert to lowercase
    text = nltk.word_tokenize(text)  # Tokenize
    
    y = []
    for i in text:
        if i.isalnum():  # Remove special characters
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))  # Stemming
    
    return " ".join(y)


# --- Streamlit App UI ---
st.title("Email & SMS Spam Classifier 🤖")
st.markdown("Enter a message below to check if it's spam or ham (not spam).")

# Text input box
input_sms = st.text_area("Enter the message:", height=150)

if st.button("Check Message"):
    if not input_sms:
        st.warning("Please enter a message to analyze.")
    elif tfidf is None or model is None:
        st.error("Models are not loaded. Cannot make a prediction.")
    else:
        with st.spinner("Analyzing..."):
            # 1. Preprocess the input text
            transformed_sms = transform_text(input_sms)
            
            # 2. Vectorize the text using the loaded TF-IDF
            # --- THIS IS THE CORRECTED LINE ---
            vector_input = tfidf.transform([transformed_sms]).toarray() 
            
            # 3. Predict using the loaded SVC model
            result = model.predict(vector_input)[0]
            
            # 4. Display the result
            if result == 1:
                st.error("This looks like SPAM 🚨")
            else:
                st.success("This looks like HAM (Not Spam) ✅")