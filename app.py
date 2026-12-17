import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
nltk.download("stopwords")

model = joblib.load('Spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
st.set_page_config(page_title="SPAM DETECTION APP")
st.title("SPAM DETECTION APP ")
st.write("Enter your message to predict if it's a spam message or a normal message")

tab = st.container(border=True)

with tab: 
    st.write("Enter a message to predict if it's SPAM or NOT SPAM")

    text = st.text_area("Enter your sentence for prediction", "Congratulations!! you just won 500k, call 991 to claim your prize now")

    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))
    stop_words.discard("not")

    def clean_message(new_message):
        new_message = re.sub("[^a-zA-Z]", " ", new_message)
        new_message = new_message.lower().split()
        new_message = [ps.stem(word) for word in new_message if word not in stop_words]
        new_message = " ".join(new_message)

        return new_message

    cleaned_text = clean_message(text)
    vectorized_text = vectorizer.transform([cleaned_text])

    if st.button("Check message"):
        prediction = model.predict(vectorized_text)[0]
        probability = model.predict_proba(vectorized_text)[0][1]

        if not text.strip():
            st.warning("Please type a message first")
        else:
            with st.spinner('Evaluating message...'):
                # result = model()(text)
                if prediction == 1:
                    st.success(f'Spam (Confidence Score: {probability:.0%})')
                elif prediction == 0:
                    st.success(f'Not Spam (Confidence Score: {1 - probability:.0%})')
                else:
                    print("Error Predicting text")
                
                
