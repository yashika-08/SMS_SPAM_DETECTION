import streamlit as st
import joblib

#Load Model + vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("📩 SMS Spam Detector")

# Input box
user_input = st.text_input("Enter a message:")

# Add a "Check" button
if st.button("Check"):
    if user_input:
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]

        if prediction == "ham" or prediction == 0:
            st.success("✅ The message is legitimate")
        else:
            st.error("🚨 The message is Spam")
    else:
        st.warning("⚠️ Please enter a message before checking.")
        
""" To run the streamlit app run the command: python -m streamlit run app.py """
"""The streamlit app is deployed at: https://spamsense.streamlit.app/"""



    
