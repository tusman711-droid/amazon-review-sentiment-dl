import os
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# Load trained model
model_path = "my_model"

model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
model.eval()

# Title
st.title("🧠 Amazon Review Sentiment Analysis")
st.write("Enter a product review and get sentiment prediction using BERT")

# Input box
review = st.text_area("✍️ Enter your review:")

# Predict button
if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter some text")
    else:
        inputs = tokenizer(review, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)
        prediction = torch.argmax(probs, dim=1).item()

        confidence = probs[0][prediction].item()

        # Output
        if prediction == 1:
            st.success(f"✅ Positive Sentiment (Confidence: {confidence:.2f})")
        else:
            st.error(f"❌ Negative Sentiment (Confidence: {confidence:.2f})")

        # Show probabilities
        st.subheader("Prediction Details")
        st.write(f"Positive: {probs[0][1]:.2f}")
        st.write(f"Negative: {probs[0][0]:.2f}")