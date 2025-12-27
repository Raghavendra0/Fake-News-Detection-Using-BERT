import sys
import os

# Add project root to PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
from src.predict import predict

# Page config
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Title
st.markdown(
    "<h1 style='text-align:center;'>📰 Fake News Detection</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Powered by <b>BERT Transformer</b></p>",
    unsafe_allow_html=True
)

st.markdown("---")

# Input text
news_text = st.text_area(
    "Paste a news article below 👇",
    height=220,
    placeholder="Enter the news article text here..."
)

# Button
if st.button("🔍 Analyze News"):
    if len(news_text.strip()) == 0:
        st.warning("Please enter some text before analyzing.")
    else:
        with st.spinner("Analyzing using BERT..."):
            result = predict(news_text)

        st.markdown("---")

        if result == "Fake News":
            st.error("🚨 **Fake News Detected**")
        else:
            st.success("✅ **This appears to be Real News**")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center; font-size:12px;'>"
    "Built by Raghavendra B | NLP Project using BERT</p>",
    unsafe_allow_html=True
)
