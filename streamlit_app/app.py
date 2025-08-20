from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from wordcloud import WordCloud

FASTAPI_URL = "http://127.0.0.1:8000/text/preprocess"


st.set_page_config(page_title="Text Analytics", layout="wide")
st.title("📄 NLP Text Preprocessing & Analytics (FastAPI + Streamlit)")


uploaded_file = st.file_uploader(
    "Upload a PDF, DOCX, or XML file", type=["pdf", "docx", "xml"]
)


if uploaded_file:
    with st.spinner("⏳ Sending file to FastAPI for processing..."):
        files = {"file": (uploaded_file.name, uploaded_file.read())}
        try:
            response = requests.post(FASTAPI_URL, files=files)
            response.raise_for_status()
            result = response.json()
        except requests.exceptions.RequestException as e:
            st.error(f"❌ FastAPI Error: {e}")
            st.stop()

    st.success("✅ File processed successfully!")

    # Display metadata
    st.subheader("📋 File Metadata")
    st.json(
        {
            "File Name": result["filename"],
            "Type": result["file_type"],
            "Size (MB)": result["file_size_mb"],
            "Total Chunks": result["total_chunks"],
            "Time Taken (s)": result["processing_time_seconds"],
        }
    )

    # Combine all cleaned text
    cleaned_text = " ".join([chunk["cleaned_text"] for chunk in result["chunks"]])

    # Text Length
    st.metric("📃 Cleaned Text Length", len(cleaned_text))

    # Word Cloud
    st.subheader("☁️ Word Cloud")
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(
        cleaned_text
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    # Frequency Plot of Top Words
    st.subheader("📊 Top Word Frequencies")
    words = cleaned_text.split()
    word_counts = Counter(words)
    top_words = word_counts.most_common(20)
    df_top_words = pd.DataFrame(top_words, columns=["Word", "Frequency"])
    st.bar_chart(df_top_words.set_index("Word"))

    # NER Tags
    st.subheader("🔖 Named Entities")
    all_ents = []
    for chunk in result["chunks"]:
        ents = chunk["entities"]
        for ent in ents:
            all_ents.append((ent["text"], ent["label"]))
    if all_ents:
        df_ents = pd.DataFrame(all_ents, columns=["Entity", "Label"])
        st.dataframe(df_ents.drop_duplicates().reset_index(drop=True))
    else:
        st.write("No named entities found.")

    # POS Distribution
    st.subheader("🧠 POS Tag Distribution")
    all_pos = []
    for chunk in result["chunks"]:
        for token in chunk["tokens"]:
            all_pos.append(token["pos"])
    pos_counts = Counter(all_pos)
    df_pos = pd.DataFrame(pos_counts.items(), columns=["POS", "Count"])
    st.bar_chart(df_pos.set_index("POS"))
