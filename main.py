import streamlit as st
import whisper
import tempfile
import os
import torch
from transformers import BartTokenizer, BartForConditionalGeneration

# ---------------- UI ----------------
st.set_page_config(page_title="AI Meeting Assistant", layout="centered")

st.title("🎤 AI Meeting Assistant")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("tiny")

    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

    return whisper_model, tokenizer, model

whisper_model, tokenizer, summarizer_model = load_models()

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload Audio", type=["mp3", "wav", "mp4"])

if uploaded_file:

    st.audio(uploaded_file)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        audio_path = tmp.name

    # ---------------- TRANSCRIBE ----------------
    st.subheader("🎤 Transcribing...")

    result = whisper_model.transcribe(audio_path)
    transcript = result["text"]

    st.success("Done!")

    st.subheader("📄 Transcript")
    st.write(transcript)

    # ---------------- SUMMARY (FIXED METHOD) ----------------
    st.subheader("🧠 Summary")

    inputs = tokenizer(
        "summarize: " + transcript,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    summary_ids = summarizer_model.generate(
        inputs["input_ids"],
        max_length=150,
        min_length=40,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    st.write(summary)

    # ---------------- ACTION ITEMS ----------------
    st.subheader("📌 Action Items")

    keywords = ["will", "need", "should", "must", "task", "action", "assign"]

    sentences = transcript.split(".")

    actions = [
        s.strip() for s in sentences
        if any(k in s.lower() for k in keywords)
    ]

    if actions:
        for i, a in enumerate(actions, 1):
            st.write(f"{i}. {a}")
    else:
        st.write("No clear action items found.")

    os.remove(audio_path)