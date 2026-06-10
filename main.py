import streamlit as st
from faster_whisper import WhisperModel
from transformers import BartTokenizer, BartForConditionalGeneration
import tempfile
import os

# ---------------- UI ----------------
st.set_page_config(page_title="AI Meeting Assistant", layout="centered")

st.title("🎤 AI Meeting Assistant")
st.write("Upload an audio file and get transcript, summary, and action items.")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    # Faster Whisper (Cloud safe)
    whisper_model = WhisperModel("base", compute_type="int8")

    # Summarization model
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    summarizer_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

    return whisper_model, tokenizer, summarizer_model

whisper_model, tokenizer, summarizer_model = load_models()

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload Audio File", type=["mp3", "wav", "mp4"])

if uploaded_file:

    st.audio(uploaded_file)

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        audio_path = tmp.name

    # ---------------- TRANSCRIPTION ----------------
    st.subheader("🎤 Transcribing...")

    segments, info = whisper_model.transcribe(audio_path)

    transcript = ""
    for segment in segments:
        transcript += segment.text + " "

    st.success("Transcription Completed!")

    st.subheader("📄 Transcript")
    st.write(transcript)

    # ---------------- SUMMARY ----------------
    st.subheader("🧠 Summary")

    inputs = tokenizer(
        "summarize: " + transcript,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    summary_ids = summarizer_model.generate(
        inputs["input_ids"],
        max_length=150,
        min_length=40,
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

    # ---------------- CLEANUP ----------------
    os.remove(audio_path)
