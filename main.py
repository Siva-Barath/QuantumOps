import streamlit as st
import google.generativeai as genai
import os
from dotenv import load_dotenv
import torch
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_dataset
import soundfile as sf
import io
import fitz  # PyMuPDF
from pydub import AudioSegment
import re
import json
import time

# --- Part 1: Core Application Functions (Backend is UNCHANGED) ---

# --- Load API Key & Configure Models ---
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

@st.cache_resource
def load_models():
    """Loads and caches all necessary AI models and datasets for TTS."""
    processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
    model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
    vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
    embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
    return processor, model, vocoder, embeddings_dataset

@st.cache_data
def rewrite_text_with_llm(_text_to_rewrite, tone):
    """Rewrites text using the Gemini API based on a selected tone."""
    if not _text_to_rewrite or not GOOGLE_API_KEY: return _text_to_rewrite
    tone_prompts = {
        "Inspiring": "Rewrite the following text in an inspiring, motivational tone...",
        "Suspenseful": "Rewrite the following text in a suspenseful, tense tone...",
        "Professional": "Rewrite the following text in a clear, confident, and professional tone...",
        "Poetic": "Rewrite the following text in a poetic, lyrical tone...",
        "Dramatic": "Rewrite the following text in a dramatic, emotionally charged tone...",
        "Calm": "Rewrite the following text in a calm, soothing tone..."
    }
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        prompt = f"{tone_prompts.get(tone, 'Rewrite the text in a neutral tone.')}\n\nORIGINAL TEXT: \"{_text_to_rewrite}\""
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"🔴 Gemini API Error (Rewrite): {e}")
        return _text_to_rewrite

@st.cache_data
def generate_quiz_with_llm(_text_for_quiz):
    """Generates a 5-question multiple-choice quiz from text using the Gemini API."""
    if not _text_for_quiz or not GOOGLE_API_KEY: return None
    prompt = f"""
    Based on the following text, generate a 5-question multiple-choice quiz.
    Return the quiz as a valid JSON list of objects. Each object must have three keys: "question", "options" (a list of 4 strings), and "answer" (the correct option string from the "options" list).
    TEXT: "{_text_for_quiz}"
    """
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = model.generate_content(prompt)
        json_response_text = response.text.strip().replace("```json", "").replace("```", "")
        return json.loads(json_response_text)
    except Exception as e:
        print(f"Quiz Generation Error: {e}")
        return None

@st.cache_data
def translate_text_with_llm(_text_to_translate, _target_language):
    """Translates text using the Gemini API with a robust prompt."""
    if not _text_to_translate or not GOOGLE_API_KEY: return "Translation failed."
    prompt = f"""
    You are an expert multilingual translator. Your sole task is to translate the user's text into the specified target language accurately and fluently. 
    Do not add any extra words, explanations, or notes. Your entire output should be ONLY the translated text.
    Target Language: {_target_language}
    Text to Translate:
    \"\"\"{_text_to_translate}\"\"\"
    """
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"🔴 Gemini API Error (Translate): {e}")
        return "Translation failed."

def convert_chunk_to_speech(_text_chunk, speaker_id, processor, model, vocoder, embeddings_dataset):
    if not _text_chunk: return None
    try:
        inputs = processor(text=_text_chunk, return_tensors="pt")
        if inputs["input_ids"].shape[1] > 600:
            st.warning(f"Skipping a text segment because it's too long for the TTS model.")
            return None
        speaker_embeddings = torch.tensor(embeddings_dataset[speaker_id]["xvector"]).unsqueeze(0)
        spectrogram = model.generate_speech(inputs["input_ids"], speaker_embeddings=speaker_embeddings)
        with torch.no_grad():
            speech = vocoder(spectrogram)
        return speech.numpy()
    except Exception as e:
        st.error(f"🔴 TTS Error on chunk: {e}")
        return None

def chunk_text(text, max_chars=450):
    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current_chunk = [], ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_chars:
            current_chunk += sentence + " "
        else:
            chunks.append(current_chunk.strip()); current_chunk = sentence + " "
    if current_chunk: chunks.append(current_chunk.strip())
    return chunks

def initialize_quiz_state(quiz_data):
    st.session_state.quiz_questions = quiz_data
    if quiz_data:
        st.session_state.current_question_index = 0
        st.session_state.score = 0
        st.session_state.quiz_finished = False
        st.session_state.user_answers = [None] * len(quiz_data)

def restart_quiz():
    if 'quiz_questions' in st.session_state and st.session_state.quiz_questions:
        initialize_quiz_state(st.session_state.quiz_questions)

# --- Part 2: NEW Professional User Interface (Frontend) ---

def load_css():
    """Loads custom CSS for a professional, beautiful UI."""
    st.markdown("""
    <style>
        /* --- Base & Background --- */
        .stApp {
            background-color: #0E1117;
            color: #EAECEF;
        }

        /* --- Headers & Titles --- */
        h1 {
            color: #FFFFFF;
            font-weight: bold;
        }
        h2 {
            color: #EAECEF;
            font-weight: 600;
        }
        h3 { 
            color: #D5D8DC; 
            font-weight: 500;
        }

        /* --- Main Button --- */
        .stButton > button {
            background-color: #5C6BC0; /* A pleasant, primary blue */
            color: white;
            font-weight: bold;
            border: none;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            transition: all 0.3s ease;
        }
        .stButton > button:hover {
            background-color: #7986CB; /* Lighter on hover */
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(92, 107, 192, 0.3);
        }
        
        /* --- Tab Styling --- */
        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
            border-bottom: 2px solid #2E3440; /* Underline for the tab bar */
        }
        .stTabs [data-baseweb="tab"] {
            background-color: transparent;
            border: none;
            border-bottom: 2px solid transparent; /* Hidden underline for inactive tabs */
            transition: all 0.2s;
            padding: 10px 4px; /* Reduced side padding */
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #2E3440;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #5C6BC0;
            font-weight: bold;
            border-bottom: 2px solid #5C6BC0; /* Visible underline for active tab */
        }
        
    </style>
    """, unsafe_allow_html=True)

st.set_page_config(page_title="EchoVerse", page_icon="✨", layout="wide")
load_css()

# --- Initialize session state ---
if 'history' not in st.session_state: st.session_state.history = []
if 'quiz_questions' not in st.session_state: st.session_state.quiz_questions = None
if 'translated_text' not in st.session_state: st.session_state.translated_text = None

# --- Load Models ---
with st.spinner("Warming up the studio... Please wait."):
    processor, model, vocoder, embeddings_dataset = load_models()

# --- Main App Title ---
st.title("✨ EchoVerse")
st.markdown("Your AI-powered audiobook studio with quizzes and translation.")
st.markdown("---")

# --- Two-Column Layout ---
col1, col2 = st.columns([0.4, 0.6])

# === LEFT COLUMN: CONTROLS ===
with col1:
    with st.container(border=True):
        st.header("1. Provide Your Text")
        input_text = ""
        tab1, tab2 = st.tabs(["Paste Text", "Upload File"])
        with tab1:
            pasted_text = st.text_area("Paste your content here:", height=210, label_visibility="collapsed")
            if pasted_text: input_text = pasted_text
        with tab2:
            uploaded_file = st.file_uploader("Upload a .txt or .pdf file", type=['txt', 'pdf'], label_visibility="collapsed")
            if uploaded_file:
                try:
                    if uploaded_file.type == "application/pdf":
                        with fitz.open(stream=uploaded_file.getvalue(), filetype="pdf") as doc:
                            input_text = "".join(page.get_text() for page in doc)
                    else:
                        input_text = uploaded_file.getvalue().decode("utf-8")
                except Exception as e: st.error(f"Error reading file: {e}")
    
    with st.container(border=True):
        st.header("2. Customize & Generate")
        voice_options = {"Lisa": 7306, "Michael": 2271, "Allison": 1131}
        selected_voice_name = st.selectbox("Select a Voice:", list(voice_options.keys()))
        selected_tone = st.selectbox("Select a Tone:", ("Suspenseful", "Inspiring", "Professional", "Poetic", "Dramatic", "Calm"))
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Create My Audiobook", type="primary", use_container_width=True, disabled=(not input_text)):
            st.session_state.quiz_questions, st.session_state.translated_text = None, None
            
            with st.spinner(f"Generating with {selected_voice_name}'s voice..."):
                rewritten_text = rewrite_text_with_llm(input_text, selected_tone)
                text_chunks = chunk_text(rewritten_text)
                audio_segments = []
                voice_id_to_use = voice_options[selected_voice_name]
                for chunk in text_chunks:
                    speech_np = convert_chunk_to_speech(chunk, voice_id_to_use, processor, model, vocoder, embeddings_dataset)
                    if speech_np is not None:
                        buffer = io.BytesIO(); sf.write(buffer, speech_np, samplerate=16000, format='WAV'); buffer.seek(0)
                        audio_segments.append(AudioSegment.from_wav(buffer))
                
                if audio_segments:
                    final_audio = sum(audio_segments); final_buffer = io.BytesIO()
                    final_audio.export(final_buffer, format="wav")
                    
                    quiz_data = generate_quiz_with_llm(rewritten_text)
                    initialize_quiz_state(quiz_data)

                    entry = {"id": len(st.session_state.history) + 1, "original_text": input_text, "rewritten_text": rewritten_text, "tone": selected_tone, "voice_name": selected_voice_name, "audio_data": final_buffer.getvalue()}
                    st.session_state.history.insert(0, entry)
                    st.rerun()
                else:
                    st.error("Could not generate audio. Please check the input text and try again.")

# === RIGHT COLUMN: OUTPUT ===
with col2:
    if not st.session_state.history:
        st.info("Your generated audiobook and other features will appear here once you create one.")
    else:
        latest = st.session_state.history[0]
        
        with st.container(border=True):
            st.header("🎧 Your Latest Audiobook")
            st.subheader(f"🗣️ Voice: {latest['voice_name']} | 🎭 Tone: {latest['tone']}")
            st.audio(latest['audio_data'], format="audio/wav")
            st.download_button(label="📥 Download WAV File", data=latest['audio_data'], file_name=f"EchoVerse_{latest['voice_name']}.wav", mime="audio/wav", use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Text Comparison")
            tab1, tab2 = st.tabs(["Rewritten Text", "Original Text"])
            with tab1: st.text_area("", latest['rewritten_text'], height=150, disabled=True, label_visibility="collapsed")
            with tab2: st.text_area("", latest['original_text'], height=150, disabled=True, label_visibility="collapsed")
        
        with st.container(border=True):
            st.header("🧠 Test Your Knowledge")
            if st.session_state.get('quiz_questions') and isinstance(st.session_state.quiz_questions, list):
                q_index = st.session_state.current_question_index
                total_questions = len(st.session_state.quiz_questions)
                if st.session_state.get('quiz_finished', False):
                    st.success(f"**Quiz Complete!** Your final score is: **{st.session_state.score}/{total_questions}**")
                    if st.session_state.score == total_questions: st.balloons()
                    if st.button("Restart Quiz"): restart_quiz(); st.rerun()
                else:
                    question_data = st.session_state.quiz_questions[q_index]
                    st.subheader(f"Question {q_index + 1}/{total_questions}")
                    st.write(f"**{question_data['question']}**")
                    user_choice = st.radio("Choose your answer:", question_data["options"], key=f"q_{q_index}", label_visibility="collapsed")
                    if st.button("Submit Answer", key=f"submit_{q_index}", use_container_width=True):
                        correct_answer = question_data["answer"]
                        if user_choice == correct_answer:
                            st.session_state.score += 1; st.success("Correct!", icon="✅")
                        else: st.error(f"Oops! The correct answer was: '{correct_answer}'", icon="❌")
                        if q_index + 1 < total_questions:
                            st.session_state.current_question_index += 1
                        else: st.session_state.quiz_finished = True
                        time.sleep(1.5); st.rerun()
            else:
                st.warning("A quiz could not be generated for this text.", icon="⚠️")

        with st.container(border=True):
            st.header("🌐 Translate Narration")
            col_lang, col_button = st.columns([0.7, 0.3])
            with col_lang:
                target_language = st.selectbox("Select language:", ("Tamil", "Hindi", "Spanish", "Japanese"), label_visibility="collapsed")
            with col_button:
                if st.button("Translate", use_container_width=True):
                    with st.spinner(f"Translating..."):
                        translated_result = translate_text_with_llm(latest['rewritten_text'], target_language)
                        st.session_state.translated_text = translated_result
                        st.session_state.translated_language = target_language
                        st.rerun()

            if st.session_state.get('translated_text'):
                st.text_area("Translated Text", st.session_state.translated_text, height=150, disabled=True, label_visibility="collapsed")

# --- History Section ---
if len(st.session_state.history) > 1:
    st.markdown("---")
    st.header("Narration History")
    for item in st.session_state.history[1:]:
        with st.expander(f"Version #{item['id']} - Voice: {item['voice_name']}, Tone: {item['tone']}"):
            st.audio(item['audio_data'], format="audio/wav")