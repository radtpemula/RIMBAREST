import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import io
import tempfile
import os
from audio_recorder_streamlit import audio_recorder # Modul baru untuk rekam suara

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="RIMBAREST - Deteksi Gergaji Liar",
    page_icon="🌲",
    layout="centered"
)

# --- FUNGSI MEMUAT MODEL ---
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('model_ds_cnn_rimbarest_v2_final.h5')
    return model

model = load_model()

# --- FUNGSI PEMROSESAN AUDIO KE SPEKTROGRAM V2 ---
def proses_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=22050)
    y = librosa.util.normalize(y)
    
    target_samples = 5 * sr
    y_fixed = librosa.util.fix_length(y, size=target_samples)
    
    S = librosa.feature.melspectrogram(y=y_fixed, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    ax.set_frame_on(False)
    
    librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    
    img = tf.keras.utils.load_img(buf, target_size=(128, 128))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) 
    
    return img_array, img

# --- FUNGSI PREDIKSI & TAMPILKAN HASIL ---
# Fungsi ini dibuat agar bisa dipakai berulang oleh Tab Unggah maupun Tab Rekam
def jalankan_prediksi(audio_bytes):
    with st.spinner('Memproses sinyal audio dan spektrogram...'):
        try:
            # Simpan data byte ke file sementara
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_file_path = tmp_file.name

            # Proses V2
            img_array, img_visual = proses_audio(tmp_file_path)
            os.remove(tmp_file_path)

            # Prediksi AI
            prediksi = model.predict(img_array, verbose=0)[0][0]
            
            # Tampilkan Hasil
            st.divider()
            st.subheader("Hasil Analisis AI:")
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.image(img_visual, caption="Pola Mel-Spectrogram", use_container_width=True)
            
            with col2:
                st.write(f"**Skor Probabilitas Gergaji:** {prediksi:.2%}")
                
                if prediksi > 0.5:
                    st.error("🚨 **PERINGATAN: TERDETEKSI GERGAJI MESIN!**")
                    st.write("Sistem menyimpulkan adanya aktivitas penebangan liar dalam rekaman ini. Data siap diteruskan via LoRa.")
                else:
                    st.success("✅ **KONDISI AMAN**")
                    st.write("Sistem mendeteksi ini sebagai suara alam atau lingkungan normal.")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses audio: {e}")

# --- TAMPILAN ANTARMUKA WEB ---
st.title("🌲 RIMBAREST AI")
st.subheader("Sistem Deteksi Suara Gergaji Mesin Ilegal")
st.write("Silakan pilih metode input audio di bawah ini untuk memulai pengujian.")

# Membuat 2 Tab untuk opsi input
tab1, tab2 = st.tabs(["📁 Unggah File Audio", "🎤 Rekam Suara Langsung"])

# -- TAB 1: UNGGAH FILE --
with tab1:
    st.info("Gunakan fitur ini untuk menguji file .wav dari dataset Anda.")
    uploaded_file = st.file_uploader("Pilih file audio (.wav)", type=['wav'], key="uploader")
    
    if uploaded_file is not None:
        audio_bytes_upload = uploaded_file.getvalue()
        st.audio(audio_bytes_upload, format='audio/wav')
        
        if st.button("🔍 Analisis File Unggahan", use_container_width=True):
            jalankan_prediksi(audio_bytes_upload)

# -- TAB 2: REKAM SUARA --
with tab2:
    st.info("Klik ikon mikrofon untuk merekam. Bicaralah atau putar suara gergaji di dekat laptop (Maksimal ~5 detik).")
    
    # Widget perekam suara
    audio_bytes_record = audio_recorder(
        text="Klik untuk merekam",
        recording_color="#e81c4f",
        neutral_color="#6aa36f",
        icon_name="microphone",
        icon_size="2x"
    )
    
    if audio_bytes_record:
        st.success("Suara berhasil direkam!")
        st.audio(audio_bytes_record, format='audio/wav')
        
        if st.button("🔍 Analisis Hasil Rekaman", use_container_width=True):
            jalankan_prediksi(audio_bytes_record)