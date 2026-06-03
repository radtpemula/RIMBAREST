import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import io
import tempfile
import os
import soundfile as sf
from audio_recorder_streamlit import audio_recorder

st.set_page_config(
    page_title="RIMBAREST - Deteksi Gergaji Liar",
    page_icon="🌲",
    layout="centered"
)

@st.cache_resource
def load_model():
    # ✅ V3: Gunakan model yang sudah diperbaiki
    model = tf.keras.models.load_model('model_ds_cnn_rimbarest_v3.h5')
    return model

model = load_model()


# =====================================================
# ✅ PERBAIKAN V3: Preprocessing IDENTIK dengan training
# Menggunakan numpy array langsung, BUKAN melalui PNG
# =====================================================
def proses_audio(audio_path):
    """
    Preprocessing V3 - konsisten dengan training.
    Langsung menggunakan numpy array, tanpa melalui matplotlib/PNG.
    """
    SR = 22050
    DURATION = 5
    N_MELS = 128
    FMAX = 8000
    IMG_SIZE = 128

    # 1. Load audio
    y, sr = librosa.load(audio_path, sr=SR)

    # 2. Normalisasi volume
    y = librosa.util.normalize(y)

    # 3. Fix durasi tepat 5 detik
    y = librosa.util.fix_length(y, size=DURATION * SR)

    # 4. Mel-Spectrogram (langsung numpy, TANPA matplotlib)
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, fmax=FMAX)
    S_dB = librosa.power_to_db(S, ref=np.max)

    # 5. Normalisasi ke range 0-1
    S_norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min() + 1e-8)

    # 6. Resize ke 128x128
    S_resized = tf.image.resize(
        S_norm[..., np.newaxis], (IMG_SIZE, IMG_SIZE)
    ).numpy()

    # 7. Stack ke 3 channel (RGB)
    S_rgb = np.concatenate([S_resized, S_resized, S_resized], axis=-1)

    # 8. Expand batch dimension
    img_array = np.expand_dims(S_rgb, axis=0).astype(np.float32)

    # Buat visualisasi spectrogram untuk ditampilkan di UI
    fig_visual, ax_visual = plt.subplots(figsize=(3, 3))
    ax_visual.axes.get_xaxis().set_visible(False)
    ax_visual.axes.get_yaxis().set_visible(False)
    ax_visual.set_frame_on(False)
    librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=SR, fmax=FMAX, ax=ax_visual)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig_visual)
    buf.seek(0)
    img_visual = tf.keras.utils.load_img(buf, target_size=(128, 128))

    return img_array, img_visual


# ✅ Konversi audio rekaman ke WAV bersih
def simpan_audio_rekaman(audio_bytes):
    """Konversi audio rekaman ke WAV yang bersih agar bisa dibaca librosa."""
    with tempfile.NamedTemporaryFile(delete=False, suffix='_raw.wav') as f:
        f.write(audio_bytes)
        raw_path = f.name

    try:
        data, samplerate = sf.read(raw_path)
        clean_path = raw_path.replace('_raw.wav', '_clean.wav')
        sf.write(clean_path, data, samplerate)
        os.remove(raw_path)
        return clean_path
    except Exception:
        return raw_path


def jalankan_prediksi(audio_bytes, sumber="upload"):
    with st.spinner('Menganalisis pola suara...'):
        try:
            if sumber == "rekaman":
                tmp_file_path = simpan_audio_rekaman(audio_bytes)
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_file_path = tmp_file.name

            img_array, img_visual = proses_audio(tmp_file_path)

            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

            prediksi = model.predict(img_array, verbose=0)[0][0]

            st.divider()
            st.subheader("Hasil Analisis AI:")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(img_visual, caption="Pola Mel-Spectrogram", use_container_width=True)

            with col2:
                st.write(f"**Skor Probabilitas Anomali:** {prediksi:.2%}")

                if prediksi > 0.5:
                    st.error("🚨 **PERINGATAN: TERDETEKSI SUARA ANOMALI!**")
                    st.write("Sistem mendeteksi pola frekuensi khas penebangan liar.")
                else:
                    st.success("✅ **KONDISI AMAN**")
                    st.write("Sistem mendeteksi suara alam atau noise lingkungan normal.")

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
            st.info("Pastikan `soundfile` terinstall: `pip install soundfile`")

# --- UI ---
st.title("🌲 RIMBAREST AI")
st.subheader("Sistem Deteksi Suara Anomali Hutan")

tab1, tab2 = st.tabs(["📁 Unggah File Audio", "🎤 Rekam Suara Langsung"])

with tab1:
    st.info("Uji coba dengan file dataset (.wav).")
    uploaded_file = st.file_uploader("Pilih file audio", type=['wav'], key="uploader")

    if uploaded_file is not None:
        audio_bytes_upload = uploaded_file.getvalue()
        st.audio(audio_bytes_upload, format='audio/wav')

        if st.button("🔍 Analisis File", use_container_width=True):
            jalankan_prediksi(audio_bytes_upload, sumber="upload")

with tab2:
    st.info("Rekam langsung ±5 detik, pastikan suara jelas.")

    audio_bytes_record = audio_recorder(
        text="Klik untuk merekam (± 5 Detik)",
        recording_color="#e81c4f",
        neutral_color="#6aa36f",
        icon_name="microphone",
        icon_size="2x"
    )

    if audio_bytes_record:
        st.success("Audio tertangkap!")
        st.audio(audio_bytes_record, format='audio/wav')

        if st.button("🔍 Analisis Rekaman", use_container_width=True):
            jalankan_prediksi(audio_bytes_record, sumber="rekaman")
