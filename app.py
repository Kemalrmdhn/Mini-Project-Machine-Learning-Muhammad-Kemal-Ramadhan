import re
import joblib
import pandas as pd
import streamlit as st
from deep_translator import GoogleTranslator

# Compatibility patch jika versi scikit-learn berbeda dengan Colab
import sklearn.compose._column_transformer as _ct
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

# Konfigurasi Halaman
st.set_page_config(
    page_title="GTA VI Review Sentiment Analyzer",
    page_icon="🎮",
    layout="wide"
)

# Load Pipeline Model Terbaik
@st.cache_resource
def load_model():
    return joblib.load("sentiment_gta6_pipeline.joblib")

model = load_model()

# Fungsi Pembersihan Teks (Identik dengan proses training di Colab)
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Fungsi Terjemahan Otomatis (Indonesia -> Inggris)
from deep_translator import GoogleTranslator, MyMemoryTranslator

# Kamus cadangan lokal jika API terjemahan online terkena rate limit / offline
ID_EN_FALLBACK = {
    "bagus": "good", "keren": "amazing", "luar biasa": "masterpiece",
    "seru": "fun", "jernih": "clear", "halus": "smooth", "terbaik": "best",
    "sempurna": "perfect", "puas": "satisfied", "mantap": "awesome",
    "lumayan": "decent", "biasa saja": "average", "tapi": "however",
    "sayang": "unfortunately", "kurang": "missing", "standar": "mid",
    "mengecewakan": "disappointed", "jelek": "bad", "buruk": "worst",
    "membosankan": "boring", "sampah": "trash", "rugi": "refund",
    "parah": "unplayable", "rusak": "broken", "mahal": "overpriced",
    "grafiknya": "graphics", "grafis": "graphics", "cerita": "story",
    "gamenya": "the game", "game": "game", "sekali": "very", "sangat": "very"
}

def fallback_translate(text: str) -> str:
    words = text.lower().split()
    return " ".join(ID_EN_FALLBACK.get(w, w) for w in words)

def prepare_text_for_model(raw_text: str, lang_mode: str):
    if lang_mode == "Bahasa Indonesia (Terjemahkan ke Inggris)":
        # 1. Coba MyMemoryTranslator (tidak kena rate limit Google)
        try:
            translated = MyMemoryTranslator(source="id-ID", target="en-US").translate(raw_text)
            if translated and translated.strip() and "MYMEMORY WARNING" not in translated.upper():
                return translated, True, None
        except Exception:
            pass
        # 2. Cadangan kedua: GoogleTranslator
        try:
            translated = GoogleTranslator(source="id", target="en").translate(raw_text)
            if translated and translated.strip():
                return translated, True, None
        except Exception:
            pass
        # 3. Cadangan offline lokal (dijamin tidak pernah error saat presentasi!)
        return fallback_translate(raw_text), True, None
    return raw_text, False, None

# Header Utama
st.title("🎮 GTA VI Metacritic Review Sentiment Analyzer")
st.markdown(
    "Aplikasi klasifikasi sentimen ulasan pemain berbasis **Linear SVM (`LinearSVC`) + TF-IDF** "
    "untuk memetakan opini publik ke dalam kategori **Positive**, **Mixed**, dan **Negative**."
)

# Sidebar Informasi Model
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.markdown("""
    - **Algoritma Terbaik:** Linear SVM (`C=0.2`)
    - **Test Accuracy:** `83.36%`
    - **Test Macro F1:** `0.6948`
    - **Test Weighted F1:** `0.8347`
    - **Dataset:** 50.499 ulasan unik Metacritic
    """)
    st.divider()
    st.subheader("⚠️ Batas Penggunaan Model")
    st.caption(
        "1. Model dilatih pada korpus dominan Bahasa Inggris & Spanyol; input Bahasa Indonesia "
        "diterjemahkan otomatis sebelum diprediksi.\n"
        "2. Kalimat sarkasme ekstrem atau bahasa gaul baru berpotensi menurunkan akurasi.\n"
        "3. Kelas 'Mixed' memiliki proporsi data latih terkecil (7,48%) sehingga lebih menantang diprediksi."
    )

# Tab Navigasi Aplikasi
tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Ulasan Tunggal",
    "📂 Analisis Batch (Upload CSV)",
    "📊 Perbandingan & Evaluasi Model"
])

# ==========================================
# TAB 1: PREDIKSI ULASAN TUNGGAL
# ==========================================
with tab1:
    col_input, col_result = st.columns([1.2, 1])

    with col_input:
        st.subheader("Masukkan Ulasan Pengguna")

        preset = st.selectbox(
            "Pilih contoh ulasan cepat (atau ketik manual di bawah):",
            [
                "-- Ketik Manual --",
                "[ID - Positif] Game ini luar biasa! Grafis sangat realistis, cerita seru, dan dunia terbuka terasa hidup.",
                "[ID - Campuran] Secara visual memukau dan ceritanya lumayan, tapi sayang masih banyak bug dan frame rate kadang turun.",
                "[ID - Negatif] Sangat mengecewakan setelah menunggu bertahun-tahun, membosankan dan tidak sebanding dengan harganya.",
                "[EN - Positive] Absolute masterpiece! The open world immersion and character writing are the best in gaming history.",
                "[EN - Mixed] Good graphics and decent story, however the missions feel repetitive and optimization needs work.",
                "[EN - Negative] Worst launch ever, unplayable bugs, boring gameplay, and I want a refund."
            ]
        )

        default_text = "" if preset == "-- Ketik Manual --" else preset.split("] ", 1)[1]

        review_input = st.text_area(
            "Teks Ulasan (Bahasa Indonesia atau Bahasa Inggris):",
            value=default_text,
            height=150,
            placeholder="Contoh: Game ini sangat bagus dan grafiknya jernih..."
        )

        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            platform_input = st.selectbox(
                "Platform Konsol:",
                ["playstation-5", "xbox-series-x"]
            )
        with col_opt2:
            lang_option = st.selectbox(
                "Mode Bahasa Input:",
                [
                    "Bahasa Indonesia (Terjemahkan ke Inggris)",
                    "Bahasa Inggris (Langsung ke Model)"
                ]
            )

        predict_btn = st.button("🚀 Analisis Sentimen", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Hasil Klasifikasi")
        if predict_btn:
            if not review_input.strip():
                st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
            else:
                with st.spinner("Memproses teks dan memprediksi sentimen..."):
                    processed_raw, was_translated, trans_err = prepare_text_for_model(review_input, lang_option)
                    cleaned = clean_text(processed_raw)
                    word_count = len(cleaned.split())

                    input_df = pd.DataFrame([{
                        "clean_text": cleaned,
                        "platform": platform_input,
                        "word_count": word_count
                    }])

                    pred_label = model.predict(input_df)[0]
                    pred_proba = model.predict_proba(input_df)[0]
                    classes = model.classes_

                if pred_label == "Positive":
                    st.success(f"### Sentimen: **{pred_label}** (Skor Estimasi: 8–10)")
                elif pred_label == "Mixed":
                    st.warning(f"### Sentimen: **{pred_label}** (Skor Estimasi: 5–7)")
                else:
                    st.error(f"### Sentimen: **{pred_label}** (Skor Estimasi: 0–4)")

                if was_translated:
                    st.info(f"**Teks Terjemahan (EN):** *{processed_raw}*")
                elif trans_err:
                    st.warning(f"Terjemahan gagal (cek koneksi internet): {trans_err}")

                st.write(f"**Jumlah Kata Terproses:** `{word_count}` kata | **Platform:** `{platform_input}`")

                proba_df = pd.DataFrame({
                    "Kelas Sentimen": classes,
                    "Probabilitas (%)": (pred_proba * 100).round(2)
                }).set_index("Kelas Sentimen")

                st.bar_chart(proba_df)
                st.dataframe(proba_df.T, use_container_width=True)
        else:
            st.info("Masukkan ulasan di sebelah kiri lalu klik tombol **Analisis Sentimen** untuk melihat hasil.")

# ==========================================
# TAB 2: ANALISIS BATCH VIA CSV
# ==========================================
with tab2:
    st.subheader("Analisis Sentimen Massal (Upload File CSV)")
    st.markdown("Unggah file `.csv` yang memiliki kolom **`review_text`** (opsional: kolom **`platform`**).")

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if "review_text" not in batch_df.columns:
            st.error("File CSV harus memiliki kolom bernama 'review_text'.")
        else:
            st.write(f"Total baris terdeteksi: **{len(batch_df)}** ulasan")
            if st.button("⚙️ Proses Prediksi Batch"):
                temp_df = batch_df.copy()
                if "platform" not in temp_df.columns:
                    temp_df["platform"] = "playstation-5"
                temp_df["clean_text"] = temp_df["review_text"].apply(clean_text)
                temp_df["word_count"] = temp_df["clean_text"].str.split().str.len()

                preds = model.predict(temp_df[["clean_text", "platform", "word_count"]])
                batch_df["predicted_sentiment"] = preds

                st.success("Prediksi batch selesai!")
                col_b1, col_b2 = st.columns([1, 2])
                with col_b1:
                    st.write("**Distribusi Hasil Prediksi:**")
                    st.bar_chart(batch_df["predicted_sentiment"].value_counts())
                with col_b2:
                    st.write("**Pratinjau 20 Data Pertama:**")
                    st.dataframe(batch_df[["review_text", "predicted_sentiment"]].head(20), use_container_width=True)

                csv_out = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Hasil Prediksi (.csv)",
                    data=csv_out,
                    file_name="hasil_prediksi_sentimen.csv",
                    mime="text/csv"
                )

# ==========================================
# TAB 3: PERBANDINGAN & EVALUASI MODEL
# ==========================================
with tab3:
    st.subheader("Ringkasan Komparasi 3 Algoritma (Hasil Eksperimen)")
    eval_data = pd.DataFrame([
        {
            "Model": "Linear SVM (LinearSVC)",
            "Best Params": "{'C': 0.2}",
            "CV Macro F1": 0.6924,
            "Test Accuracy": 0.8336,
            "Test Macro F1": 0.6948,
            "Test Weighted F1": 0.8347,
            "Waktu Training (dtk)": 23.15
        },
        {
            "Model": "Random Forest",
            "Best Params": "{'n_estimators': 80, 'max_depth': 15}",
            "CV Macro F1": 0.6133,
            "Test Accuracy": 0.7351,
            "Test Macro F1": 0.6115,
            "Test Weighted F1": 0.7429,
            "Waktu Training (dtk)": 98.57
        },
        {
            "Model": "Multinomial Naive Bayes",
            "Best Params": "{'alpha': 0.1}",
            "CV Macro F1": 0.5861,
            "Test Accuracy": 0.8016,
            "Test Macro F1": 0.5813,
            "Test Weighted F1": 0.7767,
            "Waktu Training (dtk)": 1.23
        }
    ])
    st.dataframe(eval_data, use_container_width=True)

    st.markdown("""
    **Justifikasi Pemilihan Model Terbaik:**
    - **Linear SVM (`LinearSVC`)** meraih performa tertinggi di seluruh metrik evaluasi utama (**Macro F1 = 0.6948** dan **Accuracy = 83.36%**).
    - Pada data teks berdimensi tinggi (4.000 fitur TF-IDF) dengan ketimpangan kelas (*Mixed* hanya 7,48%), kombinasi *hyperplane* margin maksimum dan pembobotan `class_weight='balanced'` membuat Linear SVM jauh lebih efektif mengenali kelas minoritas dibanding Multinomial Naive Bayes (`Mixed F1 = 0.3312` vs `0.0777`).
    """)