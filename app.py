from flask import Flask, request, render_template, url_for, redirect, send_from_directory
import joblib
import os
import numpy as np
import librosa
import pandas as pd
import uuid
import plotly.graph_objs as go
import plotly.io as pio
from scipy.signal import butter, filtfilt

# ----------------- APP -----------------
app = Flask(__name__)

# Create folders if they don't exist
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

# ----------------- LOAD MODEL & FEATURES -----------------
svm_model = joblib.load("svm_pipeline_model (1).joblib")  
train_df = pd.read_csv("features.csv")
feature_columns = train_df.drop(columns=["emotion"]).columns.tolist()

# ----------------- PREPROCESSING -----------------
def trim_and_normalize(path, sr=22050):
    try:
        y, _ = librosa.load(path, sr=sr)
        y, _ = librosa.effects.trim(y, top_db=30)
        y = librosa.util.normalize(y)
        if np.mean(np.abs(y)) < 0.005:
            return None
        return y
    except Exception as e:
        print("Audio error:", e)
        return None

# ----------------- FEATURE EXTRACTION -----------------
def extract_features(y, sr=22050, n_mfcc=13):
    features = {}
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    for i in range(n_mfcc):
        features[f"mfcc_{i+1}_mean"] = mfccs[i].mean()
        features[f"mfcc_{i+1}_std"] = mfccs[i].std()

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = chroma.mean()
    features["chroma_std"] = chroma.std()

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["centroid_mean"] = centroid.mean()
    features["centroid_std"] = centroid.std()

    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr_mean"] = zcr.mean()
    features["zcr_std"] = zcr.std()

    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = rms.mean()
    features["rms_std"] = rms.std()

    return features

# ----------------- EMOTION MAP -----------------
emotion_map = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised"
}


# Add this function after your emotion_map dictionary in app.py

def get_emotion_icon(emotion):
    """Return FontAwesome icon class for the given emotion."""
    icon_map = {
        "happy": "fa-smile",
        "sad": "fa-sad-tear",
        "angry": "fa-angry",
        "neutral": "fa-meh",
        "surprised": "fa-surprise",
        "fearful": "fa-flushed",
        "disgust": "fa-grimace",
        "calm": "fa-smile-beam",
        "unknown": "fa-question-circle"
    }
    return icon_map.get(emotion.lower(), "fa-question-circle")

# Then add this to your Flask context so it's available in templates
@app.context_processor
def utility_processor():
    return dict(get_emotion_icon=get_emotion_icon)


# ----------------- FILTER FUNCTION -----------------
def apply_filter(y, sr, filter_type=None, cutoff=5000):
    """
    Apply Butterworth low-pass or high-pass filter.
    """
    if filter_type is None or filter_type == "":
        return y

    if len(y) < 10:
        return y  # too short

    nyquist = sr / 2
    cutoff = min(cutoff, nyquist - 1)  # clamp below Nyquist

    try:
        b, a = butter(N=4, Wn=cutoff/nyquist, btype=filter_type)
        y_filtered = filtfilt(b, a, y)
        return y_filtered
    except Exception as e:
        print("Filter error:", e)
        return y

# ----------------- ROUTES -----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    audio_file = request.files.get("audio")
    if not audio_file or audio_file.filename == "":
        return render_template("index.html", error="No audio file selected")

    filename = f"{uuid.uuid4()}.wav"
    audio_path = os.path.join(UPLOAD_FOLDER, filename)
    audio_file.save(audio_path)

    y = trim_and_normalize(audio_path)
    if y is None:
        return render_template("index.html", error="Audio rejected (too silent or corrupted)")

    X_input = pd.DataFrame([extract_features(y)])
    X_input = X_input.reindex(columns=feature_columns, fill_value=0)

    try:
        pred_num = int(svm_model.predict(X_input)[0])
        emotion = emotion_map.get(pred_num, "unknown")
    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {e}")

    # ✅ FIX : passer audio_url correctement
    audio_url = url_for('uploaded_file', filename=filename)
    return render_template("results.html", filename=filename, emotion=emotion, audio_url=audio_url)



@app.route("/results/<filename>")
def results(filename):
    emotion = request.args.get('emotion')
    audio_url = url_for('uploaded_file', filename=filename)
    return render_template("results.html", filename=filename, emotion=emotion, audio_url=audio_url)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# ----------------- WAVEFORM -----------------
@app.route("/waveform/<filename>")
def waveform(filename):
    filter_type = request.args.get("filter")
    cutoff = request.args.get("cutoff", default=5000, type=int)

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    y, sr = librosa.load(filepath, sr=None)

    y_filtered = apply_filter(y, sr, filter_type=filter_type, cutoff=cutoff)

    t = np.arange(len(y_filtered)) / sr

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y_filtered, mode='lines', name='Waveform'))
    fig.update_layout(title="Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude")
    waveform_html = pio.to_html(fig, full_html=False)

    return render_template("plotly_template.html", plot_html=waveform_html, title="Waveform", filename=filename)

# ----------------- SPECTROGRAM -----------------
@app.route("/spectrogram/<filename>")
def spectrogram(filename):
    colorscale = request.args.get('colorscale')
    dynamic_range = request.args.get('range', 80, type=int)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    y, sr = librosa.load(filepath, sr=None)

    S = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    # Apply dynamic range if specified
    if dynamic_range != 80:
        # Limit the dynamic range
        S_db = np.clip(S_db, -dynamic_range, 0)

    t = np.arange(S_db.shape[1]) * (len(y)/sr) / S_db.shape[1]
    f = np.arange(S_db.shape[0]) * sr / 2 / S_db.shape[0]

    # Use the colorscale parameter from the request
    fig = go.Figure(data=go.Heatmap(
        z=S_db, 
        x=t, 
        y=f, 
        colorscale=colorscale,
        colorbar=dict(title="dB"),
        hovertemplate='Time: %{x:.2f}s<br>Frequency: %{y:.0f}Hz<br>Amplitude: %{z:.1f}dB<extra></extra>'
    ))
    
    fig.update_layout(
        title=f"Spectrogram (Color Scale: {colorscale}, Range: {dynamic_range}dB)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        margin=dict(l=50, r=50, t=80, b=50),
        height=500
    )

    spec_html = pio.to_html(fig, full_html=False)

    return render_template(
        "plotly_template.html",
        plot_html=spec_html,
        title="Spectrogram",
        filename=filename,
        colorscale=colorscale,
        dynamic_range=dynamic_range
    )
# ----------------- FFT -----------------
@app.route("/fft/<filename>")
def fft_plot(filename):
    filter_type = request.args.get("filter")
    cutoff = request.args.get("cutoff", default=5000, type=int)

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    y, sr = librosa.load(filepath, sr=None)

    # Apply filter before FFT
    y_filtered = apply_filter(y, sr, filter_type=filter_type, cutoff=cutoff)

    # Compute FFT
    N = len(y_filtered)
    yf = np.fft.fft(y_filtered)
    xf = np.fft.fftfreq(N, 1/sr)

    idx = np.arange(N//2)
    xf = xf[idx]
    yf = np.abs(yf[idx])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xf, y=yf, mode='lines', name='FFT'))
    fig.update_layout(title="FFT (Frequency Spectrum)", xaxis_title="Frequency (Hz)", yaxis_title="Amplitude")
    fft_html = pio.to_html(fig, full_html=False)

    return render_template("plotly_template.html", plot_html=fft_html, title="FFT", filename=filename)


# ----------------- MAIN -----------------
if __name__ == "__main__":
    print("Flask app running...")
    app.run(host="127.0.0.1", port=5001, debug=True)
if __name__ == "__main__":
    print("Flask app running...")
    # use_reloader=False évite les rechargements causés par numba
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)

