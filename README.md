# Emotion Detection from Speech Analysis

This project is a Flask-based web application that detects emotions from speech in audio files. It uses a Support Vector Machine (SVM) model trained on acoustic features extracted from speech signals.

## Features

- **Audio Upload:** Support for uploading `.wav` files for analysis.
- **Emotion Prediction:** Predicts one of 8 emotions: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, or Surprised.
- **Interactive Visualizations:**
  - **Waveform:** View the time-domain representation of the audio.
  - **Spectrogram:** Analyze the frequency content over time with adjustable color scales and dynamic range.
  - **FFT (Fast Fourier Transform):** Examine the frequency spectrum of the signal.
- **Signal Filtering:** Apply Low-pass or High-pass Butterworth filters to the audio before visualization.
- **Responsive UI:** Modern interface with FontAwesome icons and a clean results page.

## Tech Stack

- **Backend:** Flask
- **Machine Learning:** Scikit-learn (SVM)
- **Audio Processing:** Librosa, SciPy
- **Data Handling:** NumPy, Pandas
- **Visualization:** Plotly
- **Frontend:** HTML/CSS (Jinja2 templates)

## Project Structure

```text
├── app.py                     # Main Flask application
├── requirements.txt           # Python dependencies
├── svm_pipeline_model (1).joblib # Trained SVM model
├── features.csv               # Feature definitions/training data reference
├── static/                    # Static assets (CSS, JS, generated images)
├── templates/                 # HTML templates
└── uploads/                   # Temporary storage for uploaded audio files
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd emotion-detection-speech
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the Flask server:**
   ```bash
   python app.py
   ```
2. **Open your browser** and navigate to `http://127.0.0.1:5001`.
3. **Upload an audio file** (WAV format recommended) and click "Analyze".
4. **Explore the results** including the predicted emotion and interactive plots.

## Model Information

The underlying model is an SVM classifier trained on features such as:
- MFCCs (Mel-frequency cepstral coefficients)
- Chroma STFT
- Spectral Centroid
- Zero Crossing Rate
- RMS (Root Mean Square) Energy

## License

This project is open-source and available under the [MIT License](LICENSE).
