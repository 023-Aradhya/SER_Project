# 🎙️ Speech Emotion Recognition (SER)

A deep learning project that recognizes emotions from speech audio. This application uses neural networks to analyze audio features and predict the emotional state of a speaker.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Technologies Used](#technologies-used)
- [Model Details](#model-details)
- [Contributing](#contributing)

## 🎯 Overview

Speech Emotion Recognition (SER) is an AI-powered application that analyzes audio recordings and predicts the emotion being expressed by the speaker. The project includes two interfaces:
- **Streamlit Web App** (`app.py`) - Interactive web interface for audio processing
- **Gradio Interface** (`gradio_app.py`) - Alternative web-based interface

The model extracts audio features using MFCC (Mel-Frequency Cepstral Coefficients) and processes them through a deep learning neural network.

## ✨ Features

- **Audio File Upload**: Upload WAV audio files for emotion analysis
- **Microphone Recording**: Record audio directly from your microphone
- **Real-time Predictions**: Get instant emotion predictions with confidence scores
- **Audio Visualization**: 
  - Waveform display
  - MFCC (Mel-Frequency Cepstral Coefficients) feature maps
  - Emotion probability distribution charts
- **Multiple Emotions**: Recognizes multiple emotion categories
- **User-Friendly Interface**: Two different UI options (Streamlit and Gradio)

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/023-Aradhya/SER_Project.git
   cd SER_Project
   ```

2. **Create a virtual environment** (optional but recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure the model files exist**
   - Place your trained model in the `model/` directory
   - Ensure `model/label_encoder.pkl` is present for label encoding

## 📁 Project Structure

```
SER_Project/
├── app.py                 # Main Streamlit application
├── gradio_app.py         # Gradio alternative interface
├── requirements.txt      # Python dependencies
├── model/                # Pre-trained model files
│   └── label_encoder.pkl # Label encoder for emotion classes
├── utils/                # Utility modules
│   ├── preprocess.py     # Audio preprocessing functions
│   ├── features.py       # Feature extraction (MFCC)
│   └── predict.py        # Prediction functions
└── .gradio/              # Gradio configuration files
```

## 💻 Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

**Features in Streamlit:**
- Upload WAV files or record audio via microphone
- View waveform visualization
- See MFCC feature maps
- Get emotion predictions with confidence scores
- View probability distribution for all emotions

### Running the Gradio App

```bash
python gradio_app.py
```

The interface will be available at `http://localhost:7860`

**Features in Gradio:**
- Record or upload audio
- View waveform and MFCC visualizations
- Get predicted emotion and confidence

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **TensorFlow** | Deep learning framework for the neural network model |
| **Librosa** | Audio processing and feature extraction |
| **NumPy** | Numerical computing |
| **Matplotlib** | Data visualization |
| **Scikit-learn** | Machine learning utilities and label encoding |
| **Streamlit** | Interactive web application framework |
| **Gradio** | Alternative UI framework |
| **SoundFile** | Audio file I/O |

## 🧠 Model Details

### Feature Extraction
The model uses **MFCC (Mel-Frequency Cepstral Coefficients)** as the primary feature:
- Mimics human hearing perception
- Captures important aspects of audio relevant to emotion
- Provides a compact representation of audio characteristics

### Processing Pipeline
1. **Preprocessing**: Audio normalization and loading
2. **Feature Extraction**: MFCC computation from raw audio
3. **Prediction**: Neural network inference
4. **Output**: Emotion class and confidence score

### Supported Emotions
The model recognizes various emotions (specific classes depend on training data):
- Typically includes: Angry, Happy, Sad, Neutral, Surprised, etc.

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the MIT License.

## 👤 Author

**023-Aradhya**

---

**Note**: Ensure you have a trained model and label encoder file in the `model/` directory before running the application. The current setup expects a pre-trained TensorFlow/Keras model.

## 🐛 Troubleshooting

### Common Issues

- **ModuleNotFoundError**: Make sure all dependencies in `requirements.txt` are installed
- **Model not found**: Verify that model files exist in the `model/` directory
- **Microphone issues**: Check browser permissions for microphone access
- **Audio format errors**: Ensure audio files are in WAV format

For more help, please open an issue on GitHub.
