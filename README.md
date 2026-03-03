# Respira

# AI-Driven Breath Analysis for Early Detection of Respiratory and Metabolic Disorders

> A lightweight, real-time lung disease detection system using ESP32 microcontroller and machine learning for portable, non-invasive respiratory health monitoring.

## 🔬 Overview

Respiratory diseases are a major global health concern, and timely detection is crucial for effective treatment. Traditional auscultation using a stethoscope relies heavily on medical expertise, which may not always be available, especially in resource-limited settings.

This project develops a **lightweight, real-time lung disease detection system** using an ESP32 microcontroller that:
- Captures lung sounds via a stethoscope
- Performs FFT-based frequency-domain analysis
- Classifies respiratory conditions using efficient ML models
- Provides portable, accurate, and cost-effective diagnostics

### Why This Project?

Unlike traditional deep learning approaches that require high computational power (ResNet, CNNs with spectrograms), our system:
- ✅ Operates entirely on a low-cost ESP32 microcontroller
- ✅ Uses FFT instead of computationally expensive spectrograms
- ✅ Employs lightweight ML models (SVM, Decision Tree, LSTM)
- ✅ Provides real-time disease detection
- ✅ Consumes minimal power for portability

## ✨ Key Features

- **Real-Time Processing**: Instant lung sound analysis and disease detection
- **Lightweight Architecture**: Optimized for embedded systems with limited resources
- **Non-Invasive**: Uses standard stethoscope for sound acquisition
- **Portable**: Battery-powered ESP32-based design
- **Cost-Effective**: Low hardware costs compared to traditional diagnostic equipment
- **Direct Disease Detection**: Identifies specific conditions rather than just classifying sounds
- **Energy Efficient**: Minimal power consumption for field deployment

## 🏗️ System Architecture

```
┌─────────────────┐
│  Stethoscope    │
│  Diaphragm      │
└────────┬────────┘
         │
         │ Analog Audio Signal
         ▼
┌─────────────────┐
│  ESP32 MCU      │
│  - ADC          │
│  - Preprocessing│
└────────┬────────┘
         │
         │ Digital Signal
         ▼
┌─────────────────┐
│  FFT Analysis   │
│  - Frequency    │
│    Extraction   │
│  - Normalization│
└────────┬────────┘
         │
         │ Frequency Features
         ▼
┌─────────────────┐
│  ML Classifier  │
│  - SVM/DT/LSTM  │
│  - Disease      │
│    Detection    │
└────────┬────────┘
         │
         │ Classification Result
         ▼
┌─────────────────┐
│  Output Display │
│  - Disease Type │
│  - Confidence   │
└─────────────────┘
```

## 🔧 Hardware Requirements

### Minimum Requirements

| Component | Specification |
|-----------|---------------|
| **Microcontroller** | ESP32 with onboard ADC |
| **Audio Input** | Digital stethoscope or microphone attachment |
| **Storage** | 500 MB for model and logs |
| **Optional** | LCD display for standalone operation |

### Development System

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Processor** | Intel Core i3 / AMD Ryzen 3 | Intel Core i5 / AMD Ryzen 5 |
| **RAM** | 4 GB | 8 GB or higher |
| **OS** | Windows 10, macOS, Linux | Any recent version |

## 💻 Software Requirements

### Core Dependencies

```bash
Python >= 3.8
NumPy >= 1.19.0
SciPy >= 1.5.0
scikit-learn >= 0.24.0
Pandas >= 1.2.0
Matplotlib >= 3.3.0
PySerial >= 3.5
```

### Development Tools

- **Arduino IDE** or **PlatformIO** for ESP32 programming
- **Python** environment for ML model training and testing
- **Jupyter Notebook** (optional) for experimentation

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/ai-breath-analysis.git
cd ai-breath-analysis
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. ESP32 Setup

1. Install [Arduino IDE](https://www.arduino.cc/en/software) or [PlatformIO](https://platformio.org/)
2. Add ESP32 board support
3. Upload the firmware from `/firmware` directory to your ESP32

### 4. Verify Installation

```bash
python verify_setup.py
```

## 🚀 Usage

### Training the Model

```bash
# Train with default parameters
python train_model.py --model decision_tree --dataset path/to/dataset

# Train LSTM model
python train_model.py --model lstm --epochs 50 --batch_size 32

# Train SVM model
python train_model.py --model svm --kernel rbf
```

### Real-Time Detection

```bash
# Connect ESP32 and start detection
python detect.py --port COM3 --model saved_models/best_model.pkl

# With visualization
python detect.py --port COM3 --model saved_models/best_model.pkl --visualize
```

### Web Interface (Optional)

```bash
# Start web server
python app.py

# Access at http://localhost:5000
```

## 🔬 Methodology

### 1. Sound Acquisition
- Lung sounds captured via stethoscope diaphragm
- Analog signals converted to digital via ESP32's onboard ADC
- Sampling rate optimized for respiratory frequency range

### 2. Preprocessing
- **Amplitude Normalization**: Standardizes signal strength
- **Noise Reduction**: Filters out ambient interference
- **Signal Segmentation**: Divides into respiratory cycles

### 3. Feature Extraction
- **Fast Fourier Transform (FFT)**: Converts time-domain to frequency-domain
- **Frequency Band Analysis**: Extracts disease-specific patterns
- **Statistical Features**: Mean, variance, peak frequencies

### 4. Classification
- **Machine Learning Models**:
  - Decision Tree: Fast, interpretable
  - SVM: High accuracy for binary/multi-class
  - LSTM: Temporal pattern recognition
- **Training**: ICBHI 2017 dataset and custom recordings
- **Validation**: K-fold cross-validation

### 5. Output Generation
- Disease classification with confidence score
- Real-time display via serial monitor or LCD
- Optional web dashboard for detailed analysis

## 🏥 Detected Conditions

The system can identify the following respiratory abnormalities:

| Condition | Description | Frequency Characteristics |
|-----------|-------------|---------------------------|
| **Normal** | Healthy lung sounds | Regular vesicular breathing |
| **Tuberculosis** | Bacterial lung infection | Distinct crackling patterns |
| **Pneumonia** | Lung inflammation | Coarse crackles, reduced breath sounds |
| **Wheeze** | Airway narrowing | High-pitched continuous sounds (400-1600 Hz) |
| **Crackles** | Fluid/mucus in airways | Discontinuous popping sounds |

## 📊 Performance Metrics

### Expected Performance (Preliminary)

| Metric | Value |
|--------|-------|
| **Accuracy** | > 90% |
| **Precision** | > 88% |
| **Recall** | > 87% |
| **F1-Score** | > 87% |
| **Inference Time** | < 500ms |

*Note: Final metrics will be updated after comprehensive testing*

## 📚 References

1. Fan Wang, Xiaochen Yuan, Bowen Meng, "Classification of Abnormal Lung Sounds Using Deep Learning," *2023 8th International Conference on Signal and Image Processing (ICSIP)*, October 2023. DOI: [10.1109/ICSIP57908.2023.10271089](https://doi.org/10.1109/ICSIP57908.2023.10271089)

2. ICBHI 2017 Respiratory Sound Database - [Official Dataset](https://bhichallenge.med.auth.gr/)

## 🔮 Future Work

- [ ] Expand detection to additional respiratory diseases
- [ ] Implement hybrid ML models for improved accuracy
- [ ] Develop mobile/web application with cloud integration
- [ ] Enhanced noise filtering for uncontrolled environments
- [ ] Integration with electronic health records (EHR)
- [ ] Miniaturization into fully integrated smart stethoscope
- [ ] Multi-language support for global deployment
- [ ] FDA/CE certification for clinical use

