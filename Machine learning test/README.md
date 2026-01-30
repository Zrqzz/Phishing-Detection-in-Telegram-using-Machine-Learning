# Hybrid Phishing Detection System with Machine Learning

## Abstract

This project implements a hybrid phishing detection system that combines machine learning ensemble methods with rule-based heuristics to identify malicious URLs in real-time. The system is deployed as a Telegram bot, providing users with immediate warnings when potential phishing attempts are detected in messages. The hybrid approach leverages multiple detection layers—including ensemble ML models, URL pattern analysis, and text content analysis—to achieve robust and accurate phishing detection.

## 1. Introduction

Phishing attacks represent a significant cybersecurity threat, with attackers continuously evolving their techniques to bypass traditional detection methods. This project addresses this challenge by implementing a multi-layered hybrid detection framework that combines:

- **Machine Learning Ensemble**: Multiple trained models (Random Forest, Logistic Regression, Support Vector Machine) working in concert
- **Rule-Based Detection**: Blacklist checks and known malicious domain patterns
- **Heuristic Analysis**: URL structure analysis and text content pattern recognition
- **Real-Time Processing**: Telegram bot integration for immediate threat notification

## 2. System Architecture

### 2.1 Detection Framework

The hybrid detection system employs a four-layer architecture:

1. **Rule-Based Layer**: Fast blacklist checks for known malicious domains
2. **ML Ensemble Layer**: Probabilistic predictions from multiple trained models
3. **Heuristic Layer**: Pattern-based analysis of URL structure and text content
4. **Fusion Layer**: Weighted combination of all signals (60% ML, 20% URL heuristics, 20% text analysis)

### 2.2 Components

- **Feature Extraction** (`ml/feature_extraction.py`): Extracts structural and linguistic features from URLs and text
- **Model Training** (`ml/model_training.py`): Trains and manages ensemble ML models
- **Prediction Engine** (`ml/prediction.py`): Implements the hybrid detection algorithm
- **Telegram Bot** (`bot/bot_handler.py`): Real-time message monitoring and user interaction
- **REST API** (`backend/app.py`): Backend service for prediction and explanation endpoints

## 3. Features

- **Hybrid Detection**: Combines ML models with heuristic analysis for improved accuracy
- **Ensemble Learning**: Multiple models (RF, LR, SVM) provide robust predictions
- **Real-Time Analysis**: Instant detection and warning for suspicious URLs
- **Explainable AI**: Provides detailed explanations for phishing classifications
- **Multi-Signal Fusion**: Integrates URL patterns, text analysis, and ML predictions
- **User-Friendly Interface**: Simple Telegram bot commands and private warnings

## 4. Installation and Setup

### 4.1 Prerequisites

- Python 3.8 or higher
- Telegram Bot API token (obtain from [@BotFather](https://t.me/botfather))

### 4.2 Installation Steps

1. **Clone the repository** (if applicable) or navigate to the project directory

2. **Create a virtual environment**:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Linux/Mac
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the ML models**:
   ```bash
   python -m ml.model_training
   ```
   This will train all ensemble models and save them to `ml/models/`.

5. **Configure Telegram Bot**:
   - Create a bot via [@BotFather](https://t.me/botfather) on Telegram
   - Copy the provided API token
   - Set the token as an environment variable or configure in `bot/bot_handler.py`

6. **Run the application**:
   ```bash
   python main.py
   ```
   This starts both the Telegram bot and the Flask backend API.

## 5. Project Structure

```
.
├── ml/                          # Machine learning module
│   ├── feature_extraction.py    # URL and text feature extraction
│   ├── model_training.py         # Model training and ensemble management
│   ├── prediction.py            # Hybrid prediction framework
│   ├── preprocessing.py          # Data preprocessing utilities
│   ├── utils.py                 # Configuration and utilities
│   └── models/                  # Trained model files (generated)
│       ├── rf_model.pkl
│       ├── lr_model.pkl
│       ├── svm_model.pkl
│       └── rf_phishing_model.pkl
├── bot/                          # Telegram bot module
│   └── bot_handler.py           # Bot implementation and message handling
├── backend/                      # Backend API
│   ├── __init__.py              # Backend module initialization
│   └── app.py                   # Flask REST API endpoints
├── config/                       # Configuration files
│   ├── explanations.json        # Stored analysis explanations
│   └── shorteners.txt           # URL shortener domain list
├── dataset/                      # Training datasets (CSV, ARFF files only)
├── logs/                         # Application logs
│   └── .gitkeep                 # Directory tracking
├── main.py                       # Application entry point
└── requirements.txt              # Python dependencies
```

## 6. Usage

### 6.1 Telegram Bot Commands

- `/start`: Initialize the bot and receive welcome message
- `/help`: Display available commands and usage instructions

### 6.2 Detection Process

The bot automatically analyzes all incoming messages for URLs. When a suspicious URL is detected:

1. The hybrid detection framework processes the URL and message text
2. Multiple detection signals are combined using weighted fusion
3. A private warning message is sent to the user with:
   - Classification result (phishing/not_phishing)
   - Confidence score
   - Explanation of detected suspicious patterns

### 6.3 Testing Examples

**Legitimate URL**:
```
Check out https://www.google.com
```

**Suspicious URL**:
```
Verify your account: http://secure-login-verify.com
```

## 7. Technical Details

### 7.1 Machine Learning Models

- **Random Forest**: Tree-based ensemble method for robust classification
- **Logistic Regression**: Linear model with probability estimates
- **Support Vector Machine**: Kernel-based classifier with RBF kernel

### 7.2 Feature Engineering

- **URL Features**: Length, special characters, IP addresses, URL shorteners, domain patterns
- **Text Features**: Urgency keywords, financial terms, credential requests, punctuation patterns

### 7.3 Detection Thresholds

- Classification threshold: 40.0 (on 0-100 scale)
- Weight distribution: 60% ML ensemble, 20% URL heuristics, 20% text analysis

## 8. Future Enhancements

- Integration with additional threat intelligence feeds
- Continuous learning from user feedback
- Support for image-based phishing detection
- Multi-language support for text analysis
- Performance optimization for large-scale deployment

## 9. License

[Specify license if applicable]

## 10. References

- Scikit-learn: Machine learning library
- Python-Telegram-Bot: Telegram Bot API wrapper
- Flask: Web framework for REST API

---

**Note**: This project is developed as part of an academic final year project focusing on hybrid machine learning approaches for cybersecurity applications.
