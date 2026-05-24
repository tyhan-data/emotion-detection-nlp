# Emotion Detection NLP

A machine learning project for classifying emotions in text using Natural Language Processing techniques.

## 📋 Overview

This project implements emotion detection from text data using multiple machine learning models and feature extraction techniques. The model can classify text into six emotion categories: **sadness**, **anger**, **love**, **surprise**, **fear**, and **joy**.

## 🎯 Features

- **Data Preprocessing**: Comprehensive text cleaning pipeline including:
  - Lowercasing
  - Punctuation removal
  - Number removal
  - URL and HTML tag removal
  - Emoji removal
  - Stopword removal

- **Feature Extraction Methods**:
  - **Bag of Words (CountVectorizer)** - Word frequency-based features
  - **TF-IDF (TfidfVectorizer)** - Term Frequency-Inverse Document Frequency weighted features

- **Multiple Classification Models**:
  - Logistic Regression
  - Random Forest Classifier
  - XGBoost Classifier
  - Multinomial Naive Bayes

- **Model Evaluation**: Comprehensive metrics including precision, recall, F1-score, and support

## 📊 Dataset

- **Size**: 16,000 text samples
- **Emotions**: 6 classes (sadness, anger, love, surprise, fear, joy)
- **Format**: Text samples with labeled emotion categories

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/tyhan-data/emotion-detection-nlp.git
cd emotion-detection-nlp
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

### Dependencies

- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- joblib >= 1.3.0
- nltk (for stopwords and tokenization)
- matplotlib & seaborn (for visualization)

## 📁 Project Structure

```
emotion-detection-nlp/
├── Emotional-NLP.ipynb          # Main Jupyter notebook with full pipeline
├── Emotion-Data-NLP.txt         # Dataset file (16,000 samples)
├── Emotion_detection.pkl        # Trained XGBoost model
├── TF-IDF.pkl                   # TF-IDF vectorizer
├── requirements.txt             # Project dependencies
├── LICENSE                      # MIT License
└── README.md                    # This file
```

## 🔧 Usage

### Running the Notebook

1. Start Jupyter:
```bash
jupyter notebook
```

2. Open `Emotional-NLP.ipynb`

3. Execute cells sequentially to:
   - Load and explore the dataset
   - Preprocess and clean text data
   - Extract features using different methods
   - Train and evaluate models
   - Save trained models

### Using Pre-trained Models

```python
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the trained model and vectorizer
model = joblib.load('Emotion_detection.pkl')
tfidf = joblib.load('TF-IDF.pkl')

# Prepare text
text = "I am feeling so happy today!"
text_processed = tfidf.transform([text])

# Make prediction
emotion_pred = model.predict(text_processed)
emotion_labels = {0: 'sadness', 1: 'anger', 2: 'love', 3: 'surprise', 4: 'fear', 5: 'joy'}
print(f"Emotion: {emotion_labels[emotion_pred[0]]}")
```

## 📈 Model Performance

### Best Performing Model: XGBoost with Bag of Words

| Metric | Train Score | Test Score |
|--------|------------|-----------|
| Accuracy | 93.5% | 89.7% |

### Performance by Emotion Class (Test Set):

| Emotion | Precision | Recall | F1-Score |
|---------|-----------|--------|----------|
| Sadness (0) | 0.95 | 0.91 | 0.93 |
| Anger (1) | 0.91 | 0.88 | 0.89 |
| Love (2) | 0.82 | 0.83 | 0.83 |
| Surprise (3) | 0.81 | 0.86 | 0.83 |
| Fear (4) | 0.88 | 0.88 | 0.88 |
| Joy (5) | 0.88 | 0.92 | 0.90 |

**Overall Test Accuracy: 90%**

## 🔬 Data Preprocessing Pipeline

The notebook implements a robust text cleaning pipeline:

1. **Text Normalization**: Conversion to lowercase
2. **Punctuation Removal**: Eliminates special characters
3. **Number Removal**: Removes numerical digits
4. **URL/HTML Removal**: Cleans web-related content
5. **Emoji Removal**: Filters non-ASCII characters
6. **Stopword Removal**: Uses NLTK English stopword corpus
7. **Tokenization**: Word-level tokenization

## 🎓 Model Comparison

The project evaluates four different algorithms:

- **Logistic Regression**: Fast, interpretable, ~90% accuracy
- **Random Forest**: Robust, handles non-linearity, ~89% accuracy
- **XGBoost**: Best performance, handles complex patterns, ~90% accuracy ⭐
- **Naive Bayes**: Probabilistic approach, ~77% accuracy

## 💡 Key Insights

- **Feature Extraction**: Bag of Words performs slightly better than TF-IDF for this dataset
- **Model Selection**: XGBoost provides the best balance of accuracy and performance
- **Class Distribution**: "Sadness" (0) and "Joy" (5) are well-balanced and easier to classify
- **Challenging Classes**: "Surprise" (3) and "Love" (2) have lower recall, suggesting similarity in language patterns

## 📝 Notebook Sections

1. **Data Loading & Exploration**: Load dataset, check shape, missing values
2. **Emotion Encoding**: Convert emotion labels to numeric values
3. **Data Cleaning**: Comprehensive text preprocessing
4. **Feature Extraction**: Both CountVectorizer and TfidfVectorizer implementations
5. **Model Training**: Train multiple classifiers
6. **Model Evaluation**: Classification reports and performance metrics
7. **Model Persistence**: Save trained models using joblib

## 🛠️ Technologies Used

- **Python 3**: Programming language
- **scikit-learn**: Machine learning library
- **XGBoost**: Gradient boosting library
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **NLTK**: Natural language toolkit
- **matplotlib & seaborn**: Data visualization

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Tyhan Data**

- GitHub: [@tyhan-data](https://github.com/tyhan-data)

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📞 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing issues for solutions

## 🔮 Future Improvements

- [ ] Deploy as web API (Flask/FastAPI)
- [ ] Add deep learning models (LSTM, BERT)
- [ ] Implement real-time emotion detection
- [ ] Add cross-validation for better model evaluation
- [ ] Create a user-friendly web interface
- [ ] Support for multi-lingual emotion detection
- [ ] Add confidence scores to predictions

## 📚 References

- [scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [NLTK Documentation](https://www.nltk.org/)
- [Emotion Detection in Text](https://en.wikipedia.org/wiki/Sentiment_analysis#Emotion_detection)

---

**Last Updated**: May 2026

**Status**: ✅ Complete and functional
