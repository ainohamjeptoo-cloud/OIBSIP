# Email Spam Detection

Oasis Infobyte Data Science Internship - Task 4

# Task 4: Email Spam Detection with Machine Learning

## Objective
Build a machine learning model to classify messages as Spam or Ham using Natural Language Processing (NLP).

## Dataset
SMS Spam Collection dataset with 5,572 messages (4,825 Ham, 747 Spam). After removing 403 duplicates, 5,169 unique messages remained.

## Approach
1. Exploratory Data Analysis and Visualization
2. Duplicate Removal to prevent data leakage
3. Text Preprocessing (lowercase, punctuation, numbers, URL removal)
4. TF-IDF Vectorization (3,000 features, English stopwords removed)
5. Model Training: Multinomial Naive Bayes vs Logistic Regression
6. Evaluation with Precision, Recall, F1-Score, and Confusion Matrix

## Results
| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|-------|----------|---------------|-------------|---------|
| Multinomial Naive Bayes | 97.29% | 1.00 | 0.79 | 0.88 |
| Logistic Regression | 95.36% | 0.98 | 0.65 | 0.78 |
| ComplementNB + Bigrams | 95.74% | 0.80 | 0.89 | 0.84 |

Best model: Multinomial Naive Bayes with zero false positives.

## Files
- `spam_detection.ipynb` - Main notebook
- `spam.csv` - Dataset
- `spam_model.pkl` - Trained model
- `tfidf_vectorizer.pkl` - TF-IDF vectorizer

## Libraries
Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn