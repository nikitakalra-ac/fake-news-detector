# Fake News Detector with Explainability

A machine learning model that classifies news articles as **Real** or **Fake**, using TF-IDF features with Logistic Regression, and explains individual predictions using LIME.

## Dataset
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (Kaggle) — ~45,000 news articles labeled as real or fake.

## Approach
- Combined article title + text as input
- Converted text to numerical features using **TF-IDF** (unigrams + bigrams, top 5000 features)
- Trained a **Logistic Regression** classifier
- Evaluated using precision, recall, F1-score, and ROC-AUC
- Used **LIME** to explain individual predictions at the word level
- Built a simple interactive function to test custom news text in real time

## Results
| Metric | Score |
|---|---|
| Accuracy | 0.99 |
| Precision (Fake) | 0.99 |
| Recall (Fake) | 0.99 |
| F1-score | 0.99 |
| ROC-AUC | 0.9994 |

## Note on Dataset Leakage
The near-perfect scores are likely partly due to source-based artifacts in this dataset (e.g., real articles consistently containing "Reuters" tags or specific formatting patterns). On real-world, source-agnostic data, performance would likely be lower. This is documented as a learning point about evaluating datasets critically rather than trusting headline metrics.

## Explainability
LIME highlights which words pushed a given article toward "Fake" or "Real" classification, making the model's decision interpretable rather than a black box. See `lime_explanation.html` for an example.

## Files
- `fake_news_detector.ipynb` — full notebook with training, evaluation, and interactive prediction
- `confusion_matrix.png` — model performance visualization
- `lime_explanation.html` — example LIME explanation for a sample prediction

## How to Run
1. Download `Fake.csv` and `True.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. Open the notebook in Google Colab or Jupyter
3. Upload the CSV files when prompted
4. Run all cells

## Tools Used
Python, scikit-learn, pandas, LIME, matplotlib, seaborn
