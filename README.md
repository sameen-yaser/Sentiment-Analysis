# Airline Tweet Sentiment Analysis

A text classification model that predicts whether a tweet about a US airline is **negative**, **neutral** or **positive**.

## Dataset
`Tweets.csv`, the [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) dataset (about 14,600 labelled tweets).

## Approach
1. Lower-cased the tweet text.
2. Split the data 80/20 into training and test sets.
3. Converted text to features with **TF-IDF** (top 5,000 terms).
4. Trained a **Multinomial Naive Bayes** classifier.

## Results (test set, 2,928 tweets)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.72 | 0.99 | 0.84 |
| Neutral | 0.76 | 0.25 | 0.37 |
| Positive | 0.93 | 0.32 | 0.48 |
| **Overall accuracy** | | | **0.74** |

## Key takeaways and next steps
- The dataset is **imbalanced** (most tweets are negative), so the model is biased toward the negative class: high recall for negative tweets, low recall for neutral and positive ones. Accuracy alone hides this, which is why the per-class report matters.
- Next steps: class weighting or resampling, a stratified split, richer preprocessing (removing @mentions and URLs, n-grams), and stronger models such as logistic regression, linear SVM or a fine-tuned transformer.

## Tech stack
Python · scikit-learn · pandas · NumPy

## How to run
Open `Task.ipynb` in Jupyter with `Tweets.csv` in the same folder.
