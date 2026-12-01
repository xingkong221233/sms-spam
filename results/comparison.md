| model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| lstm | 0.9922 | 0.9688 | 0.9688 | 0.9688 | 0.9984 |
| TF-IDF + LinearSVC | 0.9903 | 1.0000 | 0.9219 | 0.9593 | 0.9988 |
| TF-IDF + LinearSVC (balanced) | 0.9864 | 0.9524 | 0.9375 | 0.9449 | 0.9989 |
| TF-IDF + LogisticRegression (balanced) | 0.9845 | 0.9118 | 0.9688 | 0.9394 | 0.9981 |
| lstm_weighted | 0.9826 | 0.9104 | 0.9531 | 0.9313 | 0.9983 |
| cnn_weighted | 0.9826 | 0.9365 | 0.9219 | 0.9291 | 0.9950 |
| cnn | 0.9787 | 0.9344 | 0.8906 | 0.9120 | 0.9927 |
| TF-IDF + NaiveBayes (balanced) | 0.9651 | 0.9423 | 0.7656 | 0.8448 | 0.9615 |
| TF-IDF + LogisticRegression | 0.9535 | 1.0000 | 0.6250 | 0.7692 | 0.9975 |
| TF-IDF + NaiveBayes | 0.9360 | 1.0000 | 0.4844 | 0.6526 | 0.9615 |
