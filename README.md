# Spam SMS Detection (CodSoft ML Internship, Task 4)

## Goal
Build a machine learning model that classifies SMS messages as **spam** or **ham** (normal), using TF-IDF features and classical classifiers.

## Dataset
UCI SMS Spam Collection (from Kaggle): 5,572 messages, of which 4,825 are ham (86.6%) and 747 are spam (13.4%).
Because spam is rare, accuracy alone can be misleading: a model that always says "ham" would score about 86.6% and catch no spam. So I also report precision and recall for the spam class.

## Approach
1. Loaded and cleaned the data (kept the label and message columns).
2. Split into 80% training (4,457 messages) and 20% test (1,115 messages), stratified so both parts keep the same spam ratio.
3. Converted text to numbers with TF-IDF (fitted on the training set only, to avoid peeking at the test set).
4. Trained and compared three classifiers: Naive Bayes, Logistic Regression and Linear SVM.
5. Improved the best model with class weighting and smarter text cleaning.
6. Studied the mistakes and tested the model on my own messages.

## Results (test set, spam class)
| Model | Accuracy | Precision | Recall |
|---    |---        |---       |---     |
| Naive Bayes | 0.9686 | 1.0000 | 0.7651 |
| Logistic Regression | 0.9677 | 1.0000 | 0.7584 |
| Linear SVM | 0.9839 | 0.9925 | 0.8859 |
| Linear SVM + class weights | 0.9848 | 0.978 | 0.906 |
| **Linear SVM + class weights + text cleaning (final)** | **0.9892** | **0.979** | **0.940** |

Final model on 1,115 test messages: 140 of 149 spam messages caught (9 missed) and 3 normal messages wrongly flagged.

## What improved the model
- **Class weights**: spam is only 13% of the data, so spam errors were weighted more.
- **Text cleaning**: phone numbers and short codes replaced with a single token, the pound sign (including its garbled form) replaced with a token, single-character words like "2" and "u" kept, and word pairs (bigrams) added.

## Error analysis
- Missed spam often contained phone numbers, short codes or text-speak, or was subscription spam written like a normal joke.
- The 3 false alarms were very short messages with little evidence.

## Experiment: moving the decision threshold
Lowering the decision line from 0 to -0.2 caught 2 more spam messages with the same 3 false alarms. I kept the default of 0 for the final model because I chose that value by looking at the test set, so the gain may be partly luck. A fair next step is to choose it with cross-validation.

## Limitations
- The data is old, English-language SMS, mostly from the UK.
- Testing on my own messages showed that a modern fear-based scam ("click the link to see what your child did") was scored as normal (score -0.26, close to the spam line).
- It will likely struggle with Hinglish or Marathi messages and newer scam styles.

## Future work
Cross-validation, more recent and multilingual training data, and trying word embeddings.

## Files
- `spam-sms-detection.ipynb`: full notebook with code and outputs.

## Tools
Python, pandas, scikit-learn, Kaggle Notebooks.
