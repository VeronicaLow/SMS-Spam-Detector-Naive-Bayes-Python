# SMS-Spam-Detector-Naive-Bayes-Python
A Naive Bayes classifier that flags spam SMS messages, tuned so that legitimate messages are
rarely blocked. Built in Python with NLTK and scikit-learn.

### Confusion Matrix
<img width="366" height="393" alt="image" src="https://github.com/user-attachments/assets/a9a01b51-d8d5-4b8f-9911-44de05e56e18" />


### Interactive User Interface
<img width="677" height="375" alt="image" src="https://github.com/user-attachments/assets/d0aaa7d8-0080-4541-9552-8a98f9e7cd2d" />

The interactive classifier cell needs a live notebook which is uploaded above.

## Tools
Python · pandas · NumPy · NLTK · scikit-learn · matplotlib · Jupyter

## Lets connect:
[Go to my LinkedIn](https://www.linkedin.com/in/veronica-low-4a4b931bb/)

## About this project
A portfolio project that takes a labelled SMS dataset through text cleaning, feature extraction,
model training, threshold tuning and error analysis.

The scenario is a **messaging or mobile carrier team configuring a spam filter**, where blocking a
real message costs more than letting some spam through.

## Data Source
SMS Spam Collection (UCI Machine Learning Repository, via Kaggle):
[(https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/data)](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/data)


## Summary
- **Test results (1,034 messages, 131 spam):** accuracy 99.13%, spam precision 96.92%, spam recall
  96.18%, with 4 legitimate messages flagged and 5 spam missed.
- **Accuracy alone is misleading here.** About 87% of the messages are ham, so predicting "ham"
  every time scores about 87%.
- **The threshold matters more than the algorithm.** At the default 0.5 cutoff, only 62% of
  messages flagged as spam were really spam on the validation set. A 0.999 cutoff raised that to 95%.

## Threshold selection (validation set, about 830 messages, 104 spam)
| Spam cutoff | Spam precision | Spam recall |
|---|---|---|
| 0.5 | 0.6196 | 0.9712 |
| 0.9 | 0.8264 | 0.9615 |
| 0.99 | 0.9259 | 0.9615 |
| **0.999** | **0.9519** | **0.9519** |
| 0.9999 | 0.9700 | 0.9327 |

I chose 0.999 as the point where precision and recall are equal. Raising it further gains precision
at the cost of recall, so the right value depends on how costly a blocked real message is.
Differences between cutoffs are only a few messages.

## Key findings
- **Cleaning created useful features.** `longnumtoken` (7+ digit numbers) and `poundsign` were the
  two most informative features, and `urltoken` was in the top ten.
- The missed spam includes short codes (e.g. "ringtoneking
  84484"), a misspelt "3POUND" and confusing text.
- **False alarms are mostly borderline spam messages:** a non-English chain message, a business
  survey, and a promotional farm-tour offer. These look commercial so some labels may be debatable.

## Approach
1. **Load and deduplicate:** removed repeated messages so identical texts can't appear in both train and test.
2. **Clean:** lowercase; replace URLs, long numbers and £ signs with tokens; separate digits from letters; strip punctuation.
3. **Features:** word presence (True/False) per message, with words appearing in fewer than 2 training messages removed (vocabulary built from training data only).
4. **Split:** 80/20 stratified train/test; a further validation split from the training data for threshold selection.
5. **Train and evaluate:** NLTK Naive Bayes; a message is spam only if P(spam) >= 0.999.
6. **Error analysis and demo:** reviewed misclassified messages and built a small widget for new messages.

## How to run

The interactive classifier cell needs a live notebook (it doesn't run on GitHub).
