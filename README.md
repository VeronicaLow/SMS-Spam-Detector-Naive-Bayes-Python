# SMS-Spam-Detector-Naive-Bayes-Python
This project builds a **Naive Bayes SMS classifier** using Python and NLTK. Rather than relying on accuracy alone, I focused on a practical classification problem: **reducing false positives so that legitimate messages are less likely to be flagged as spam.**

The project covers text preprocessing, feature extraction, model training, decision threshold experimentation, evaluation and an interactive message classifier.

## Results summary

| Evaluation metric | Test result |
|---|---:|
| Accuracy | 99.13% |
| Spam precision | 96.92% |
| Spam recall | 96.18% |
| Spam F1-score | 96.55% |
| Legitimate messages incorrectly flagged | 4 |
| Spam messages missed | 5 |

## Interactive classifier
The notebook includes an interactive interface where users can enter an SMS message and receive a predicted classification, estimated spam probability and the decision threshold.

<img width="677" height="375" alt="image" src="https://github.com/user-attachments/assets/d0aaa7d8-0080-4541-9552-8a98f9e7cd2d" />

## Lets connect:
[Go to my LinkedIn](https://www.linkedin.com/in/veronica-low-4a4b931bb/)

## About this project
A portfolio project that takes a labelled SMS dataset through text cleaning, feature extraction,
model training, threshold tuning and error analysis.

The scenario is a **messaging or mobile carrier team configuring a spam filter**, where blocking a
real message costs more than letting some spam through.

## Tools and libraries

| Tool / library | Application |
|---|---|
| Python | Overall implementation |
| pandas | Dataset loading and manipulation |
| NLTK | Tokenisation and Naive Bayes classification |
| scikit-learn | Stratified data splitting and evaluation metrics |
| NumPy | Numerical operations |
| Matplotlib | Confusion matrix visualisation |
| Jupyter / Google Colab | Development environment and interactive interface |

## How did I approach the problem?

### 1. Preparing the SMS data

The project uses the SMS Spam Collection dataset, containing messages labelled as either spam or ham (legitimate).

- Original dataset: 5,572 messages.
- Removed 403 duplicate messages before splitting the data.
- Retained 5,167 messages with usable features after preprocessing.
- Used an 80/20 stratified train-test split to preserve the class distribution.

[Dataset source – Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/data)

### 2. Text preprocessing and feature extraction

SMS messages contain patterns such as website links, phone numbers and currency symbols that may be useful for identifying spam.

I applied the following cleaning steps:

- Converted messages to lowercase.
- Replaced URLs and website names with `urltoken`.
- Replaced pound currency symbols with `poundsign`.
- Replaced number sequences containing seven or more digits with `longnumtoken`.
- Separated numbers from surrounding text.
- Removed punctuation and unnecessary whitespace.

Messages were then tokenised and converted into binary word-presence features. Each feature records whether a word or token appears in a message, rather than how many times it appears.

```
# Clean a text string function
def clean_text(s: str) -> str:
  s = s.lower() # make everything lower case
  s = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", s) # Find URLs and replace them with the text "urltoken" which teaches the idea that a message contains a link rather than each link being unique and the model learns nothing
  s = re.sub(r"\b[\w-]+(?:\.[\w-]+)*\.(?:co\.uk|com|org|net|uk|info|biz)\b", " urltoken ", s) # bare website names are also turned into "urltoken"
  s = re.sub(r"[åâ]?£", " poundsign ", s) # replace the british pound symbol £ and other encoding related errors [å£, â£]with the word poundsign so it can be recognised as a feature
  s = re.sub(r"(?<!\d)\d{7,}(?!\d)", " longnumtoken ", s) # find any number that is 7 or more digits long and replace it with "longnumtoken" to remove any phone numbers and also works on digits next to letters
  s = re.sub(r"(\d+)", r" \1 ", s) # separate remaining digits from letters so numbers are tokens on their own
  s = s.translate(PUNCT_TABLE) # remove punctuation
  s = re.sub(r"\s+", " ", s).strip() #remove unnecessary spaces
  return s
```
### 3. Training the Naive Bayes classifier

I used NLTK's Naive Bayes classifier to learn associations between words and the message labels.

Two additional steps were implemented to improve the classification process:

- **Rare-word filtering:** Removed features appearing in fewer than two training messages to reduce reliance on words with very limited evidence.
- **Threshold tuning:** Compared different spam probability cutoffs using a separate validation split rather than selecting a threshold based on the final test results.

```
# Some words only appear in one message so that may not be enough examples to tell whether its useful evidence for spam
# Making an approved word list for the classifier
def approved_vocab(train_set, min_count=2): #keep words that appear in at least two different training messages
    word_count = Counter() #frequency counter
    for feats, label in train_set: #loop through the training data
        word_count.update(feats.keys()) # each word counted once per message even if it appears many times in the same message
    return {w for w, c in word_count.items() if c >= min_count} #return only the messages that appeared two or more different messages

# go through each message and remove any word that isnt on the approved list
def keep_vocab(messages, vocab):
  filtered_messages = []
  for features, label in messages:
    filtered_feats = {w: True for w in features if w in vocab} # remove words outside the training vocab
    filtered_messages.append((filtered_feats, label))
  return filtered_messages

  # approved_vocab() creates the approved word list by looking at the training messages and decides which word appears frequently enough to keep
  # keep_vocab() actually applies the approved word list by going through individual messages and removes the words that aren't approved.

```
### 4. Selecting the classification threshold

The default classification threshold of 0.5 was not selective enough for the project's objective. I experimented with higher thresholds on a validation set, where the data was split again, to investigate the trade-off between spam precision and recall.

| Spam threshold | Spam precision | Spam recall |
|---|---:|---:|
| 0.5 | 61.96% | 97.12% |
| 0.9 | 82.64% | 96.15% |
| 0.99 | 92.59% | 96.15% |
| **0.999** | **95.19%** | **95.19%** |
| 0.9999 | 97.00% | 93.27% |

I selected **0.999** because it produced equal precision and recall on the validation set. Increasing the threshold further improved precision but reduced recall.

This illustrates an important trade-off: a stricter spam filter can reduce the number of legitimate messages incorrectly flagged, but may also allow more spam messages through.

### 5. Evaluating the final model

**Confusion Matrix**

<img width="366" height="393" alt="image" src="https://github.com/user-attachments/assets/a9a01b51-d8d5-4b8f-9911-44de05e56e18" />

The final classifier was evaluated on 1,034 previously unseen test messages.

| Actual class | Correct predictions | Incorrect predictions |
|---|---:|---:|
| Legitimate (ham) | 899 | 4 flagged as spam |
| Spam | 126 | 5 classified as ham |

The model performed strongly on both classes, although it was slightly more effective at identifying legitimate messages.

### 6. What did the model learn?

The most informative features included:

- `longnumtoken`
- `poundsign`
- `urltoken`

These features suggest that long number sequences, currency symbols and website references were useful indicators in the dataset.

However, these are learned statistical associations rather than universal rules. The error analysis also showed that the classifier could misinterpret legitimate promotional messages and non-English chain messages, while missing some spam messages containing unusual wording or short codes.

<img width="691" height="235" alt="image" src="https://github.com/user-attachments/assets/17463c02-eaac-4670-8a2f-03c9f97ff818" />

