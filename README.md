# Social Media Sentiment Analysis

A 4-class tweet sentiment classifier that categorises tweets as Positive, Negative, Neutral, or Irrelevant with respect to a named entity. The model is a stacked Bidirectional LSTM with a learned word embedding, trained on a labelled Twitter dataset. This is a group project (Anmol Raj, Paritosh Parihar).

---

## Motivation

Most sentiment analysis tutorials treat the problem as binary — positive or negative. Real-world content pipelines do not have this luxury. A tweet that mentions a brand without expressing any opinion about it is categorically different from one that does. Forcing a binary model to classify it introduces systematic error. The "Irrelevant" class in this project is not a cosmetic addition — it is the difference between a model that can be deployed and one that cannot. The dataset used here, which labels tweets with respect to specific entities, also captures the fact that the same text can mean different things in different entity contexts — a problem the current model does not fully solve but the dataset makes visible.

---

## How It Works

The pipeline has three stages: preprocessing, tokenization, and sequence modelling.

**Preprocessing:** Tweets are tokenized into words using NLTK's `word_tokenize`, stopwords are removed using a `Counter`-based lookup for efficiency, and remaining words are lemmatized using `WordNetLemmatizer` to reduce vocabulary size.

> **Known preprocessing limitation:** NLTK's stopword list includes negation markers — "not", "no", "never", "nor", "neither". Removing these from "I do not enjoy this product" produces "enjoy product", which the model will likely classify as Positive. This is a known failure mode of applying topic-modelling stopword lists to sentiment analysis. A correct fix is to build a custom stopword list that excludes all negation tokens.

> **Entity column not used:** Each tweet is labelled against a specific entity. The model classifies tweet text alone — the entity column is discarded. A tweet saying "Apple beats Google" is Positive for Apple and Negative for Google; the model cannot make this distinction. This is the single most consequential architectural assumption in the project.

**Tokenization:** A Keras `Tokenizer` is fit on the training corpus with a vocabulary cap of 10,000 words. Each tweet is converted to an integer sequence and padded or truncated to a fixed length of 50 tokens.

**Model:** A Keras Sequential model with a learned embedding layer (vocab=10,000, dim=16), two stacked Bidirectional LSTM layers (20 units each), and a final Dense(4) + softmax output for the four sentiment classes. Loss is `sparse_categorical_crossentropy` (labels are integers, not one-hot). The model is trained with Adam and an EarlyStopping callback.

The notebook runs in two phases: first on a random 10% subset of training data for fast iteration, then on the full training set, split by Tweet_ID into training, validation and never-seen test tweets. `twitter_validation.csv` is also scored, but it overlaps with the training file (see Results).

---

## Project Structure

```
Social-Media-Sentiment-Analysis/
├── index.ipynb # Full pipeline: preprocessing, model definition, training, evaluation
├── data/
│ ├── twitter_training.csv # Training split (~74,000 tweets, 4 sentiment classes, entity-labelled)
│ └── twitter_validation.csv # ~1,000 tweets; every tweet ID also appears in the training file
└── README.md
```

---

## Setup and Installation

**Python version:** 3.8+

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Download required NLTK data** (run once):
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

**Run the notebook:**
```bash
jupyter notebook index.ipynb
```

---

## Results

Numbers from the run saved in `index.ipynb` (December 2026, after the fixes below):

| Evaluation | Accuracy |
|---|---|
| Prototype, 10% subset, random 80/20 split | 58.5% (validation; inflated by the same leak, see below) |
| Full data, `twitter_validation.csv` | 78.5% |
| **Full data, tweets never seen in training (split by Tweet_ID)** | **50.1%** |

Chance level is about 25–28% (four classes, the largest is 28.5% of the test file).

**The 50.1% is the real result.** The dataset repeats each tweet several times with small rewordings under the same Tweet_ID (about six rows per ID), and every tweet ID in `twitter_validation.csv` also appears in `twitter_training.csv`, about half of them word for word. So any random split, and the provided validation file, put copies of the same tweet on both sides and inflate the score: an earlier run with random splits reported 94.1% on `twitter_validation.csv`. Splitting by Tweet_ID keeps every version of a tweet on one side. On that split the model is best after the first epoch (training 61%, validation 50%), and after that training accuracy climbs to about 88% while validation drops: it learns the rewordings, not the sentiment.

**Deployment blocker:** The Keras `Tokenizer` is not serialised — the model cannot be used for inference without retraining from scratch.

**Fixes made in December 2026.** The notebook is from 2022. Revisiting it, I found and fixed three problems:
1. The test tweets were turned into bag-of-words vectors (`texts_to_matrix`) instead of word-index sequences (`texts_to_sequences`), which is what the embedding layer expects. The 2022 run reported 28.8% because of this.
2. EarlyStopping watched training accuracy instead of validation accuracy, so it never stopped on overfitting. It now watches `val_accuracy` and restores the best weights.
3. The full run used `twitter_validation.csv` both to decide when to stop and to report the final score. Training now stops on a validation split taken from the training data, and the leak above is handled by splitting by Tweet_ID.

A random seed is now set, so a rerun gives the same numbers.

---

## Limitations

- **Negation is broken by stopword removal.** NLTK's default stopword list removes "not", "no", "never" — negation markers that are semantically critical for sentiment. "I do not like this" becomes "like" after preprocessing. This is the most consequential preprocessing error in the project and directly inverts the model's signal on negated statements.
- **Entity information is completely ignored.** The same tweet text can have different valid labels for different entities. The model produces one label regardless of which entity is being discussed — it cannot solve the entity-level sentiment problem the dataset was designed for.
- **The `Irrelevant`/`Neutral` boundary cannot be learned from text alone.** "This is fine" is Neutral if the entity is the subject of evaluation; it is Irrelevant if the entity is only incidentally mentioned. Without the entity column, the model cannot make this distinction.
- **No baseline comparison.** TextBlob was imported but never used. Without a bag-of-words or lexicon baseline, there is no way to quantify what the BiLSTM adds over a simpler approach.
- **Tokenizer is not saved.** The notebook cannot be used for inference without retraining. Any deployment requires `tokenizer_to_json()` to be called and the tokenizer JSON serialised alongside the model weights.

---

## What I Would Do Differently

**Preserve negation tokens.** Build a custom stopword list that explicitly excludes all negation markers before filtering. One line: `custom_stops = set(stopwords.words('english')) - {'not','no','nor','never','neither','cannot'}`. This directly fixes the most consequential preprocessing error without any other change to the pipeline.

**Add the entity as a second model input.** Encode each unique entity as an integer index, embed it into a 16-dimensional entity embedding, concatenate with the BiLSTM output before the Dense layer. This converts the entity-agnostic classifier into the entity-aware architecture the problem actually requires.

**Replace the learned 16-dim embedding with GloVe Twitter vectors.** Pretrained on 2 billion tweets — covers slang, brand names, and abbreviations. Load with `keras.initializers.Constant(embedding_matrix)`, set `trainable=False` initially, fine-tune after convergence. This is likely the single highest-return improvement given that the training vocabulary is dominated by Twitter-specific language.

**Serialise the tokenizer.** Call `tokenizer_to_json()` and save alongside the model weights before the notebook ends. A saved model without its tokenizer is not deployable.

**Fight the overfitting directly.** On tweets the model has never seen it peaks after one epoch. Dropout on the LSTM layers, a smaller model or pretrained embeddings (below) are the first things to try, measured on the Tweet_ID split.

---

## References

- **Dataset:** Twitter Entity Sentiment Analysis — available on [Kaggle](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
- **TensorFlow / Keras:** Abadi et al., TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems, 2015
- **NLTK:** Bird, S., Klein, E., & Loper, E. (2009). Natural Language Processing with Python. O'Reilly Media
- **Bidirectional RNNs:** Schuster, M. & Paliwal, K.K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing
