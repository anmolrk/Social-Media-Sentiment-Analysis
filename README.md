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

The notebook runs in two phases: first on a random 10% subset of training data for fast iteration, then on the full training set with the held-out validation CSV as test data.

---

## Project Structure

```
Social-Media-Sentiment-Analysis/
├── index.ipynb # Full pipeline: preprocessing, model definition, training, evaluation
├── data/
│ ├── twitter_training.csv # Training split (~74,000 tweets, 4 sentiment classes, entity-labelled)
│ └── twitter_validation.csv # Held-out test split (~1,000 tweets)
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

The notebook reports a final accuracy score on the validation set after full training. The exact value depends on when EarlyStopping halts training.

**Expected confusion pattern (post-fix):** Neutral class will have the lowest recall — it is the smallest class (~18% of training data) and most texturally similar to both Positive and Irrelevant. The dominant off-diagonal in the confusion matrix will be Irrelevant predicted as Neutral (and vice versa) — both classes avoid strong evaluative language. Positive/Negative confusion will be lower because these classes are more lexically distinct.

**Deployment blocker:** The Keras `Tokenizer` is not serialised — the model cannot be used for inference without retraining from scratch. If a different tokenizer is loaded at inference, the integer-to-word mapping differs and the model produces silently wrong predictions with no error signal.

**Post-review correction:** During review, two bugs were identified and corrected in the notebook. The test data was being tokenized with `texts_to_matrix` (bag-of-words) instead of `texts_to_sequences` (integer index sequences) — the form the model's embedding layer actually expects. EarlyStopping was also monitoring training accuracy (`'accuracy'`) instead of validation accuracy (`'val_accuracy'`), meaning stopping was triggered by memorization rather than generalization. Both have been fixed. The evaluation outputs visible in the notebook were captured before these corrections and are noted as such inline. The prototype run on the 10% subset was unaffected by both bugs and remains a valid approximate estimate.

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

**Add a proper three-way split.** The current 90/10 split uses the same 10% for both EarlyStopping monitoring and final evaluation. A separate held-out test set would produce a valid generalisation estimate. The `twitter_validation.csv` is already held out and is the correct final test set — the 90/10 `train_test_split` should be renamed `train`/`val` and used only for callback monitoring.

---

## References

- **Dataset:** Twitter Entity Sentiment Analysis — available on [Kaggle](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
- **TensorFlow / Keras:** Abadi et al., TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems, 2015
- **NLTK:** Bird, S., Klein, E., & Loper, E. (2009). Natural Language Processing with Python. O'Reilly Media
- **Bidirectional RNNs:** Schuster, M. & Paliwal, K.K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing
