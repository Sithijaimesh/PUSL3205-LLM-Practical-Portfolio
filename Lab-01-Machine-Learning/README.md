# Lab 01 - Sentiment Analysis Using Traditional Machine Learning

## Objective

The objective of this laboratory activity was to practise the fundamental Natural Language Processing (NLP) workflow using traditional machine-learning techniques. The activity focused on loading and inspecting a labelled text dataset, cleaning and normalising review text, exploring word usage in positive and negative reviews, representing text as a Bag of Words, training traditional classifiers, evaluating their performance, and using the trained model to predict the sentiment of new sentences.

The practical also aimed to demonstrate why careful preprocessing, a clean train-test split, and appropriate evaluation metrics are important when building a text classifier.

***

## Tasks and Implementation

### Environment and Dataset Setup

The dataset was downloaded from the UCI Machine Learning Repository and stored locally in the repository:

```text
Lab-01-Machine-Learning/
└── dataset/
    └── dataset/
        ├── amazon_cells_labelled.txt
        ├── imdb_labelled.txt
        └── yelp_labelled.txt
```

Each file is tab-separated with two columns: the review text and a binary sentiment label (`1` = positive, `0` = negative).

The notebook checks several possible working directories so that the dataset is found whether Jupyter is started from the repository root, the lab folder, or the `notebooks` folder.

```python
DATA_DIR = find_dataset_dir()
DATASET_FILES = {
    "Amazon": "amazon_cells_labelled.txt",
    "IMDb": "imdb_labelled.txt",
    "Yelp": "yelp_labelled.txt",
}

frames = []
for source, filename in DATASET_FILES.items():
    part = pd.read_csv(
        DATA_DIR / filename,
        sep="\t",
        header=None,
        names=["review", "sentiment"],
        encoding="utf-8",
    )
    part["source"] = source
    frames.append(part)

df = pd.concat(frames, ignore_index=True)
df = df.drop_duplicates(subset=["review", "sentiment"]).reset_index(drop=True)
```

**Dataset summary:**

| Item                      |         Value |
| ------------------------- | ------------: |
| Rows loaded               |         2,748 |
| Duplicate reviews removed |            17 |
| Final reviews             |         2,731 |
| Positive reviews          | 1,376 (50.4%) |
| Negative reviews          | 1,355 (49.6%) |
| Amazon reviews            |           990 |
| IMDb reviews              |           745 |
| Yelp reviews              |           996 |
| Missing values            |             0 |

The small number of duplicate reviews was removed to prevent the same text appearing in both the training and test sets.

***

### Task 1 - Download and Load the Dataset

The three source files were loaded with `pandas.read_csv()`, labelled with their source, concatenated into one DataFrame, and checked for missing values and duplicates. The resulting columns were `review`, `sentiment`, and `source`.

Relevant notebook section: **1. Import libraries and load the dataset**.

***

### Task 2 - Perform Basic Text Preprocessing

The following preprocessing steps were applied:

1. Convert all text to lowercase.
2. Expand common contractions such as `don't` → `do not` and `can't` → `cannot`.
3. Remove HTML tags, URLs, and email addresses.
4. Remove punctuation, numbers, and other non-letter characters.
5. Collapse repeated whitespace and strip the result.
6. Store the result in a new `clean_text` column.
7. Remove stopwords and apply Porter stemming to create a `processed_text` column for modelling.

Negation words such as **not**, **no**, **never**, and **cannot** were deliberately kept in the stopword list because removing them would change the meaning of reviews.

```python
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = expand_contractions(text)
    text = re.sub(r"<[^>]+>", " ", text)                    # HTML tags
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)  # URLs / emails
    text = re.sub(r"[^a-z\s]", " ", text)                  # punctuation and numbers
    text = re.sub(r"\s+", " ", text)                       # repeated whitespace
    return text.strip()


def preprocess_text(text: str) -> str:
    tokens = clean_text(text).split()
    return " ".join(
        stemmer.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    )
```

NLTK stopwords are downloaded automatically if they are not already available, with a scikit-learn fallback if the download cannot be completed.

**Preprocessing effect:**

| Measure                  | Original text | After cleaning | After stopword removal + stemming |
| ------------------------ | ------------: | -------------: | --------------------------------: |
| Average words per review |          13.1 |           13.2 |                               6.8 |
| Unique words in corpus   |         7,349 |          5,078 |                             3,862 |
| Empty reviews            |             0 |              1 |                                 1 |

The vocabulary was reduced by approximately 47% after stopword removal and stemming, which lowers noise and the dimensionality of the later feature representation.

***

### Task 3 - Explore the Text Data

The exploratory analysis included:

* the overall positive/negative class distribution;

* the class distribution for each review source;

* random examples of positive and negative reviews;

* the most frequent words in the whole corpus;

* the most frequent words in each sentiment class.

**Class distribution by source:**

![Class distribution by review source](screenshots/01_class_distribution.png)

The dataset is well balanced, with 50.4% positive and 49.6% negative reviews. This means accuracy is a meaningful metric, although precision, recall, and F1 were also calculated.

**Frequent words by sentiment:**

![Top words in positive and negative reviews](screenshots/02_top_words_by_sentiment.png)

Words such as **great**, **good**, **love**, and **well** are strongly associated with positive reviews, while **bad**, **not**, **no**, and **worst** are common in negative reviews.

***

### Task 4 - Split the Dataset

The data was divided into 80% training data and 20% test data using a stratified split. Stratification preserves the positive/negative ratio in both subsets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)
```

| Split        | Reviews | Positive | Negative |
| ------------ | ------: | -------: | -------: |
| Training set |   2,184 |    1,100 |    1,084 |
| Test set     |     547 |      276 |      271 |

The test set was held back until evaluation and was not used during vectorizer fitting or model training.

***

### Task 5 - Create the Bag of Words Representation

A `CountVectorizer` was fitted only on the training text and then used to transform both the training and test sets:

```python
bow_vectorizer = CountVectorizer(
    max_features=10_000,
    ngram_range=(1, 2),
    min_df=2,
)

X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)
```

Unigrams and bigrams were included so that short phrases such as *not good* could be represented. `min_df=2` removed words that occurred in only one review.

**BOW matrix summary:**

| Item            |               Value |
| --------------- | ------------------: |
| Training matrix |       2,184 × 2,252 |
| Test matrix     |         547 × 2,252 |
| Sparsity        | 99.71% zero entries |

The vectorizer produced 2,252 useful features after the frequency filter, even though a maximum of 10,000 was allowed. The high sparsity is expected for short-text BOW representations.

***

### Task 6 - Train Machine-Learning Models

Two traditional classifiers were trained on the same BOW features:

1. **Logistic Regression** - a linear probabilistic classifier.
2. **Linear Support Vector Machine (Linear SVM)** - a linear classifier that is well suited to high-dimensional sparse text features.

```python
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1_000,
        random_state=RANDOM_STATE,
    ),
    "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
}

for name, model in models.items():
    model.fit(X_train_bow, y_train)
```

***

### Task 7 - Evaluate Model Performance

Each model was evaluated on the 547 held-out test reviews using accuracy, precision, recall, F1, and a confusion matrix.

```python
predictions = model.predict(X_test_bow)

accuracy_score(y_test, predictions)
precision_score(y_test, predictions)
recall_score(y_test, predictions)
f1_score(y_test, predictions)
```

**Model comparison:**

| Model                   |   Accuracy |  Precision |     Recall |         F1 |
| ----------------------- | ---------: | ---------: | ---------: | ---------: |
| **Logistic Regression** | **0.8282** | **0.8297** | **0.8297** | **0.8297** |
| Linear SVM              |     0.7989 |     0.7862 |     0.8261 |     0.8057 |

**Confusion matrices:**

![Confusion matrices for both models](screenshots/03_confusion_matrices.png)

| Model               | True negatives | False positives | False negatives | True positives |
| ------------------- | -------------: | --------------: | --------------: | -------------: |
| Logistic Regression |            224 |              47 |              47 |            229 |
| Linear SVM          |            209 |              62 |              48 |            228 |

Logistic Regression produced the best balance of precision and recall and was selected as the final model based on its higher F1 score.

**Most influential BOW features:**

![Most influential model coefficients](screenshots/04_model_coefficients.png)

The coefficients provide a simple interpretation of the model. Positive features such as *great*, *love*, and *perfect* push a review towards the positive class, while features such as *worst*, *bad*, and *disappoint* push it towards the negative class.

***

### Task 8 - Test the Model with New Sentences

A reusable prediction function applies the same `preprocess_text()` function and the already-fitted BOW vectorizer to new text. The vectorizer is only transformed, never refitted, so the feature space remains identical to the training data.

```python
def predict_sentiment(sentences, model=best_model, vectorizer=bow_vectorizer):
    prepared = [preprocess_text(sentence) for sentence in sentences]
    matrix = vectorizer.transform(prepared)
    predictions = model.predict(matrix)
    ...
```

**Predictions for unseen sentences:**

| New sentence                                                  | Predicted sentiment | Confidence |
| ------------------------------------------------------------- | ------------------- | ---------: |
| This product is absolutely amazing and works perfectly!       | Positive            |     0.9754 |
| Worst purchase ever. It broke after one day.                  | Negative            |     0.9593 |
| The movie was okay, not great, but not terrible.              | Negative            |     0.9245 |
| I would definitely recommend this to all my friends.          | Positive            |     0.9520 |
| The battery life is disappointing and the screen is very dim. | Negative            |     0.8625 |
| I do not like this product at all.                            | Negative            |     0.7271 |

The predictions were consistent with the intended meaning of all six sentences, including mixed wording such as *not great, but not terrible*.

***

### Extension - BOW versus TF-IDF

As an additional comparison, a TF-IDF representation was evaluated with Logistic Regression.

| Representation | Model               |   Accuracy |         F1 |
| -------------- | ------------------- | ---------: | ---------: |
| Bag of Words   | Logistic Regression | **0.8282** | **0.8297** |
| TF-IDF         | Logistic Regression |     0.8044 |     0.8065 |

For this dataset and configuration, raw BOW counts slightly outperformed TF-IDF.

***

## Results and Evidence

The notebook was executed from top to bottom and completed without errors. Evidence is provided through the executed notebook, the exported figures, the metric tables, and the model outputs above.

| Evidence                                    | Location                                                                                 |
| ------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Executed notebook with all code and outputs | [`notebooks/sentiment_analysis.ipynb`](notebooks/sentiment_analysis.ipynb)               |
| Class distribution chart                    | [`screenshots/01_class_distribution.png`](screenshots/01_class_distribution.png)         |
| Frequent-word charts                        | [`screenshots/02_top_words_by_sentiment.png`](screenshots/02_top_words_by_sentiment.png) |
| Confusion matrices                          | [`screenshots/03_confusion_matrices.png`](screenshots/03_confusion_matrices.png)         |
| Model coefficient chart                     | [`screenshots/04_model_coefficients.png`](screenshots/04_model_coefficients.png)         |

**Key results:**

* The final dataset contained 2,731 reviews after removing 17 duplicates.

* The BOW representation contained 2,252 features and was 99.71% sparse.

* Logistic Regression achieved the best test performance: **82.82% accuracy** and **0.8297 F1**.

* The Linear SVM achieved 79.89% accuracy and 0.8057 F1.

* The new-sentence predictions matched the intended sentiment in all six examples.

* BOW slightly outperformed TF-IDF in the extension comparison.

***

## Observations

1. **Preprocessing had a substantial effect on the vocabulary.** Cleaning removed inconsistent characters, while stopword removal and stemming reduced the average review length from 13.1 to 6.8 words and the vocabulary from 7,349 to 3,862 unique words.

2. **The dataset was well balanced.** Positive and negative reviews were almost equal (50.4% versus 49.6%), so the high accuracy was not caused by a class imbalance.

3. **Negation handling was important.** Standard stopword removal would delete words such as *not*, *no*, and *never*, which are essential for sentiment. These words were retained and contractions were expanded before cleaning. This helped phrases such as *I do not like this product* to be classified as negative.

4. **Word frequency alone does not separate the classes.** The word *not* appeared frequently in both positive and negative reviews, although it was much more common in negative text. The classifier therefore relied on combinations of words and bigrams rather than a single keyword.

5. **Logistic Regression outperformed Linear SVM on this dataset.** Logistic Regression achieved a better balance between false positives and false negatives: 47 errors in each direction, compared with 62 false positives and 48 false negatives for the SVM.

6. **Some errors are unavoidable with BOW.** Sarcasm, mixed opinions, very short reviews, and reviews that discuss both positive and negative aspects are difficult when word order and context are ignored. For example, the sentence *The movie was okay, not great, but not terrible* is genuinely ambiguous.

7. **The path to the dataset was initially inconsistent.** The files were stored in a nested `dataset/dataset` folder. A directory resolver was added so the notebook works whether it is launched from the repository root, the lab directory, or the notebook directory.

8. **NLTK resources were not guaranteed to be installed.** The notebook attempts to download the stopword corpus and falls back to scikit-learn's stopword list if the download is unavailable.

9. **TF-IDF did not improve performance here.** BOW achieved a slightly higher F1 score (0.8297 versus 0.8065), suggesting that raw frequency information was sufficient for these short reviews.

***

## Learning Outcomes

After completing this laboratory activity, I gained practical experience in:

* loading, combining, and validating multiple text datasets with pandas;

* performing text normalisation, punctuation removal, contraction expansion, stopword removal, and stemming;

* preserving sentiment-bearing negation words during preprocessing;

* exploring text data through class distributions, examples, and frequency charts;

* creating a leakage-free train-test split using stratification;

* converting text into a sparse Bag of Words matrix with unigrams and bigrams;

* training and comparing Logistic Regression and Linear SVM classifiers;

* evaluating classifiers with accuracy, precision, recall, F1, and confusion matrices;

* interpreting model coefficients to understand which words influence predictions;

* applying a trained NLP pipeline to unseen sentences;

* recognising the limitations of BOW representations, particularly the loss of word order and context.

These skills provide the foundation for the later laboratories on transformers, fine-tuning, retrieval-augmented generation, and AI agents.

***
