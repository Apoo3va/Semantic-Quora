# Semantic-Quora

> Can two totally different sentences be asking the exact same thing? Yeah, probably. This project figures out how.

If you've ever typed a question into Quora and thought *"someone has definitely asked this before, just... differently"* - you're right. That's the whole problem this repo tackles: teaching a model to look at two questions worded nothing alike and go **"yep, same question."**

🔗 **Live demo:** [semantic-quora-1.onrender.com](https://semantic-quora-1.onrender.com)
*(hosted on a free Render instance, so the first load can take a few seconds to wake up)*

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-compared-green)
![Streamlit](https://img.shields.io/badge/Streamlit-live%20app-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Table of contents

- [The problem](#-the-problem)
- [The data](#-the-data)
- [Results at a glance](#-results-at-a-glance)
- [What's in the repo](#️-whats-in-the-repo)
- [The journey, notebook by notebook](#-the-journey-notebook-by-notebook)
- [How the app makes a prediction](#-how-the-app-makes-a-prediction)
- [Try it yourself](#-try-it-yourself)
- [Tech stack](#️-tech-stack)
- [Honest limitations](#️-honest-limitations)
- [What could come next](#-what-could-come-next)
- [License](#-license)

---

## 🧩 The problem

Quora has millions of questions, and a huge chunk of them are duplicates in disguise. "How do I learn Python fast?" and "What's the quickest way to pick up Python?" are the same question wearing different clothes.

Spotting these matters: duplicates split answers across many pages, waste writers' time, and make it harder for readers to find the one good answer. So the task here is a **binary classification** problem: given two questions, predict whether they mean the same thing.

This project is a journey from *"let's poke at the data and see what's there"* → *"let's build a bag-of-words baseline"* → *"let's add simple features"* → *"let's get fancy with preprocessing and smarter features"* → *"let's actually ship something you can play with."*

No deep learning magic, no black-box transformers here - this is good old fashioned feature engineering and bag-of-words done right, which honestly makes it a great repo to actually *learn from* rather than just admire.

---

## 📦 The data

### Dataset card

Built on the classic [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) dataset from Kaggle. The raw file is `train.csv` in this repo.

| Property | Value |
|----------|-------|
| Rows (question pairs) | **404,290** |
| Columns | 6 |
| Unique questions | **537,933** |
| Duplicate pairs (`is_duplicate = 1`) | 149,263 (**36.9%**) |
| Non-duplicate pairs (`is_duplicate = 0`) | 255,027 (**63.1%**) |
| Rows with a missing question | 3 (1 in `question1`, 2 in `question2`), all labeled non-duplicate |
| Fully duplicated rows | 0 |
| Pairs where both questions are identical text | 0 |

### Schema

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Row ID of the question pair |
| `qid1` | int | Unique ID of question 1 |
| `qid2` | int | Unique ID of question 2 |
| `question1` | text | Full text of the first question |
| `question2` | text | Full text of the second question |
| `is_duplicate` | int | **Target label:** `1` if the two questions mean the same thing, else `0` |

### What the pairs look like

**Duplicate pairs (label = 1)**

| Question 1 | Question 2 |
|------------|------------|
| Why is mumbai called the city of dreams? | Why Mumbai is called 'city of dreams'? |
| How do you become a financial analyst at Google.? | How can I become a financial analyst at google? |
| If you were the absolute monarch of the world for a day, what changes would you make on planet Earth? | If you were to have the power to change anything in this world one day, what would you change? Why? |

**Non-duplicate pairs (label = 0)**

| Question 1 | Question 2 |
|------------|------------|
| What is the corporate culture like at Masonite International? How is the culture different than other companies? | What is the corporate culture like at Power Solutions International? How is the culture different than other companies? |
| What does P.S. really mean? | What does A2A and FYI mean? |
| Is there Watch Dogs 2? | What do people think of Watch Dogs 2? |

Notice the first non-duplicate example: the two questions share almost every word but ask about different companies. These "hard negatives" are exactly why word overlap alone isn't enough, and why this task is harder than it first looks.

### How the data is structured

- **Questions are reused.** The 404,290 pairs contain 808,580 question slots but only **537,933 unique questions**. **111,780** questions appear in more than one pair, and the most reused question appears in **157** pairs.
- **Classes are imbalanced.** A model that always answers "not duplicate" would already be right about 63% of the time, so any real model has to clearly beat that.
- **Question length.** Most questions are short, with a few very long outliers.

| | Characters (mean / median / max) | Words (mean / median / max) |
|---|:---:|:---:|
| `question1` | 59.5 / 52 / 623 | 10.9 / 10 / 125 |
| `question2` | 60.1 / 51 / 1,169 | 11.2 / 10 / 237 |

### What separates duplicates from non-duplicates

Simple statistics already show a signal, which is why hand-built features work:

| Measure | Duplicate pairs | Non-duplicate pairs |
|---------|:---------------:|:-------------------:|
| Average characters in `question1` | 52.8 | 63.5 |
| Average characters in `question2` | 52.9 | 64.3 |
| Average shared words per pair* | 5.45 | 3.96 |

\*Computed on lowercased raw text, before preprocessing.

Duplicate pairs tend to be **shorter** and **share more words**, which is the pattern the engineered features are built to capture.

### Data used for modeling

| Step | Detail |
|------|--------|
| Sample | **30,000 pairs**, randomly sampled from the 404,290 |
| Split | **80% train / 20% test**, so 24,000 training pairs and **6,000 test pairs** |
| Model input | **1,022 columns**: 22 engineered features + 500 bag-of-words columns for each question |
| Final modeling table | 30,000 rows x 1,023 columns (the 1,022 inputs plus the `is_duplicate` label) |
| Test set composition | 3,812 non-duplicate and 2,188 duplicate pairs |

### Cleaning before modeling

Every question goes through the same cleaning steps, in both the notebook and the app (everything is lowercased first):

| Step | Raw question | After cleaning |
|------|--------------|----------------|
| Currency symbols to words and large numbers shortened | What's the best way to invest $5,000 in the stock market? | what s the best way to invest dollar 5k in the stock market |
| Percent sign to word | Is a 50% pay raise realistic? | is a 50 percent pay raise realistic |
| Punctuation and quotes removed | Why Mumbai is called 'city of dreams'? | why mumbai is called city of dreams |
| Math and HTML markup stripped | Find the remainder when [math]23^{24}[/math] is divided by 24,23? | find the remainder when 23 24 math is divided by 24 23 |

Other replacements: `₹` → rupee, `€` → euro, `@` → at, `1,000,000` → `1m`, `1,000,000,000` → `1b`.

---

## 📈 Results at a glance

Each notebook adds something, and accuracy climbs with it. All models were trained on the **30,000-pair sample** using an **80/20 train-test split**, and scored on the held-out 6,000 test pairs.

| Stage | Notebook | What's added | Random Forest | XGBoost |
|:-----:|----------|--------------|:-------------:|:-------:|
| 1 | `only_bow.ipynb` | Bag-of-words only (3,000 words per question) | 74.80% | 73.65% |
| 2 | `basic-features.ipynb` | + simple overlap and length features | 76.80% | 76.25% |
| 3 | `bow-with-preprocessing-and-advanced-features.ipynb` | + text preprocessing, token, length and fuzzy features (500 words per question) | **78.65%** | **78.92%** |

**Takeaways**
- Hand-built features beat raw bag-of-words: accuracy rose about **4 points** from stage 1 to stage 3.
- Better features helped more than a fancier model. Random Forest and XGBoost finish within half a point of each other.
- The deployed app uses the **Random Forest** model from stage 3.

### Error breakdown (stage 3)

Confusion matrices on the 6,000 test pairs (rows = actual, columns = predicted):

| Random Forest | Predicted not duplicate | Predicted duplicate |
|---------------|:-----------------------:|:-------------------:|
| **Actually not duplicate** | 3,243 | 569 |
| **Actually duplicate** | 712 | 1,476 |

| XGBoost | Predicted not duplicate | Predicted duplicate |
|---------|:-----------------------:|:-------------------:|
| **Actually not duplicate** | 3,208 | 604 |
| **Actually duplicate** | 661 | 1,527 |

Metrics for the **duplicate** class, calculated from the matrices above:

| Model | Accuracy | Precision | Recall | F1 |
|-------|:--------:|:---------:|:------:|:--:|
| Random Forest | 78.65% | 72.2% | 67.5% | 69.7% |
| XGBoost | 78.92% | 71.7% | 69.8% | 70.7% |

In plain words: when the model says "duplicate" it's right about 7 times in 10, and it finds roughly two thirds to 70% of the true duplicates. Paraphrases with little word overlap are the ones it misses.

---

## 🗂️ What's in the repo

```
Semantic-Quora/
├── EDA.ipynb                                           # Digging through the data before touching a model
├── only_bow.ipynb                                      # Baseline: bag-of-words and nothing else
├── basic-features.ipynb                                # First pass: simple, honest features
├── bow-with-preprocessing-and-advanced-features.ipynb  # The glow-up: cleaner text + smarter features
├── train.csv                                           # Quora Question Pairs (404,290 pairs)
├── requirements.txt                                    # Python dependencies
├── streamlit/                                          # The app that makes it all clickable
│   ├── app.py                                          # Streamlit app + preprocessing and feature code
│   ├── model.pkl                                       # Trained Random Forest
│   └── cv.pkl                                          # Fitted CountVectorizer
├── LICENSE                                             # MIT - do what you want, just don't sue me
└── README.md
```

---

## 🔬 The journey, notebook by notebook

### 1. `EDA.ipynb` - Getting to know the data

Before building anything, it's worth staring at the dataset for a while. This notebook checks the shape of the data, the class balance, missing values (3 rows) and duplicated rows (none), and looks at question lengths, common words and the general "vibe" of duplicate vs. non-duplicate pairs. All the numbers in [The data](#-the-data) section come from this kind of analysis.

### 2. `only_bow.ipynb` - The baseline

Just a `CountVectorizer` on both questions (3,000 words each), fed straight into Random Forest and XGBoost. No cleverness, which is the point: it gives every later improvement something honest to be measured against.

### 3. `basic-features.ipynb` - Keep it simple, stupid

A solid step up using features you could explain to your grandma: how long each question is, how many words two questions share, and what fraction of all words are shared. Simple features, surprisingly decent signal.

### 4. `bow-with-preprocessing-and-advanced-features.ipynb` - Leveling up

Text gets cleaned and standardized (see [Cleaning before modeling](#cleaning-before-modeling)), then the features get smarter. This notebook also visualizes the data in 3D with t-SNE and compares the two models using confusion matrices.

**22 engineered features per question pair:**

| Group | Count | Features |
|-------|:-----:|----------|
| Basic | 7 | Length of each question (characters and words), common words, total words, word share |
| Token | 8 | Shared non-stopword, stopword and token ratios (min and max versions), first-word match, last-word match |
| Length | 3 | Absolute length difference, mean length, longest common substring ratio |
| Fuzzy | 4 | FuzzyWuzzy `QRatio`, `partial_ratio`, `token_sort_ratio`, `token_set_ratio` |

These sit alongside bag-of-words vectors (500 words per question), giving the model **1,022 inputs** per question pair.

### 5. `streamlit/` - Making it real

All that modeling is nice, but nobody wants to run a notebook to test one question pair. So there's a Streamlit app: type in two questions, hit **Check**, and get an answer. It's deployed on Render so anyone can try it without touching a single line of code.

---

## 🤖 How the app makes a prediction

```
Question 1 ─┐
            ├─► Preprocess ─► 22 engineered features ─┐
Question 2 ─┘                                          ├─► Random Forest ─► Duplicate / Not duplicate
                  Bag-of-words (500 words x 2) ────────┘                    + confidence score
```

1. Both questions are cleaned with the same preprocessing used in the final notebook.
2. The app computes the 22 features and the bag-of-words vectors for each question.
3. The Random Forest returns a verdict plus a **confidence score** (the model's predicted probability that the pair is a duplicate).

Using identical preprocessing in the notebook and the app keeps training and prediction consistent.

---

## 🚀 Try it yourself

### Clone it
```bash
git clone https://github.com/Apoo3va/Semantic-Quora.git
cd Semantic-Quora
```

### Install the stuff
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```
The second line downloads NLTK's stopword list, which the app and notebooks need.

### Explore the notebooks
```bash
jupyter notebook
```
Start with `EDA.ipynb` if you want the full story, or jump straight to the advanced features notebook if you're impatient (no judgment).

### Or just run the app
```bash
cd streamlit
streamlit run app.py
```
Type two questions. See if the model agrees they're the same thing. Feel a small sense of wonder.

---

## 🛠️ Tech stack

| Area | Tools |
|------|-------|
| Language | Python |
| Data | Pandas, NumPy |
| Modeling | Scikit-learn (Random Forest, CountVectorizer), XGBoost |
| NLP and text | NLTK (stopwords), BeautifulSoup, FuzzyWuzzy |
| Visualization | Plotly, t-SNE |
| App and deployment | Streamlit, Render |

---

## ⚠️ Honest limitations

- Models were trained on a **30K-pair sample**, not all 404K pairs, to keep experiments fast.
- Bag-of-words and hand-built features capture **word overlap, not deep meaning**, so paraphrases that share almost no words can still fool the model.
- The results come from **one random split**, so numbers may shift by a point or so on a different split.
- The stage 1 baseline used an unseeded random sample, so it isn't on exactly the same 30K pairs as stages 2 and 3. Treat the stage 1 vs. stage 3 gap as approximate.
- Small preprocessing quirks remain: apostrophes split contractions (`what's` becomes `what s`), and the closing `[/math]` tag leaves a stray `math` token.

## 🔭 What could come next

- Train on the full 404K pairs
- Tune hyperparameters and try cross-validation
- Try TF-IDF weighting or sentence embeddings to catch true paraphrases
- Fix the contraction and `[/math]` quirks in preprocessing
- Add a small set of example question pairs to the app for quick testing

---

## 📄 License

MIT. Fork it, break it, learn from it, improve it - just keep the license around.

---

## Author

[Apoo3va](https://github.com/Apoo3va) - if this helped you understand semantic similarity a little better, a ⭐ on the repo goes a long way.
