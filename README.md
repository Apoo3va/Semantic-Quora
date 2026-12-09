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
- [Results at a glance](#-results-at-a-glance)
- [What's in the repo](#️-whats-in-the-repo)
- [The journey, notebook by notebook](#-the-journey-notebook-by-notebook)
- [How the app makes a prediction](#-how-the-app-makes-a-prediction)
- [Try it yourself](#-try-it-yourself)
- [Tech stack](#️-tech-stack)
- [Honest limitations](#️-honest-limitations)
- [What could come next](#-what-could-come-next)
- [The dataset](#-the-dataset)
- [License](#-license)

---

## 🧩 The problem

Quora has millions of questions, and a huge chunk of them are duplicates in disguise. "How do I learn Python fast?" and "What's the quickest way to pick up Python?" are the same question wearing different clothes.

Spotting these matters: duplicates split answers across many pages, waste writers' time, and make it harder for readers to find the one good answer. So the task here is a **binary classification** problem: given two questions, predict whether they mean the same thing.

This project is a journey from *"let's poke at the data and see what's there"* → *"let's build a bag-of-words baseline"* → *"let's add simple features"* → *"let's get fancy with preprocessing and smarter features"* → *"let's actually ship something you can play with."*

No deep learning magic, no black-box transformers here - this is good old fashioned feature engineering and bag-of-words done right, which honestly makes it a great repo to actually *learn from* rather than just admire.

---

## 📈 Results at a glance

Each notebook adds something, and accuracy climbs with it. All models were trained on a **30,000-pair random sample** of the full dataset, using an **80/20 train-test split**.

| Stage | Notebook | What's added | Random Forest | XGBoost |
|:-----:|----------|--------------|:-------------:|:-------:|
| 1 | `only_bow.ipynb` | Bag-of-words only (3,000 words per question) | 74.80% | 73.65% |
| 2 | `basic-features.ipynb` | + simple overlap and length features | 76.80% | 76.25% |
| 3 | `bow-with-preprocessing-and-advanced-features.ipynb` | + text preprocessing, token, length and fuzzy features (500 words per question) | **78.65%** | **78.92%** |

**Takeaways**
- Hand-built features beat raw bag-of-words: accuracy rose about **4 points** from stage 1 to stage 3.
- Better features helped more than a fancier model. Random Forest and XGBoost finish within half a point of each other.
- The deployed app uses the **Random Forest** model from stage 3.

The metric is accuracy on the held-out 20% of the sample.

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

Before building anything, it's worth staring at the dataset for a while. This notebook uncovers:

- **Size:** 404,290 labeled question pairs
- **Class balance:** about 37% duplicates and 63% non-duplicates, so a model that always says "not duplicate" would already score about 63%
- **Data quality:** 3 questions with missing text, and no fully duplicated rows
- **Text patterns:** question lengths, common words, and the general "vibe" of duplicate vs. non-duplicate pairs

### 2. `only_bow.ipynb` - The baseline

Just a `CountVectorizer` on both questions, fed straight into Random Forest and XGBoost. No cleverness, which is the point: it gives every later improvement something honest to be measured against.

### 3. `basic-features.ipynb` - Keep it simple, stupid

A solid step up using features you could explain to your grandma: how long each question is, how many words two questions share, and what fraction of all words are shared. Simple features, surprisingly decent signal.

### 4. `bow-with-preprocessing-and-advanced-features.ipynb` - Leveling up

Text gets cleaned and standardized, then the features get smarter. This notebook also visualizes the data in 3D with t-SNE and compares the two models using confusion matrices.

**Preprocessing** (everything is lowercased first):

- Symbols become words (`%` → percent, `$` → dollar, `₹` → rupee, `€` → euro, `@` → at)
- Large numbers are normalized (`1,000` → `1k`, `1,000,000` → `1m`, `1,000,000,000` → `1b`)
- HTML tags and `[math]` markup are stripped
- Special characters are removed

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
- **Accuracy is the only reported metric** so far, so precision, recall and F1 are still to come.
- The results are on one random split, so numbers may shift by a point or so on a different split.

## 🔭 What could come next

- Train on the full 404K pairs
- Report F1, precision and recall, and tune hyperparameters
- Try TF-IDF weighting or sentence embeddings to catch true paraphrases
- Add a small set of example question pairs to the app for quick testing

---

## 📊 The dataset

Built on the classic [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) dataset: **404,290** real question pairs, each labeled duplicate or not. It's one of the go-to datasets for anyone learning semantic similarity, and a genuinely fun one to dig into.

---

## 📄 License

MIT. Fork it, break it, learn from it, improve it - just keep the license around.

---

## Author

[Apoo3va](https://github.com/Apoo3va) - if this helped you understand semantic similarity a little better, a ⭐ on the repo goes a long way.
