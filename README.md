# Semantic-Quora

> Can two totally different sentences be asking the exact same thing? Yeah, probably. This project figures out how.

If you've ever typed a question into Quora and thought *"someone has definitely asked this before, just... differently"* - you're right. That's the whole problem this repo tackles: teaching a model to look at two questions worded nothing alike and go **"yep, same question."**

🔗 **Poke at the live demo:** [semantic-quora-1.onrender.com](https://semantic-quora-1.onrender.com)

---

## So what's actually going on here?

Quora has millions of questions, and a huge chunk of them are duplicates in disguise. "How do I learn Python fast?" and "What's the quickest way to pick up Python?" are the same question wearing different clothes. This project is a journey from *"let's poke at the data and see what's there"* → *"let's build some baseline features"* → *"let's get fancy with preprocessing and smarter features"* → *"let's actually ship something you can play with."*

No deep learning magic, no black-box transformers here - this is good old fashioned feature engineering and bag-of-words done right, which honestly makes it a great repo to actually *learn from* rather than just admire.

---

## 🗂️ What's in the repo

```
Semantic-Quora/
├── EDA.ipynb                                          # Digging through the data before touching a single model
├── basic-features.ipynb                               # First pass: simple, honest features
├── bow-with-preprocessing-and-advanced-features.ipynb  # The glow-up: cleaner text + smarter features
├── train.csv                                           # The Quora question pairs, raw and ready
├── streamlit/                                          # The app that turns all this into something clickable
├── LICENSE                                             # MIT — do what you want, just don't sue me
└── README.md                                           
```

---

## 🔬 The journey, notebook by notebook

**1. `EDA.ipynb` - Getting to know the data**
Before building anything, it's worth staring at the dataset for a while. This is where the class balance, question lengths, common words, and general "vibe" of duplicate vs. non-duplicate questions get uncovered.

**2. `basic-features.ipynb` - Keep it simple, stupid**
A solid baseline built from features you could explain to your grandma: word overlap, question length, how many words two questions share. Simple features, surprisingly decent signal.

**3. `bow-with-preprocessing-and-advanced-features.ipynb` - Leveling up**
Text gets cleaned, tokenized, and stripped of noise. Then the features get smarter - fuzzy matching, TF-IDF flavored similarity, and a proper bag-of-words model trying to actually understand what's being asked.

**4. `streamlit/` - Making it real**
All that modeling is nice, but nobody wants to run a notebook to test one question pair. So there's a Streamlit app - type in two questions, hit go, get an answer. Deployed on Render so anyone can try it without touching a single line of code.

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
```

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

## 📊 The dataset

Built on the classic [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) dataset - thousands of real question pairs, each labeled duplicate or not. It's one of the go to datasets for anyone learning semantic similarity, and a genuinely fun one to dig into.

---

## 📄 License

MIT. Fork it, break it, learn from it, improve it - just keep the license around.

---

## Author

[Apoo3va](https://github.com/Apoo3va) — if this helped you understand semantic similarity a little better, a ⭐ on the repo goes a long way.
