import streamlit as st
import pickle, re, numpy as np
from bs4 import BeautifulSoup
from fuzzywuzzy import fuzz
import distance
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

model = pickle.load(open('model.pkl', 'rb'))
cv = pickle.load(open('cv.pkl', 'rb'))
STOP_WORDS = set(stopwords.words('english'))

def preprocess(q):
    q = str(q).lower().strip()
    q = q.replace('%', ' percent').replace('$', ' dollar ').replace('₹',' rupee ').replace('€',' euro ').replace('@',' at ')
    q = q.replace('[math]', '')
    q = q.replace(',000,000,000 ', 'b ').replace(',000,000 ', 'm ').replace(',000 ', 'k ')
    q = re.sub(r'([0-9]+)000000000', r'\1b', q)
    q = re.sub(r'([0-9]+)000000', r'\1m', q)
    q = re.sub(r'([0-9]+)000', r'\1k', q)
    q = BeautifulSoup(q, "html.parser").get_text()
    q = re.sub(re.compile(r'\W'), ' ', q).strip()
    return q

def common_words(q1, q2):
    return len(set(q1.split()) & set(q2.split()))

def total_words(q1, q2):
    return len(set(q1.split())) + len(set(q2.split()))

def token_features(q1, q2):
    SAFE_DIV = 0.0001
    f = [0.0]*8
    t1, t2 = q1.split(), q2.split()
    if not t1 or not t2:
        return f
    w1 = {w for w in t1 if w not in STOP_WORDS}; w2 = {w for w in t2 if w not in STOP_WORDS}
    s1 = {w for w in t1 if w in STOP_WORDS}; s2 = {w for w in t2 if w in STOP_WORDS}
    cw = len(w1 & w2); cs = len(s1 & s2); ct = len(set(t1) & set(t2))
    f[0] = cw / (min(len(w1), len(w2)) + SAFE_DIV)
    f[1] = cw / (max(len(w1), len(w2)) + SAFE_DIV)
    f[2] = cs / (min(len(s1), len(s2)) + SAFE_DIV)
    f[3] = cs / (max(len(s1), len(s2)) + SAFE_DIV)
    f[4] = ct / (min(len(t1), len(t2)) + SAFE_DIV)
    f[5] = ct / (max(len(t1), len(t2)) + SAFE_DIV)
    f[6] = int(t1[-1] == t2[-1])
    f[7] = int(t1[0] == t2[0])
    return f

def length_features(q1, q2):
    f = [0.0]*3
    t1, t2 = q1.split(), q2.split()
    if not t1 or not t2:
        return f
    f[0] = abs(len(t1) - len(t2))
    f[1] = (len(t1) + len(t2)) / 2
    strs = list(distance.lcsubstrings(q1, q2))
    f[2] = len(strs[0]) / (min(len(q1), len(q2)) + 1)
    return f

def fuzzy_features(q1, q2):
    return [fuzz.QRatio(q1, q2), fuzz.partial_ratio(q1, q2),
            fuzz.token_sort_ratio(q1, q2), fuzz.token_set_ratio(q1, q2)]

def query_point_creator(q1, q2):
    q1, q2 = preprocess(q1), preprocess(q2)
    iq = [len(q1), len(q2), len(q1.split(' ')), len(q2.split(' ')),
          common_words(q1, q2), total_words(q1, q2),
          round(common_words(q1, q2) / total_words(q1, q2), 2)]
    iq.extend(token_features(q1, q2))
    iq.extend(length_features(q1, q2))
    iq.extend(fuzzy_features(q1, q2))
    q1_bow = cv.transform([q1]).toarray()
    q2_bow = cv.transform([q2]).toarray()
    return np.hstack((np.array(iq).reshape(1, 22), q1_bow, q2_bow))

st.title("Quora Duplicate Question Detector")
q1 = st.text_input("Question 1")
q2 = st.text_input("Question 2")

if st.button("Check"):
    if q1 and q2:
        x = query_point_creator(q1, q2)
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0][1]
        label = "Duplicate✅" if pred == 1 else "Not duplicate❌"
        st.subheader(label)
        st.write(f"Confidence: {proba:.2%}")
    else:
        st.warning("Enter both questions.")

