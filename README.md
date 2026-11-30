# Toxic Comment Classification (NLP)

## Goal
Build a simple NLP pipeline that cleans text comments and classifies them as
**toxic (1)** or **not toxic (0)**.

## Dataset
`toxic_comments_nlp_5000_synthetic.csv`, a **synthetic** dataset of 5,000 comments.

| Column | Meaning |
|---|---|
| `comment_id` | Unique ID of the comment |
| `comment_text` | The comment text |
| `toxic` | Label: 1 = toxic, 0 = not toxic |

- 6 empty comments were removed, leaving **4,994 comments**.
- No duplicate rows.
- Class balance: **3,495 not toxic (70%)** and **1,499 toxic (30%)**.

## Steps in the notebook
1. **Explore the dataset:** shape, data types, missing values, duplicates, class balance chart.
2. **Text preprocessing:** lowercase, expand contractions (`don't` → `do not`), remove URLs,
   HTML tags, numbers, punctuation and extra spaces.
3. **Tokenization:** sentence and word tokenization with NLTK.
4. **Stop-word removal:** NLTK English stop words.
5. **Stemming and lemmatization:** Porter, Lancaster and Snowball stemmers, and the WordNet
   lemmatizer, compared side by side.
6. **Feature engineering:** Bag of Words and TF-IDF.
7. **Model building:** TF-IDF + **Multinomial Naive Bayes**, 80/20 stratified train/test
   split (`random_state=42`).

## Results (test set, 999 comments)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 99.9% | 1.00 | 1.00 | 1.00 |

The confusion matrix is shown at the end of the notebook.

**Note:** the score is very high because the dataset is synthetic. It uses a small vocabulary
(only 189 different words after cleaning) and repeats sentence patterns. On real comments the
accuracy would be much lower.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk contractions
```
Then open `koteswara_rao_toxic_assignment.ipynb` in Jupyter or VS Code and run all cells from top to
bottom. The CSV file must be in the same folder. The NLTK data (`punkt_tab`, `stopwords`, `wordnet`,
`omw-1.4`) is downloaded by the notebook.

## Project structure
```
koteswara_rao_toxic_assignment.ipynb   the notebook (all 7 tasks)
toxic_comments_nlp_5000_synthetic.csv  the dataset
README.md                              this file
```
