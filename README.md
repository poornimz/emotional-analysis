# Emotion Classification Dataset & Pipeline

## Overview
This repository contains a multi-class emotion classification project built on a collection of **15,000+ text samples** split across three CSV files (`train.csv`, `val.csv`, and `test.csv`). Each record consists of an English text snippet (primarily short personal reflections and social media/blog excerpts) paired with a numeric sentiment/emotion label (`0` through `5`).

---

## Dataset Structure

Each CSV file follows an identical two-column schema:

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `text` | `string` | Lowercased, punctuation-stripped English text expressing an emotional state. |
| `label` | `integer` | Categorical emotion class encoded from `0` to `5`. |

### Emotion Label Mapping
Based on the linguistic patterns across the dataset, the numeric labels correspond to six primary emotion categories:

* **`0` — Sadness:** Expressions of grief, loneliness, disappointment, guilt, and feeling low (e.g., *"im feeling quite sad and sorry for myself"*).
* **`1` — Joy:** Expressions of happiness, gratitude, pride, excitement, and contentment (e.g., *"i love this song and it always makes me feel happy"*).
* **`2` — Love:** Expressions of affection, caring, devotion, longing, and warmth toward others (e.g., *"i feel so much love for him and he is so supportive"*).
* **`3` — Anger:** Expressions of frustration, irritation, resentment, bitterness, and outrage (e.g., *"i am just feeling cranky and blue"*).
* **`4` — Fear:** Expressions of anxiety, nervousness, insecurity, paranoia, and apprehension (e.g., *"i was feeling frightened to the core"*).
* **`5` — Surprise:** Expressions of shock, amazement, awe, and unexpected realization (e.g., *"i feel amazed when i saw the final result"*).

### Dataset Splits
The data is organized into three separate files to support a standard machine learning workflow:
1. **Training Set (`file 1`):** Used to fit the model and learn vocabulary-to-emotion associations.
2. **Validation Set (`file 2`):** Used for hyperparameter tuning, feature selection, and preventing overfitting during training.
3. **Test Set (`file 3`):** Used as an unseen holdout set to evaluate final model generalization and class-level performance.

---

## Why 15,000+ Rows Matter for This Task

Working with a dataset of over 15,000 labeled rows provides significant advantages for Natural Language Processing (NLP) and emotion classification:

* **Capturing Nuance and Synonyms:** Emotions are expressed in diverse ways. Over 15,000 samples allow models to learn that words like *"morose"*, *"gloomy"*, *"listless"*, and *"heartbroken"* all map to **Sadness (`0`)**, while *"irate"*, *"petty"*, *"agitated"*, and *"bitter"* map to **Anger (`3`)**.
* **Disambiguating Context-Dependent Words:** Certain words appear across multiple emotions depending on context (e.g., *"overwhelmed"* appears in both **Fear (`4`)** and **Surprise (`5`)**; *"feeling hot"* appears in both **Love (`2`)** and **Anger (`3`)**). A larger sample size gives sequence models and transformers enough surrounding context to distinguish these meanings accurately.
* **Mitigating Class Imbalance:** Emotion datasets naturally skew toward dominant emotions like Joy (`1`) and Sadness (`0`), while Surprise (`5`) and Love (`2`) occur less frequently. Having 15,000+ total rows ensures that even minority classes have hundreds of distinct training examples, enabling reliable precision and recall without severe underfitting.
* **Supporting Deep Learning & Fine-Tuning:** While traditional models (TF-IDF + Logistic Regression/SVM) perform well on a few thousand rows, 15,000+ rows provide sufficient data volume to effectively fine-tune pre-trained language models (such as DistilBERT, RoBERTa, or DeBERTa) without rapidly memorizing the training set.
* **Robust Out-of-Vocabulary Handling:** Informal text, slang, typos, and domain-specific phrasing present in user-generated posts require broad lexical coverage so the model generalizes well to unseen test inputs.

---

## Quick Start

```python
import pandas as pd

# Load dataset splits
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
test_df = pd.read_csv("test.csv")

# Inspect class distribution
print("Training set shape:", train_df.shape)
print(train_df["label"].value_counts().sort_index())
