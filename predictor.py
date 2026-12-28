"""Inference logic for NextWord AI (no UI code here)."""
import pickle
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE = Path(__file__).parent


def load_artifacts():
    paths = [BASE / n for n in ("lstm_model.h5", "tokenizer.pkl", "max_len.pkl")]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files next to app.py: " + ", ".join(missing))
    model = load_model(paths[0], compile=False)
    # Only unpickle files you created yourself.
    with paths[1].open("rb") as f:
        tokenizer = pickle.load(f)
    with paths[2].open("rb") as f:
        max_len = pickle.load(f)
    return model, tokenizer, int(max_len)


def unknown_words(text, tokenizer):
    """Words the model will silently ignore."""
    table = str.maketrans({c: " " for c in tokenizer.filters})
    limit = tokenizer.num_words or float("inf")
    return [w for w in text.lower().translate(table).split()
            if tokenizer.word_index.get(w, limit) >= limit]


def predict_words(text, n_words, model, tokenizer, max_len, variety=False):
    """Return the predicted words. variety=True samples from the top 5."""
    length = model.input_shape[1] or max_len
    tokens = tokenizer.texts_to_sequences([text])[0]
    if not tokens:
        raise ValueError("The model doesn't know any of these words. Try common English words.")
    rng = np.random.default_rng()
    words = []
    for _ in range(n_words):
        x = pad_sequences([tokens], maxlen=length, padding="pre", truncating="pre")
        probs = np.array(model(x, training=False)[0], dtype="float64")
        probs[0] = 0  # index 0 is padding, not a word
        if variety:
            top = np.argsort(probs)[-5:]
            index = int(rng.choice(top, p=probs[top] / probs[top].sum()))
        else:
            index = int(probs.argmax())
        word = tokenizer.index_word.get(index)
        if not word:
            break
        words.append(word)
        tokens.append(index)
    return words
