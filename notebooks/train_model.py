
import warnings
warnings.filterwarnings("ignore")

import os
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping


# ==========================================================
# Create Models Folder
# ==========================================================

os.makedirs("../models", exist_ok=True)


# ==========================================================
# Load Dataset
# ==========================================================

print("Loading dataset...")

df = pd.read_csv("../data/train.csv")

print("Dataset Shape:", df.shape)


# ==========================================================
# Features and Labels
# ==========================================================

X = df["comment_text"].astype(str)

target_cols = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

y = df[target_cols]


# ==========================================================
# Train Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Size:", len(X_train))
print("Test Size:", len(X_test))


# ==========================================================
# Tokenization
# ==========================================================

MAX_WORDS = 10000
MAX_LEN = 100

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Tokenization Completed")

print("X_train shape:", X_train_pad.shape)
print("X_test shape:", X_test_pad.shape)
print("Y_train shape:", y_train.shape)
print("Y_test shape:", y_test.shape)


# ==========================================================
# Save Tokenizer
# ==========================================================

with open("../models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Tokenizer Saved")


# ==========================================================
# Build BiLSTM Model
# ==========================================================

model = Sequential([

    Embedding(
        input_dim=MAX_WORDS,
        output_dim=64,
        input_length=MAX_LEN
    ),

    Bidirectional(
        LSTM(
            32,
            dropout=0.2,
            recurrent_dropout=0.2
        )
    ),

    Dense(32, activation="relu"),

    Dropout(0.3),

    Dense(6, activation="sigmoid")

])

model.build(input_shape=(None, MAX_LEN))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["binary_accuracy"]
)

print("\nModel Summary")
model.summary()


# ==========================================================
# Training
# ==========================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

print("\nTraining Started...\n")

history = model.fit(
    X_train_pad,
    y_train,
    validation_split=0.1,
    epochs=3,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)


# ==========================================================
# Save Model
# ==========================================================

model.save("../models/bilstm_model.keras")

print("\nModel Saved")


# ==========================================================
# Save History
# ==========================================================

with open("../models/history.pkl", "wb") as f:
    pickle.dump(history.history, f)

print("History Saved")


# ==========================================================
# Evaluation
# ==========================================================

print("\nEvaluating Model...\n")

predictions = model.predict(X_test_pad)

predictions = (predictions > 0.5).astype(int)

for idx, label in enumerate(target_cols):

    print("\n" + "=" * 60)
    print(f"{label.upper()} CLASSIFICATION REPORT")
    print("=" * 60)

    print(
        classification_report(
            y_test.iloc[:, idx],
            predictions[:, idx]
        )
    )

print("\nTraining Completed Successfully!")

