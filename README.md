# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset

Named Entity Recognition (NER) is a fundamental task in Natural Language Processing (NLP) that involves identifying and classifying entities such as person names, organizations, locations, dates, and other predefined categories from unstructured text data. Traditional rule-based and statistical approaches often struggle with handling contextual dependencies and sequential information in sentences.

The objective of this project is to develop a Deep Learning-based Named Entity Recognition model using Long Short-Term Memory (LSTM) networks. The model should be capable of learning contextual relationships within sequences of words and accurately predicting entity labels for each token in a sentence.

The system will take annotated text data as input, preprocess it into suitable numerical representations (such as word embeddings), and train an LSTM model to perform sequence labeling. The performance of the model will be evaluated based on metrics such as accuracy, precision, recall, and F1-score.


## DESIGN STEPS
### STEP 1: 

Load data, create word/tag mappings, and group sentences.

### STEP 2: 

Convert sentences to index sequences, pad to fixed length, and split into training/testing sets.

### STEP 3: 

Define dataset and DataLoader for batching.

### STEP 4: 

Build a bidirectional LSTM model for sequence tagging.

### STEP 5: 

Train the model over multiple epochs, tracking loss.

### STEP 6: 

Evaluate model accuracy, plot loss curves, and visualize predictions on a sample.


## PROGRAM

### Name: HARSHITHA V

### Register Number: 212223230074

```

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from collections import Counter
import copy

data = pd.read_csv("/content/ner_dataset.csv", encoding="latin1")
data = data.ffill()

print("Dataset shape:", data.shape)
print(data.head())

words = list(data["Word"].unique())
tags = list(data["Tag"].unique())

words.append("ENDPAD")

word2idx = {word: idx + 1 for idx, word in enumerate(words)}
tag2idx = {tag: idx for idx, tag in enumerate(tags)}

idx2tag = {idx: tag for tag, idx in tag2idx.items()}
idx2word = {idx: word for word, idx in word2idx.items()}

PAD_ID = word2idx["ENDPAD"]
O_ID = tag2idx["O"]

print("\nNumber of words:", len(word2idx))
print("Number of tags:", len(tag2idx))
print("\nTag distribution:")
print(data["Tag"].value_counts())

class SentenceGetter:
    def __init__(self, dataframe):
        self.data = dataframe
        self.grouped = self.data.groupby("Sentence #")

        self.sentences = []

        for _, group in self.grouped:
            sentence = list(zip(group["Word"], group["Tag"]))
            self.sentences.append(sentence)

getter = SentenceGetter(data)

X = []
y = []

for sentence in getter.sentences:
    X.append([word2idx[word] for word, tag in sentence])
    y.append([tag2idx[tag] for word, tag in sentence])

print("\nTotal sentences:", len(X))

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=1
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.10, random_state=1
)

print("\nTraining sentences:", len(X_train))
print("Validation sentences:", len(X_val))
print("Testing sentences:", len(X_test))

MAX_LEN = 50

def prepare_sequences(sequences, padding_value):
    result = np.full(
        (len(sequences), MAX_LEN),
        padding_value,
        dtype=np.int64
    )

    for i, sequence in enumerate(sequences):
        sequence = sequence[:MAX_LEN]
        result[i, :len(sequence)] = sequence

    return torch.tensor(result, dtype=torch.long)

X_train_pad = prepare_sequences(X_train, PAD_ID)
X_val_pad = prepare_sequences(X_val, PAD_ID)
X_test_pad = prepare_sequences(X_test, PAD_ID)

y_train_pad = prepare_sequences(y_train, O_ID)
y_val_pad = prepare_sequences(y_val, O_ID)
y_test_pad = prepare_sequences(y_test, O_ID)

class NERDataset(Dataset):

    def __init__(self, inputs, labels):
        self.input_ids = inputs
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return {
            "input_ids": self.input_ids[index],
            "labels": self.labels[index]
        }

train_dataset = NERDataset(X_train_pad, y_train_pad)
val_dataset = NERDataset(X_val_pad, y_val_pad)
test_dataset = NERDataset(X_test_pad, y_test_pad)

BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

class BiLSTM_NER(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_tags):
        super(BiLSTM_NER, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_ID
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_tags)

    def forward(self, input_ids):

        embeddings = self.embedding(input_ids)

        lstm_out, _ = self.lstm(embeddings)

        outputs = self.fc(lstm_out)

        return outputs

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

model = BiLSTM_NER(
    vocab_size=len(word2idx) + 1,
    embedding_dim=64,
    hidden_dim=64,
    num_tags=len(tag2idx)
).to(device)

train_tag_counts = Counter(
    tag for sentence in y_train for tag in sentence
)

counts = np.array(
    [train_tag_counts.get(i, 0) for i in range(len(tags))],
    dtype=np.float32
)

class_weights = np.ones(len(tags), dtype=np.float32)

valid = counts > 0

class_weights[valid] = np.sqrt(
    counts[valid].sum() / counts[valid]
)

class_weights = np.clip(class_weights, 1.0, 5.0)

class_weights = class_weights / class_weights.mean()

class_weights = torch.tensor(
    class_weights, dtype=torch.float32
).to(device)

print("\nClass weights:")
for tag, weight in zip(tags, class_weights.cpu().numpy()):
    print(tag, round(float(weight), 3))

loss_fn = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

entity_ids = [
    tag2idx[tag] for tag in tags if tag != "O"
]

def evaluate(loader):

    model.eval()

    total_loss = 0
    y_true = []
    y_pred = []

    with torch.no_grad():

        for batch in loader:

            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(inputs)

            mask = inputs != PAD_ID

            loss = loss_fn(outputs[mask], labels[mask])

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=2)

            y_true.extend(labels[mask].cpu().numpy())
            y_pred.extend(predictions[mask].cpu().numpy())

    entity_f1 = f1_score(
        y_true,
        y_pred,
        labels=entity_ids,
        average="macro",
        zero_division=0
    )

    average_loss = total_loss / max(len(loader), 1)

    return average_loss, entity_f1, y_true, y_pred

EPOCHS = 20
PATIENCE = 4

best_val_f1 = -1
best_model_state = None
patience_counter = 0

train_losses = []
val_losses = []
val_f1_scores = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for batch in train_loader:

        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        mask = inputs != PAD_ID

        loss = loss_fn(outputs[mask], labels[mask])

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    val_loss, val_f1, _, _ = evaluate(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_f1_scores.append(val_f1)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Entity Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        best_model_state = copy.deepcopy(model.state_dict())

        patience_counter = 0

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

model.load_state_dict(best_model_state)

print("\nBest validation entity Macro F1:", round(best_val_f1, 4))

plt.figure(figsize=(10, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("BiLSTM NER Training and Validation Loss")

plt.legend()
plt.grid(True)
plt.show()

test_loss, test_f1, y_true, y_pred = evaluate(test_loader)

print("\nTest Loss:", round(test_loss, 4))
print("Test Entity Macro F1:", round(test_f1, 4))

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(tags))),
        target_names=tags,
        zero_division=0
    )
)

sample_index = next(
    (
        i for i, sentence in enumerate(y_test)
        if any(tag != O_ID for tag in sentence[:MAX_LEN])
    ),
    0
)

model.eval()

sample_input = X_test_pad[sample_index].unsqueeze(0).to(device)

with torch.no_grad():

    output = model(sample_input)

    predicted_ids = torch.argmax(output, dim=2)[0].cpu().tolist()

original_words = X_test[sample_index][:MAX_LEN]
actual_ids = y_test[sample_index][:MAX_LEN]

print("\nName: Harshitha V")
print("Register Number: 212223230074")

print("\nWord".ljust(20), "True".ljust(12), "Pred")
print("-" * 45)

for word_id, true_id, pred_id in zip(
    original_words, actual_ids, predicted_ids
):

    word = idx2word[word_id]
    true_tag = idx2tag[true_id]
    predicted_tag = idx2tag[pred_id]

    print(
        word.ljust(20),
        true_tag.ljust(12),
        predicted_tag
    )

```

### OUTPUT

## Loss Vs Epoch Plot
<img width="857" height="442" alt="image" src="https://github.com/user-attachments/assets/27683a28-f764-454f-a5f3-10d58235d27d" />

### Classification report
<img width="437" height="479" alt="image" src="https://github.com/user-attachments/assets/04577b11-3b28-41cc-bad9-3d483980a291" />


### Sample Text Prediction
<img width="354" height="579" alt="image" src="https://github.com/user-attachments/assets/ce47d3ec-29b8-4803-a9da-8ecef358c5ae" />


## RESULT
Thus, an LSTM-based model for recognizing the named entities in the text has been developed successfully.


