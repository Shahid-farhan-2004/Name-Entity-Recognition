# BiLSTM Named Entity Recognition (NER) using PyTorch

This project implements a simple **BiLSTM-based Named Entity Recognition (NER)** model using PyTorch. It demonstrates how to build a custom dataset, pad variable-length sequences, train a Bidirectional LSTM, and perform token-level classification.

## Features

- Custom PyTorch `Dataset`
- Custom `DataLoader` with sequence padding
- Word-to-index and tag-to-index mapping
- Embedding layer
- Bidirectional LSTM (BiLSTM)
- Token-level classification using a Linear layer
- CrossEntropyLoss with padding ignored
- Adam optimizer

---

## Dataset

### Sentences

```python
[
    ["John", "lives", "in", "New", "York"],
    ["Apple", "is", "a", "company"]
]
```

### Labels

```python
[
    ["B-PER", "O", "O", "B-LOC", "I-LOC"],
    ["B-ORG", "O", "O", "O"]
]
```

NER Tags:

- B-PER → Beginning of Person
- B-ORG → Beginning of Organization
- B-LOC → Beginning of Location
- I-LOC → Inside Location
- O → Outside any named entity

---

## Model Architecture

```
Input Sentence
      │
      ▼
 Word Embedding (64)
      │
      ▼
 Bidirectional LSTM
 (Hidden Size = 128)
      │
      ▼
 Fully Connected Layer
      │
      ▼
 Token Predictions
```

---

## Project Structure

```
.
├── ner_bilstm.py
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/bilstm-ner.git
cd bilstm-ner
```

Install dependencies:

```bash
pip install torch
```

---

## Run

```bash
python ner_bilstm.py
```

---

## Training Pipeline

1. Build vocabulary.
2. Convert words into indices.
3. Convert NER tags into indices.
4. Pad sequences using `pad_sequence()`.
5. Pass inputs through:
   - Embedding
   - BiLSTM
   - Linear layer
6. Compute CrossEntropyLoss.
7. Update model parameters using Adam optimizer.

---

## Tensor Shapes

Before reshaping:

```
Model Output
(batch_size, sequence_length, num_tags)

Example:
(2, 5, 5)
```

Labels:

```
(batch_size, sequence_length)

Example:
(2, 5)
```

Before computing the loss:

```python
out = out.view(-1, out.shape[-1])
y = y.view(-1)
```

Shapes become:

```
Output
(10, 5)

Labels
(10,)
```

This matches the expected input format of `nn.CrossEntropyLoss`.

---

## Loss Function

```python
criterion = nn.CrossEntropyLoss(ignore_index=-1)
```

Padding labels are assigned `-1`, so they are ignored during loss computation.

---

## Optimizer

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

---

## Example Output

```
Epoch 1 Loss: 1.62
Epoch 2 Loss: 1.34
Epoch 3 Loss: 1.07
Epoch 4 Loss: 0.82
Epoch 5 Loss: 0.60
```

*(Loss values may vary due to random initialization.)*

---

## Future Improvements

- Use a larger NER dataset (e.g., CoNLL-2003)
- Add `padding_idx=0` in the embedding layer
- Use `pack_padded_sequence()` for efficient sequence processing
- Add a CRF layer for better sequence labeling
- Use pretrained word embeddings (GloVe, FastText)
- Replace BiLSTM with BERT for state-of-the-art performance

---

## Technologies Used

- Python
- PyTorch
- torch.utils.data.Dataset
- DataLoader
- BiLSTM
- CrossEntropyLoss
- Adam Optimizer

---

## License

This project is open-source and available under the MIT License.
