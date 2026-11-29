# Golpo GPT 📖

Golpo GPT is a small GPT-style language model that writes short children's stories in English. I built every part of it **from scratch** in PyTorch. I didn't use Hugging Face or any pre-trained weights.

---

## What I Built

### 1. Tokenizer (`Tokenizer/`)
A **byte-level BPE tokenizer**, the same idea GPT-2 uses.
- It starts from the 256 raw bytes, keeps merging the most frequent pair of tokens, and stops at a vocabulary of **8,192** tokens.
- `<|endoftext|>` is a special token that marks where one story ends and the next begins.
- `train.py` trains the tokenizer on the dataset and saves `merges.json` and `vocab.json`.

### 2. Model Layers (`Layers/`)
- **`embedding.py`**: turns each token id into a 256-dimensional vector.
- **`positional_embedding.py`**: sinusoidal positional encoding, so the model knows the order of the tokens.
- **`transformer.py`**: masked multi-head attention, feed-forward network, Add & LayerNorm, and the full transformer block.

### 3. GPT Model (`gpt.py`)
It stacks the layers in this order:

```text
Token Embedding + Positional Encoding
        ↓
6 × Transformer Block (Masked Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm)
        ↓
Linear → Softmax (next-token prediction)
```

It also has a `generate()` function that writes text using temperature and top-k sampling, and stops at `<|endoftext|>`.

### 4. Training (`GPT_train.ipynb`)
- Encodes the dataset with the tokenizer and saves the token ids to disk.
- Trains the model to predict the next token.
- Draws a live loss graph during training.
- Saves checkpoints, so training can be stopped and resumed later.
- Uses early stopping when the validation loss stops improving.
- Saves the best model to `final_gpt_model/`.

### 5. Inference (`inference.ipynb`)
Loads the trained model, takes a prompt, and writes a story.

---


## Architecture
![archi](docs/archi.png)



## Dataset

I used **[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)**, a dataset of short and simple children's stories (≈ 1.9 GB of text, ≈ 2.1 million stories).

| Split | Stories |
|---|---:|
| Train | 1,695,995 |
| Validation | 211,542 |
| Test | 211,952 |

---

## Results

The model trained on an **NVIDIA RTX 3050 Ti Laptop GPU**. Early stopping ended training at step 18,500.

- **Best validation loss:** 2.0385
- **Parameters:** 6.8 Million

![Training loss curve](final_gpt_model/loss_curve.png)

---

## Before You Judge It With ChatGPT…

ChatGPT comes from the GPT family of models. Here is how Golpo GPT compares to **GPT-1** and **GPT-2 (Small)**:

| Parameter | Golpo GPT | GPT-1 | GPT-2 Small |
|---|---:|---:|---:|
| Total parameters | $\color{red}{\textbf{6.8 M}}$ | 117 M | 124 M |
| Transformer layers | $\color{red}{\textbf{6}}$ | 12 | 12 |
| Embedding dimension | $\color{red}{\textbf{256}}$ | 768 | 768 |
| Attention heads | $\color{red}{\textbf{8}}$ | 12 | 12 |
| Feed-forward dimension | $\color{red}{\textbf{1{,}024}}$ | 3,072 | 3,072 |
| Context length | $\color{red}{\textbf{256}}$ | 512 | 1,024 |
| Vocabulary size | $\color{red}{\textbf{8{,}192}}$ | 40,478 | 50,257 |

Golpo GPT is about **17× smaller** than GPT-1 and **18× smaller** than GPT-2 Small, and it still writes simple stories that make sense.

---

## Project Structure

```text
Golpo GPT/
├── Tokenizer/
│   ├── tokenizer.py              # Byte-level BPE tokenizer (train, encode, decode, save, load)
│   ├── train.py                  # Trains the tokenizer on the dataset
│   └── test_tokenizer.ipynb      # Try out the tokenizer
├── Layers/
│   ├── embedding.py              # Token embedding
│   ├── positional_embedding.py   # Sinusoidal positional encoding
│   └── transformer.py            # Multi-head attention, feed forward, Add & Norm, transformer block
├── gpt.py                        # The full GPT model + text generation
├── GPT_train.ipynb               # Trains the model
├── inference.ipynb               # Generates stories with the trained model
├── final_gpt_model/              # Trained model, tokenizer files, loss curve
├── checkpoints/                  # Training checkpoints (last.pt, best.pt)
├── data/                         # TinyStories dataset and its splits
└── docs/                         # Project plan
```

---

## How to Run

```powershell
pip install torch numpy matplotlib jupyter
```

1. Put the TinyStories data in `data/splits/` (`train.txt`, `validation.txt`, `test.txt`).
2. From the project root, train the tokenizer: `python Tokenizer/train.py`
3. Run `GPT_train.ipynb` to train the model.
4. Run `inference.ipynb` to generate stories.
