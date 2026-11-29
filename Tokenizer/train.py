from pathlib import Path
from tokenizer import BPETokenizer, save_tokenizer, load_tokenizer

TRAIN_FILE = Path("data/splits/train.txt")
VALIDATION_FILE = Path("data/splits/validation.txt")
OUTPUT_DIR = Path("TOK_MODEL")
MERGES_FILE = OUTPUT_DIR / "merges.json"
VOCAB_FILE = OUTPUT_DIR / "vocab.json"

VOCAB_SIZE = 8192
CHUNK_CHARS = 32_000_000        # read about this many characters at a time

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = BPETokenizer()
tokenizer.train_bpe(TRAIN_FILE, VOCAB_SIZE, CHUNK_CHARS, verbose=True)
save_tokenizer(tokenizer.vocab, tokenizer.merges, VOCAB_FILE, MERGES_FILE)
print(f"Saved {len(tokenizer.merges)} merges to {MERGES_FILE}")
print(f"Saved {len(tokenizer.vocab)} tokens to {VOCAB_FILE}")

# Sanity check: encode then decode a piece of the validation text
loaded_tokenizer = BPETokenizer()
# FIX: load_tokenizer takes only merges_path (it rebuilds the vocab by replaying merges)
loaded_tokenizer.vocab, loaded_tokenizer.merges = load_tokenizer(MERGES_FILE)

with open(VALIDATION_FILE, "r", encoding="utf-8") as file:
    sample_text = file.read(2000)

token_ids = loaded_tokenizer.encode(sample_text)
decoded_text = loaded_tokenizer.decode(token_ids)

print(f"Characters: {len(sample_text)}  Tokens: {len(token_ids)}")
print(f"Round trip OK: {decoded_text == sample_text}")