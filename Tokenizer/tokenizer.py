import re
import json


NUM_BYTE_TOKENS = 256          # token ids 0..255 are the raw bytes
END_OF_TEXT_TOKEN = b"<|endoftext|>"

# FIX: Python's \w does NOT match Bangla vowel signs / hasanta (they are Mc/Mn marks),
# so words were being split at every matra. Treat the whole Bengali block (+ ZWNJ/ZWJ)
# as word characters.
WORD_CHARS = r"\w\u0980-\u09FF\u200c\u200d"
# FIX: `\s+(?!\S)` keeps the last space of a whitespace run attached to the next word
# (" the" instead of orphaning it), the same way GPT-2 does.
WORD_PATTERN = re.compile(rf" ?[{WORD_CHARS}]+| ?[^{WORD_CHARS}\s]+|\s+(?!\S)|\s+")


class BPETokenizer:

    def __init__(self):
        self.reset()

    def reset(self):
        self.merges = {}          # (left_id, right_id) -> new_id, in the order learned
        self.vocab = {}           # token id -> bytes that this token stands for
        self.word_cache = {}      # word -> token ids (speeds up encoding)
        self.end_of_text_id = None
        self.unique_words = {}    # word (tuple of ids) -> frequency in the training set

    def build_vocab(self):
        for byte_val in range(NUM_BYTE_TOKENS):
            self.vocab[byte_val] = bytes([byte_val])

    # adds <|endoftext|> as the LAST token id of the vocab
    def add_end_of_text_token(self):
        self.end_of_text_id = len(self.vocab)
        self.vocab[self.end_of_text_id] = END_OF_TEXT_TOKEN
        return self.end_of_text_id

    # finds the <|endoftext|> id (it is always the last id), None if the vocab doesn't have it
    def find_end_of_text_id(self):
        last_id = len(self.vocab) - 1
        if self.vocab.get(last_id) == END_OF_TEXT_TOKEN:
            return last_id
        return None

    @staticmethod
    def sentence_to_words(sentence):
        return WORD_PATTERN.findall(sentence)

    @staticmethod
    def word_to_chars(word):
        return list(word.encode("utf-8"))

    # build the unique word dictionary
    def build_unique_words(self, text_chunk):
        for word in self.sentence_to_words(text_chunk):
            word_tokens = tuple(self.word_to_chars(word))
            self.unique_words[word_tokens] = self.unique_words.get(word_tokens, 0) + 1
        return len(self.unique_words)

    # counting every neighbouring pair
    @staticmethod
    def count_pairs(unique_words):          # FIX: used self.unique_words and ignored its argument
        pair_counts = {}
        for word_tokens, freq in unique_words.items():
            for pos in range(len(word_tokens) - 1):
                pair = (word_tokens[pos], word_tokens[pos + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
        return pair_counts

    @staticmethod
    def find_most_frequent_pair(pair_counts):
        best_pair = None
        best_count = 0
        for pair, count in pair_counts.items():
            if count > best_count or (count == best_count and best_pair is not None and pair < best_pair):
                best_pair, best_count = pair, count
        return best_pair, best_count

    def register_merge(self, best_pair):
        new_id = len(self.vocab)
        self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
        self.merges[best_pair] = new_id
        return new_id, best_pair

    @staticmethod
    def merge_pair_in_tokens(tokens, pair, new_id):
        """Replace every adjacent occurrence of `pair` inside `tokens` by `new_id`."""
        merged_tokens = []
        position = 0
        while position < len(tokens):
            if (position < len(tokens) - 1
                    and tokens[position] == pair[0]
                    and tokens[position + 1] == pair[1]):
                merged_tokens.append(new_id)
                position += 2
            else:
                merged_tokens.append(tokens[position])
                position += 1
        return merged_tokens

    def update_unique_words(self, new_id, pair):
        new_unique_words = {}   # build a fresh dict, never edit the one we are looping over
        for word_tokens, frequency in self.unique_words.items():
            new_word_tokens = tuple(self.merge_pair_in_tokens(word_tokens, pair, new_id))
            new_unique_words[new_word_tokens] = new_unique_words.get(new_word_tokens, 0) + frequency
        self.unique_words = new_unique_words

    @staticmethod
    def read_text_in_chunks(file_path, chunk_chars):
        """Yield chunks of about `chunk_chars` characters. Chunks end on line boundaries,
        so a word is never cut in half."""
        current_lines = []
        current_size = 0
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                current_lines.append(line)
                current_size += len(line)
                if current_size >= chunk_chars:
                    yield "".join(current_lines)
                    current_lines = []
                    current_size = 0
        if current_lines:
            yield "".join(current_lines)

    def train_bpe(self, text, vocab_size, txt_chunk_size, verbose=False):
        self.reset()    # FIX: retraining on the same object used to mix old and new state
        special = END_OF_TEXT_TOKEN.decode("utf-8")

        for chunk_number, text_chunk in enumerate(self.read_text_in_chunks(text, txt_chunk_size), 1):
            # FIX: split on the special token instead of deleting it, otherwise the last word
            # of one document gets glued to the first word of the next ("endStart").
            for piece in text_chunk.split(special):
                self.build_unique_words(piece)
            print(f"chunk:{chunk_number}        |       Unique Words:{len(self.unique_words)}")

        self.build_vocab()

        while len(self.vocab) < vocab_size - 1:         # last id is kept for <|endoftext|>
            pair_counts = self.count_pairs(self.unique_words)
            if not pair_counts:
                print("nothing left to merge, stopping at vocab size", len(self.vocab))
                break

            best_pair, best_count = self.find_most_frequent_pair(pair_counts)
            new_id, best_pair = self.register_merge(best_pair)
            self.update_unique_words(new_id, best_pair)

            if verbose:
                print(f"merge {new_id - 255:>3}: {self.vocab[best_pair[0]]!r} + {self.vocab[best_pair[1]]!r}"
                      f" -> {self.vocab[new_id]!r}  (id {new_id}, count {best_count})")

        self.add_end_of_text_token()                    # <|endoftext|> becomes the last id
        return self.vocab, self.merges

    # text -> token ids (<|endoftext|> becomes one single id)
    def encode(self, text):
        if self.end_of_text_id is None:
            self.end_of_text_id = self.find_end_of_text_id()
        if self.end_of_text_id is None:
            return self.encode_ordinary(text)     # old vocab without <|endoftext|>

        token_ids = []
        pieces = text.split(END_OF_TEXT_TOKEN.decode("utf-8"))
        for position, piece in enumerate(pieces):
            if position > 0:
                token_ids.append(self.end_of_text_id)
            token_ids.extend(self.encode_ordinary(piece))
        return token_ids

    # text -> token ids (normal BPE, no special tokens)
    def encode_ordinary(self, text):
        token_ids = []
        for word in self.sentence_to_words(text):
            if word in self.word_cache:
                token_ids.extend(self.word_cache[word])
                continue

            word_tokens = self.word_to_chars(word)
            while len(word_tokens) > 1:
                pairs = set(zip(word_tokens, word_tokens[1:]))
                best_pair = min(pairs, key=lambda pair: self.merges.get(pair, float("inf")))   # earliest learned merge
                if best_pair not in self.merges:
                    break
                word_tokens = self.merge_pair_in_tokens(word_tokens, best_pair, self.merges[best_pair])

            self.word_cache[word] = word_tokens
            token_ids.extend(word_tokens)
        return token_ids

    # token ids -> text
    def decode(self, token_ids):
        token_bytes = b"".join(self.vocab[token_id] for token_id in token_ids)
        return token_bytes.decode("utf-8", errors="replace")


def bytes_to_text(token_bytes):
    """Readable form of a token: real text if it is valid UTF-8, otherwise <0x..> hex."""
    try:
        return token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "<0x" + token_bytes.hex() + ">"


def save_tokenizer(vocab, merges, vocab_path="vocab.json", merges_path="merges.json"):
    """Write vocab.json ({chars: id}) and merges.json (ordered [left, right] list)."""
    chars_to_id = {}
    for token_id, token_bytes in vocab.items():
        text_key = bytes_to_text(token_bytes)
        assert text_key not in chars_to_id, f"duplicate vocab key {text_key!r}"
        chars_to_id[text_key] = token_id

    ordered_merges = [[pair[0], pair[1]] for pair in merges]   # dicts keep insertion order = learning order

    with open(vocab_path, "w", encoding="utf-8") as vocab_file:
        json.dump(chars_to_id, vocab_file, ensure_ascii=False, indent=1)
    with open(merges_path, "w", encoding="utf-8") as merges_file:
        json.dump(ordered_merges, merges_file)


def load_tokenizer(merges_path="merges.json"):
    """Rebuild (vocab, merges) from merges.json. Replaying the merges recreates everything."""
    with open(merges_path, "r", encoding="utf-8") as merges_file:
        ordered_merges = json.load(merges_file)

    tokenizer = BPETokenizer()
    tokenizer.build_vocab()
    for left_id, right_id in ordered_merges:
        tokenizer.register_merge((left_id, right_id))
    tokenizer.add_end_of_text_token()       # <|endoftext|> is always the last id
    return tokenizer.vocab, tokenizer.merges