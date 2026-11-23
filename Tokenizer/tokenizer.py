import re
import json
from collections import Counter


NUM_BYTE_TOKENS = 256          # token ids 0..255 are the raw bytes
END_OF_TEXT_TOKEN = b"<|endoftext|>"
WORD_PATTERN = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


class BPETokenizer:

    def __init__(self):
        self.merges = {}          # (left_id, right_id) -> new_id, in the order learned
        self.vocab = {}           # token id -> bytes that this token stands for
        self.word_cache = {}      # word -> token ids (speeds up encoding)
        self.end_of_text_id = None
        self.unique_words={}      #No of unique words in the training set 

    def build_vocab(self):    #Builds the dictionary
        for byte_val in range(256):self.vocab[byte_val]=bytes([byte_val])

    #extracts words form the sentences 
    @staticmethod
    def sentence_to_words(sentence):
        return re.findall(WORD_PATTERN,sentence)
    

    #extracts chars from word 
    @staticmethod
    def word_to_chars(word): return list(word.encode("utf-8"))




    #build the unique word dictionary 
    def build_unique_words(self,text_chunck):

        for word in self.sentence_to_words(text_chunck):
            word_tokens=tuple(self.word_to_chars(word))

            if word_tokens in self.unique_words: 
                self.unique_words[word_tokens]= self.unique_words[word_tokens]+1  # increase the freq 
            
            else: self.unique_words[word_tokens]=1
        return len(self.unique_words)

    

    #Counting every neighbouring pair 
    def count_pairs(self,unique_words):
        pair_counts={}

        for word_tokens ,freq in self.unique_words.items():
            for pos in range(len(word_tokens)-1):
                pair=(word_tokens[pos],word_tokens[pos+1])

                if pair in pair_counts: pair_counts[pair]=pair_counts[pair]+freq
                else: pair_counts[pair]=freq
        
        return pair_counts


    @staticmethod
    def find_most_frequent_pair(pair_counts):
        best_pair=None
        best_count=0

        for pair,count in pair_counts.items():
            if count>best_count:
                 best_pair,best_count=pair,count

            elif count==best_count and best_pair is not None and pair<best_pair:
                best_pair=pair

        return best_pair,best_count

    
    def register_merge(self,best_pair):
        new_id=len(self.vocab)
        self.vocab[new_id]=self.vocab[best_pair[0]]+self.vocab[best_pair[1]]
        self.merges[best_pair]=new_id

        return new_id, best_pair


    @staticmethod
    def merge_pair_in_tokens(tokens, pair, new_id):
        """Replace every adjacent occurrence of `pair` inside `tokens` by `new_id`."""
        merged_tokens = []
        position = 0

        while position < len(tokens):
            is_pair_here = (
                position < len(tokens) - 1
                and tokens[position] == pair[0]
                and tokens[position + 1] == pair[1]
            )
            if is_pair_here:
                merged_tokens.append(new_id)
                position = position + 2
            else:
                merged_tokens.append(tokens[position])
                position = position + 1

        return merged_tokens



    def update_unique_words(self,new_id,pair):

        new_unique_words={}     # build a fresh dict, never edit the one we are looping over

        for word_tokens,frequency in self.unique_words.items():
            new_word_tokens=tuple(self.merge_pair_in_tokens(word_tokens,pair,new_id))

            if new_word_tokens in new_unique_words:
                new_unique_words[new_word_tokens]=new_unique_words[new_word_tokens]+frequency
            else:
                new_unique_words[new_word_tokens]=frequency

        self.unique_words=new_unique_words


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


    def train_bpe(self,text, vocab_size,txt_chuck_size ,verbose=False,CN=0):

        for text_chunck in self.read_text_in_chunks(text, txt_chuck_size):
            uws = self.build_unique_words(text_chunck)  # step 1
            print(f"chunck:{CN+1}        |       Unique Words:{uws}")
            CN+=1
                               
        self.build_vocab()                              # step 2

        while len(self.vocab) < vocab_size:             # step 6 stop condition 1
            pair_counts = self.count_pairs(self.unique_words)               # step 3
            if len(pair_counts) == 0:                                       # step 6 stop condition 2
                print("nothing left to merge, stopping at vocab size", len(self.vocab))
                break

            best_pair, best_count = self.find_most_frequent_pair(pair_counts)   # step 4
            new_id, best_pair = self.register_merge(best_pair)
            self.update_unique_words(new_id, best_pair)                     # step 5

            if verbose:
                print(f"merge {new_id - 255:>3}: {self.vocab[best_pair[0]]!r} + {self.vocab[best_pair[1]]!r}"
                      f" -> {self.vocab[new_id]!r}  (id {new_id}, count {best_count})")

        return self.vocab, self.merges


    #text -> token ids
    def encode(self,text):
        token_ids=[]

        for word in self.sentence_to_words(text):

            if word in self.word_cache:
                token_ids.extend(self.word_cache[word])
                continue

            word_tokens=self.word_to_chars(word)

            while len(word_tokens)>1:
                pairs=set(zip(word_tokens,word_tokens[1:]))
                best_pair=min(pairs,key=lambda pair:self.merges.get(pair,float("inf")))   # earliest learned merge

                if best_pair not in self.merges: break
                word_tokens=self.merge_pair_in_tokens(word_tokens,best_pair,self.merges[best_pair])

            self.word_cache[word]=word_tokens
            token_ids.extend(word_tokens)

        return token_ids


    #token ids -> text
    def decode(self,token_ids):
        token_bytes=b"".join(self.vocab[token_id] for token_id in token_ids)
        return token_bytes.decode("utf-8",errors="replace")


def bytes_to_text(token_bytes):
    """Readable form of a token: real text if it is valid UTF-8, otherwise <0x..> hex."""
    try:
        return token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "<0x" + token_bytes.hex() + ">"


def save_tokenizer(vocab, merges, vocab_path="vocab.json", merges_path="merges.json"):
    """Step 7: write vocab.json ({chars: id}) and merges.json (ordered [left, right] list)."""
    chars_to_id = {}
    for token_id, token_bytes in vocab.items():
        text_key = bytes_to_text(token_bytes)
        assert text_key not in chars_to_id, f"duplicate vocab key {text_key!r}"
        chars_to_id[text_key] = token_id

    ordered_merges = []
    for pair, new_id in merges.items():     # dicts keep insertion order = learning order
        ordered_merges.append([pair[0], pair[1]])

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
    return tokenizer.vocab, tokenizer.merges