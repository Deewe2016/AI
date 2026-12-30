import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import random
import re
import math
import time
from collections import Counter
from datasets import load_dataset

def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9\s\?\!\.\'\+\-\=\*\/\,]", "", text.lower())
    return " ".join(text.split())

pairs = []

# LOCAL ALPACA SAMPLE (alpaca_sample.jsonl)
import json, os
if os.path.exists("alpaca_sample.jsonl"):
    print("Loading alpaca_sample.jsonl...")
    with open("alpaca_sample.jsonl", "r") as f:
        for line in f:
            row = json.loads(line)
            q = clean_text(row.get("instruction", "") + " " + row.get("input", ""))
            a = clean_text(row.get("output", ""))
            if q and a and len(q.split()) <= 16 and len(a.split()) <= 16:
                pairs.append((q, a))


print("Loading everyday conversations...")
conv_ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
for row in conv_ds:
    msgs = row["messages"]
    for i in range(len(msgs) - 1):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            q = clean_text(msgs[i]["content"])
            a = clean_text(msgs[i + 1]["content"])
            if q and a and len(q.split()) <= 16 and len(a.split()) <= 16:
                pairs.append((q, a))


# 1A. WIKIPEDIA Q&As (SQuAD)
print("Loading Wikipedia Q&As (SQuAD)...")
squad = load_dataset("rajpurkar/squad", split="train[:6000]")
for row in squad:
    q = clean_text(row["question"])
    ans_list = row["answers"]["text"]
    if ans_list:
        a = clean_text(ans_list[0])
        if 1 <= len(q.split()) <= 12 and 1 <= len(a.split()) <= 10:
            pairs.append((q, a))

# 1B. TRIVIA Q&As (TriviaQA)
print("Loading Trivia Q&As (TriviaQA)...")
trivia = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:6000]")
for row in trivia:
    q = clean_text(row["question"])
    a = clean_text(row["answer"]["value"])
    if 1 <= len(q.split()) <= 12 and 1 <= len(a.split()) <= 10:
        pairs.append((q, a))

# 1C. BASICS
basics = [
    ("hi", "hello! ask me any trivia question."),
    ("hello", "hi there! what would you like to know?"),
    ("who are you", "i am harmony, your factual knowledge model."),
    ("what is your name", "my name is harmony."),
    ("what is 1 + 1", "1 + 1 is 2."),
    ("thank you", "you are welcome!")
]
pairs.extend(basics * 25)

print(f"Total clean pairs: {len(pairs):,}")

# 2. COMPACT VOCABULARY (Fast CPU Matrix Math)
word_counts = Counter()
for q, a in pairs:
    word_counts.update((q + " " + a).split())

PAD, SEP, EOS, UNK = 0, 1, 2, 3
word2idx = {"<PAD>": 0, "<SEP>": 1, "<EOS>": 2, "<UNK>": 3}
idx2word = {0: "<PAD>", 1: "<SEP>", 2: "<EOS>", 3: "<UNK>"}

for word, count in word_counts.items():
    if count >= 4:
        idx = len(word2idx)
        word2idx[word] = idx
        idx2word[idx] = word

vocab_size = len(word2idx)
print(f"Harmony Vocabulary: {vocab_size:,} words")

def encode_pair(q, a, max_len=24):
    q_ids = [word2idx.get(w, UNK) for w in clean_text(q).split()][:12]
    a_ids = [word2idx.get(w, UNK) for w in clean_text(a).split()][:10]
    return (q_ids + [SEP] + a_ids + [EOS])[:max_len]

# 3. GPT-STYLE DECODER-ONLY TRANSFORMER (Much Faster!)
class HarmonyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=4, max_len=32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.fc(h)

    def reply(self, sentence, max_new=12):
        self.eval()
        with torch.no_grad():
            q_ids = [word2idx.get(w, UNK) for w in clean_text(sentence).split()][:12]
            tokens = q_ids + [SEP]
            words = []
            for _ in range(max_new):
                x = torch.tensor([tokens[-24:]])
                logits = self.forward(x)[0, -1]
                logits[UNK] = -1e9
                logits[PAD] = -1e9
                logits[SEP] = -1e9
                probs = torch.softmax(logits / 0.3, dim=0)
                next_id = torch.multinomial(probs, 1).item()
                if next_id == EOS:
                    break
                words.append(idx2word.get(next_id, ""))
                tokens.append(next_id)
            return " ".join(words)

model = HarmonyGPT(vocab_size)
print(f"HarmonyGPT Brain Size: {sum(p.numel() for p in model.parameters()):,} parameters!")

optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

# 4. SUPER-FAST BATCHED TRAINING
def make_batches(pairs, batch_size=128):
    random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        seqs = [encode_pair(q, a) for q, a in batch]
        max_len = max(len(s) for s in seqs)
        padded = torch.tensor([s + [PAD]*(max_len - len(s)) for s in seqs])
        yield padded[:, :-1], padded[:, 1:]

epochs = 25
start = time.time()
print(f"Training HarmonyGPT for {epochs} rounds...")
for epoch in range(epochs):
    model.train()
    for x_b, y_b in make_batches(pairs, batch_size=128):
        optimizer.zero_grad()
        out = model(x_b)
        loss = loss_fn(out.reshape(-1, vocab_size), y_b.reshape(-1))
        loss.backward()
        optimizer.step()
    print(f"Round {epoch+1}/{epochs} done ({time.time() - start:.1f}s elapsed)")

torch.save({
    "model_state": model.state_dict(),
    "word2idx": word2idx,
    "idx2word": idx2word
}, "harmony_v3.pth")

print("\nHarmonyGPT is trained and saved! Ask questions below (or type 'quit'):\n")

# 5. CHAT LOOP
while True:
    user_msg = input("You: ")
    if user_msg.lower() == "quit":
        break
    print(f"Harmony: {model.reply(user_msg)}\n")
