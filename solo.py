import torch
import torch.nn as nn
import random
import re
import math
from collections import Counter
from datasets import load_dataset

def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9\s\?\!\.\'\+\-\=\*\/]", "", text.lower())
    return " ".join(text.split())

pairs = []

# 1A. LOAD CLEAN CONVERSATIONS (OpenAssistant)
print("Loading Dataset 1 (OpenAssistant)...")
ds1 = load_dataset("OpenAssistant/oasst1", split="train")
msg_by_id = {row["message_id"]: row for row in ds1 if row["lang"] == "en"}
for row in msg_by_id.values():
    parent_id = row["parent_id"]
    if parent_id in msg_by_id:
        q = clean_text(msg_by_id[parent_id]["text"])
        a = clean_text(row["text"])
        if 1 <= len(q.split()) <= 14 and 1 <= len(a.split()) <= 16:
            pairs.append((q, a))

# 1B. LOAD SHORT Q&A & CHAT PAIRS (UltraChat)
print("Loading Dataset 2 (UltraChat)...")
ds2 = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:25000]")
for row in ds2:
    msgs = row["messages"]
    for i in range(len(msgs) - 1):
        if msgs[i]["role"] == "user" and msgs[i+1]["role"] == "assistant":
            q = clean_text(msgs[i]["content"])
            a = clean_text(msgs[i+1]["content"])
            if 1 <= len(q.split()) <= 14 and 1 <= len(a.split()) <= 16:
                pairs.append((q, a))

# 1C. ADD ESSENTIAL EVERYDAY GREETINGS & BASICS SO IT NAILS COMMON QUESTIONS
basics = [
    ("hi", "hello! how can i help you today?"),
    ("hello", "hi there! what is on your mind?"),
    ("hey", "hey! how are you doing?"),
    ("how are you", "i am doing great, thanks for asking!"),
    ("who are you", "i am solo, an ai trained from scratch."),
    ("what is your name", "my name is solo."),
    ("what is 1 + 1", "1 + 1 is 2."),
    ("what is one plus one", "one plus one equals two."),
    ("what is 2 + 2", "2 + 2 is 4."),
    ("thank you", "you are very welcome!"),
    ("thanks", "no problem at all!"),
    ("bye", "goodbye! have a great day!")
]
pairs.extend(basics * 25)  # Repeat basics so Solo locks them in

print(f"Total clean training pairs: {len(pairs):,}!")

# 2. BUILD VOCABULARY
word_counts = Counter()
for q, a in pairs:
    word_counts.update((q + " " + a).split())

PAD, SOS, EOS, UNK = 0, 1, 2, 3
word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}

for word, count in word_counts.items():
    if count >= 2:
        idx = len(word2idx)
        word2idx[word] = idx
        idx2word[idx] = word

vocab_size = len(word2idx)
print(f"Vocabulary size: {vocab_size:,} words")

def encode(sentence, max_len=18):
    tokens = [word2idx.get(w, UNK) for w in clean_text(sentence).split()][:max_len-1]
    return tokens + [EOS]

# 3. POSITIONAL ENCODING + TRUE TRANSFORMER ARCHITECTURE
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class SoloTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src, trg):
        src_pad_mask = (src == PAD)
        trg_pad_mask = (trg == PAD)
        trg_mask = nn.Transformer.generate_square_subsequent_mask(trg.size(1))

        src_emb = self.pos(self.embedding(src))
        trg_emb = self.pos(self.embedding(trg))
        out = self.transformer(
            src_emb, trg_emb,
            tgt_mask=trg_mask,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=trg_pad_mask
        )
        return self.fc(out)

    def reply(self, sentence, max_len=18):
        self.eval()
        with torch.no_grad():
            src = torch.tensor([encode(sentence)])
            trg = torch.tensor([[SOS]])
            words = []
            for _ in range(max_len):
                out = self.forward(src, trg)
                logits = out[0, -1]
                logits[UNK] = -1e9
                logits[PAD] = -1e9
                probs = torch.softmax(logits / 0.5, dim=0)
                next_id = torch.multinomial(probs, 1).item()
                if next_id == EOS:
                    break
                words.append(idx2word.get(next_id, ""))
                trg = torch.cat([trg, torch.tensor([[next_id]])], dim=1)
            return " ".join(words)

model = SoloTransformer(vocab_size)
print(f"Solo Transformer Brain Size: {sum(p.numel() for p in model.parameters()):,} parameters!")

optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

# 4. BATCHED TRAINING LOOP
def make_batches(pairs, batch_size=32):
    random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        srcs = [encode(q) for q, _ in batch]
        trgs_in = [[SOS] + encode(a)[:-1] for _, a in batch]
        trgs_out = [encode(a) for _, a in batch]

        max_s = max(len(s) for s in srcs)
        max_t = max(len(t) for t in trgs_in)

        src_pad = torch.tensor([s + [PAD]*(max_s - len(s)) for s in srcs])
        tin_pad = torch.tensor([t + [PAD]*(max_t - len(t)) for t in trgs_in])
        tout_pad = torch.tensor([t + [PAD]*(max_t - len(t)) for t in trgs_out])
        yield src_pad, tin_pad, tout_pad

epochs = 15
print(f"Training Solo Transformer for {epochs} rounds (takes ~1-2 minutes)...")
for epoch in range(epochs):
    model.train()
    for src_b, tin_b, tout_b in make_batches(pairs, batch_size=32):
        optimizer.zero_grad()
        out = model(src_b, tin_b)
        loss = loss_fn(out.reshape(-1, vocab_size), tout_b.reshape(-1))
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 3 == 0:
        print(f"Round {epoch+1}/{epochs} complete...")

torch.save({
    "model_state": model.state_dict(),
    "word2idx": word2idx,
    "idx2word": idx2word
}, "solo_transformer.pth")

print("\nSolo Transformer is trained from scratch! Talk to it below (or type 'quit'):\n")

# 5. CHAT LOOP
while True:
    user_msg = input("You: ")
    if user_msg.lower() == "quit":
        break
    print(f"Solo: {model.reply(user_msg)}\n")
