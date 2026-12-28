import torch
import torch.nn as nn
import random
import re
from datasets import load_dataset

# 1. DOWNLOAD FULL CONVERSATION DATASET & KEEP CLEAN ENGLISH SENTENCES
print("Downloading and filtering clean English conversations...")
dataset = load_dataset("OpenAssistant/oasst1", split="train")

def clean_text(text):
    # Keep only letters, spaces, and basic punctuation (no weird timestamps/code)
    text = re.sub(r"[^a-zA-Z\s\?\!\.\']", "", text.lower())
    return " ".join(text.split())

msg_by_id = {row["message_id"]: row for row in dataset if row["lang"] == "en"}
pairs = []
for row in msg_by_id.values():
    parent_id = row["parent_id"]
    if parent_id in msg_by_id:
        q = clean_text(msg_by_id[parent_id]["text"])
        a = clean_text(row["text"])
        if 1 <= len(q.split()) <= 10 and 2 <= len(a.split()) <= 12:
            pairs.append((q, a))

print(f"Loaded {len(pairs)} clean English conversation pairs!")

# 2. BUILD VOCABULARY
PAD, SOS, EOS, UNK = 0, 1, 2, 3
word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}

for q, a in pairs:
    for word in (q + " " + a).split():
        if word not in word2idx:
            idx = len(word2idx)
            word2idx[word] = idx
            idx2word[idx] = word

vocab_size = len(word2idx)
print(f"Vocabulary size: {vocab_size} clean English words")

def encode(sentence):
    return [word2idx.get(w, UNK) for w in clean_text(sentence).split()] + [EOS]

# 3. DEFINE SOLO'S GENERATIVE BRAIN
class SoloChatNet(nn.Module):
    def __init__(self, vocab_size, embed_size=64, hidden_size=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.encoder = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.decoder = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, src, trg):
        _, hidden = self.encoder(self.embedding(src))
        out, _ = self.decoder(self.embedding(trg), hidden)
        return self.fc(out)

    def reply(self, sentence, max_len=12):
        self.eval()
        with torch.no_grad():
            src = torch.tensor([encode(sentence)])
            _, hidden = self.encoder(self.embedding(src))
            token = torch.tensor([[SOS]])
            words = []
            for _ in range(max_len):
                out, hidden = self.decoder(self.embedding(token), hidden)
                # Slightly randomize top picks so it doesn't repeat the same word
                probs = torch.softmax(self.fc(out[0, -1]) / 0.7, dim=0)
                next_id = torch.multinomial(probs, 1).item()
                if next_id == EOS:
                    break
                words.append(idx2word.get(next_id, ""))
                token = torch.tensor([[next_id]])
            return " ".join(words)

model = SoloChatNet(vocab_size)
optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
loss_fn = nn.CrossEntropyLoss()

# 4. TRAIN SOLO FROM SCRATCH
print("Training Solo from scratch...")
for epoch in range(20):
    random.shuffle(pairs)
    for q, a in pairs[:800]:
        src = torch.tensor([encode(q)])
        trg_in = torch.tensor([[SOS] + encode(a)[:-1]])
        trg_out = torch.tensor(encode(a))

        optimizer.zero_grad()
        output = model(src, trg_in)
        loss = loss_fn(output.squeeze(0), trg_out)
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 5 == 0:
        print(f"Round {epoch+1}/20 complete...")

torch.save(model.state_dict(), "solo_scratch.pth")
print("\nSolo is trained on clean English! Talk to it below (or type 'quit'):\n")

# 5. CHAT LOOP
while True:
    user_msg = input("You: ")
    if user_msg.lower() == "quit":
        break
    print(f"Solo: {model.reply(user_msg)}\n")
