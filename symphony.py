import warnings
warnings.filterwarnings("ignore")

import re
import time
import random
import ast
import operator
import torch
import torch.nn as nn
import wikipedia
from ddgs import DDGS
from collections import Counter
from datasets import load_dataset

def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9\s\?\!\.\'\+\-\=\*\/\,]", "", text.lower())
    return " ".join(text.split())

# 1. GATHER TRAINING DATA FOR SYMPHONY'S CONVERSATIONAL CORE
print("Gathering conversational data for Symphony...")
pairs = []
ds = load_dataset("OpenAssistant/oasst1", split="train[:12000]")
msg_by_id = {row["message_id"]: row for row in ds if row["lang"] == "en"}

for row in msg_by_id.values():
    parent_id = row["parent_id"]
    if parent_id in msg_by_id:
        q = clean_text(msg_by_id[parent_id]["text"])
        a = clean_text(row["text"])
        if 1 <= len(q.split()) <= 12 and 1 <= len(a.split()) <= 12:
            pairs.append((q, a))

basics = [
    ("hi", "hello! i am symphony, your flagship ai assistant."),
    ("hello", "hi there! how can symphony assist you today?"),
    ("hey", "hey! ready to help with chat, math, or research."),
    ("who are you", "i am symphony, a multi-instrument flagship ai."),
    ("what is your name", "my name is symphony."),
    ("how are you", "running at full harmony! how can i help?"),
    ("thank you", "you are very welcome!"),
    ("thanks", "happy to help!")
]
pairs.extend(basics * 30)

# 2. BUILD VOCABULARY
word_counts = Counter()
for q, a in pairs:
    word_counts.update((q + " " + a).split())

PAD, SEP, EOS, UNK = 0, 1, 2, 3
word2idx = {"[PAD]": 0, "[SEP]": 1, "[EOS]": 2, "[UNK]": 3}
idx2word = {0: "[PAD]", 1: "[SEP]", 2: "[EOS]", 3: "[UNK]"}

for word, count in word_counts.items():
    if count >= 3:
        idx = len(word2idx)
        word2idx[word] = idx
        idx2word[idx] = word

vocab_size = len(word2idx)

def encode_pair(q, a, max_len=28):
    q_ids = [word2idx.get(w, UNK) for w in clean_text(q).split()][:12]
    a_ids = [word2idx.get(w, UNK) for w in clean_text(a).split()][:12]
    return (q_ids + [SEP] + a_ids + [EOS])[:max_len]

# 3. INSTRUMENT 1: SYMPHONYGPT (3-Layer Causal Transformer)
class SymphonyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=160, nhead=4, num_layers=3, max_len=32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=320, dropout=0.1, batch_first=True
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

    def neural_reply(self, sentence, max_new=14):
        self.eval()
        with torch.no_grad():
            q_ids = [word2idx.get(w, UNK) for w in clean_text(sentence).split()][:12]
            tokens = q_ids + [SEP]
            words = []
            for _ in range(max_new):
                x = torch.tensor([tokens[-28:]])
                logits = self.forward(x)[0, -1]
                logits[UNK] = -1e9
                logits[PAD] = -1e9
                logits[SEP] = -1e9
                probs = torch.softmax(logits / 0.35, dim=0)
                next_id = torch.multinomial(probs, 1).item()
                if next_id == EOS:
                    break
                words.append(idx2word.get(next_id, ""))
                tokens.append(next_id)
            return " ".join(words)

model = SymphonyGPT(vocab_size)
print(f"SymphonyGPT Brain Size: {sum(p.numel() for p in model.parameters()):,} parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

def make_batches(pairs, batch_size=64):
    random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        seqs = [encode_pair(q, a) for q, a in batch]
        max_len = max(len(s) for s in seqs)
        padded = torch.tensor([s + [PAD]*(max_len - len(s)) for s in seqs])
        yield padded[:, :-1], padded[:, 1:]

epochs = 12
start = time.time()
print(f"Training Symphony's neural core ({epochs} rounds)...")
for epoch in range(epochs):
    model.train()
    for x_b, y_b in make_batches(pairs, batch_size=64):
        optimizer.zero_grad()
        out = model(x_b)
        loss = loss_fn(out.reshape(-1, vocab_size), y_b.reshape(-1))
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 4 == 0:
        print(f"  Round {epoch+1}/{epochs} complete ({time.time() - start:.1f}s)")

torch.save({
    "model_state": model.state_dict(),
    "word2idx": word2idx,
    "idx2word": idx2word
}, "symphony_gpt.pth")

# 4. INSTRUMENT 2: SAFE MATH SOLVER
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

def try_math(text):
    expr = re.sub(r"[^0-9\+\-\*\/\(\)\.]", "", text)
    if any(op in expr for op in ["+", "-", "*", "/"]) and any(c.isdigit() for c in expr):
        try:
            def eval_node(node):
                if isinstance(node, ast.Constant):
                    return node.value
                elif isinstance(node, ast.BinOp):
                    return OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
                raise ValueError()
            result = eval_node(ast.parse(expr, mode="eval").body)
            return f"{expr} = {result}"
        except Exception:
            return None
    return None

# 5. INSTRUMENT 3: MULTI-SOURCE RESEARCH SYNTHESIZER
def deep_research(query):
    snippets = []
    try:
        results = list(DDGS().text(query, max_results=2))
        for r in results:
            if r.get("body"):
                snippets.append(r["body"].strip())
    except Exception:
        pass

    if not snippets:
        try:
            topic = re.sub(r"^(what is|who is|where is|tell me about|explain)\s+", "", query.lower()).strip("? ")
            snippets.append(wikipedia.summary(topic, sentences=2))
        except Exception:
            pass

    return " ".join(snippets[:2]) if snippets else None

# 6. SYMPHONY ORCHESTRATOR
def ask_symphony(user_msg):
    msg = user_msg.lower().strip()
    chat_triggers = {"hi", "hello", "hey", "who are you", "what is your name", "how are you", "thank you", "thanks", "bye"}

    math_ans = try_math(msg)
    if math_ans:
        return f"[Symphony Math] {math_ans}"

    if msg in chat_triggers or len(msg.split()) <= 1:
        return f"[Symphony Neural] {model.neural_reply(user_msg)}"

    print("  (Symphony is researching...)")
    research = deep_research(user_msg)
    if research:
        return f"[Symphony Research] {research}"

    return f"[Symphony Neural] {model.neural_reply(user_msg)}"

print("\nSymphony Flagship is online! Ask anything below (or type 'quit'):\n")

while True:
    user_msg = input("You: ")
    if user_msg.lower() == "quit":
        break
    print(f"Symphony: {ask_symphony(user_msg)}\n")
