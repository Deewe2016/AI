import difflib
import os
import warnings
warnings.filterwarnings("ignore")

import re, math, torch, wikipedia
import torch.nn as nn
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
from ddgs import DDGS
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)

INTENT_PHRASES = {
    "thx": "You're welcome! Let me know if you want to look up anything else.",
    "thanks": "You're welcome! Let me know if you want to look up anything else.",
    "tysm": "You're welcome! Let me know if you want to look up anything else.",
    "thank you": "You're welcome! Let me know if you want to look up anything else.",
    "bye": "See you later! Come back anytime you have a question.",
    "goodbye": "See you later! Come back anytime you have a question.",
    "lol": "Glad that was funny! What do you want to ask next?",
    "haha": "Glad that was funny! What do you want to ask next?",
    "nice": "Right? Let me know if you want to explore another topic.",
    "cool": "Nice! What else are you curious about?",

    "ok": "Got it! What would you like to ask next?",
    "okay": "Got it! What would you like to ask next?",
    "alright": "Got it! What would you like to ask next?",
    "sure": "Got it! What would you like to ask next?",
    "got it": "Got it! What would you like to ask next?",
    "i dont know": "No worries! You can ask me about a topic, a quick fact, or just say hi.",
    "idk": "No worries! You can ask me about a topic, a quick fact, or just say hi.",
    "nothing": "No worries! Let me know whenever you want to look something up.",
}

NAME_PHRASES = ["what is your name", "whats your name", "who are you", "your name"]

def match_intent(text, model_name):
    if not text:
        return None
    # Check name questions with fuzzy matching (cutoff=0.65 catches most typos)
    if difflib.get_close_matches(text, NAME_PHRASES, n=1, cutoff=0.65):
        return f"My name is {model_name}."
    # Check casual words/phrases with fuzzy matching
    hits = difflib.get_close_matches(text, INTENT_PHRASES.keys(), n=1, cutoff=0.7)
    if hits:
        return INTENT_PHRASES[hits[0]]
    return None




def is_relevant_snippet(query, snippet):
    if not snippet:
        return False
    stop = {"the", "a", "an", "is", "are", "was", "were", "what", "who", "where", "when", "why", "how", "of", "in", "on", "to", "for", "with", "and", "or", "tell", "me", "about", "define", "explain"}
    q_words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in stop and len(w) > 2]
    if not q_words:
        return True
    s_low = snippet.lower()
    return any(w in s_low for w in q_words)


def web_search(q, max_sents=4):
    res = _raw_web_search(q, max_sents)
    if res and not is_relevant_snippet(q, res):
        return None
    return res

def clean_gpt_reply(text):
    if not text:
        return "I'm not sure about that one—try asking a factual question or rephrasing!"
    words = text.lower().split()
    # If too short or repetitive (like "the first the above the ftb..."), return a clean fallback
    if len(words) >= 6 and len(set(words)) / len(words) < 0.65:
        return "I'm not sure about that one—try asking a factual question or rephrasing!"
    if words.count("the") >= 3 and len(words) <= 10:
        return "I'm not sure about that one—try asking a factual question or rephrasing!"
    return text

def format_reply(text):
    if not text:
        return ""
    # Strip Wikipedia section headers (== Heading ==) and citation numbers ([1], [6][7][8])
    text = re.sub(r"={2,}\s*[^=]+?\s*={2,}", " ", text)
    text = re.sub(r"\[\d+\]", "", text)
    # Remove noisy parentheticals like (French: ...)
    text = re.sub(r"\s*\([^)]{0,60}\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    sents = [s.strip() for s in re.split(r"(?<!\blit)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\betc)(?<=[.!?])\s+", text) if len(s.strip()) > 12]
    if not sents:
        return text
    if len(sents) <= 2 and len(text) < 200:
        return " ".join(sents)

    # Keep up to 3 concise bullet points
    concise = []
    for s in sents[:3]:
        words = s.split()
        if len(words) > 22:
            s = " ".join(words[:22]).rstrip(",;:") + "..."
        concise.append(f"<li>{s}</li>")
    return f'<ul class="harmony-list">{"".join(concise)}</ul>'


def run_pulse(msg):
    vec = torch.zeros(len(p_v))
    for w in msg.lower().split():
        if w in p_v: vec[p_v[w]] = 1.0
    with torch.no_grad():
        return f"Detected intent: {p_c[torch.argmax(p_mod(vec)).item()]}"

# --- 2. SOLO ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class SoloTransformer(nn.Module):
    def __init__(self, vs, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vs, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=num_layers, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.fc = nn.Linear(d_model, vs)
    def forward(self, src, trg):
        mask = nn.Transformer.generate_square_subsequent_mask(trg.size(1))
        return self.fc(self.transformer(self.pos(self.embedding(src)), self.pos(self.embedding(trg)), tgt_mask=mask, src_key_padding_mask=(src == 0), tgt_key_padding_mask=(trg == 0)))

s_ck = torch.load("solo_transformer.pth", weights_only=True)
s_w2i, s_i2w = s_ck["word2idx"], s_ck["idx2word"]
s_mod = SoloTransformer(len(s_w2i))
s_mod.load_state_dict(s_ck["model_state"])
s_mod.eval()

def run_solo(msg):
    clean = " ".join(re.sub(r"[^a-zA-Z0-9\s\?\!\.\'\+\-\=\*\/]", "", msg.lower()).split())
    src = torch.tensor([[s_w2i.get(w, 3) for w in clean.split()][:17] + [2]])
    trg, words = torch.tensor([[1]]), []
    with torch.no_grad():
        for _ in range(18):
            logits = s_mod(src, trg)[0, -1]
            logits[3] = logits[0] = -1e9
            nid = torch.multinomial(torch.softmax(logits / 0.5, dim=0), 1).item()
            if nid == 2: break
            words.append(s_i2w.get(nid, ""))
            trg = torch.cat([trg, torch.tensor([[nid]])], dim=1)
    return " ".join(words) or "Tell me more!"

# --- 3. HARMONY & SYMPHONY ---
class CausalGPT(nn.Module):
    def __init__(self, vs, d_model, nhead=4, num_layers=2, max_len=32):
        super().__init__()
        self.tok_emb = nn.Embedding(vs, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, dropout=0.1, batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vs)
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(0, T).unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(T)
        return self.fc(self.blocks(self.tok_emb(x) + self.pos_emb(pos), mask=mask, is_causal=True))

def gen_gpt(mod, w2i, i2w, msg, ctx=24, temp=0.3):
    clean = " ".join(re.sub(r"[^a-zA-Z0-9\s\?\!\.\'\+\-\=\*\/\,]", "", msg.lower()).split())
    tokens = [w2i.get(w, 3) for w in clean.split()][:12] + [1]
    words = []
    with torch.no_grad():
        for _ in range(14):
            logits = mod(torch.tensor([tokens[-ctx:]]))[0, -1]
            logits[0] = logits[1] = logits[3] = -1e9
            nid = torch.multinomial(torch.softmax(logits / temp, dim=0), 1).item()
            if nid == 2: break
            words.append(i2w.get(nid, ""))
            tokens.append(nid)
    return " ".join(words)

h_ck = torch.load("harmony_v3.pth", weights_only=True)
h_w2i, h_i2w = h_ck["word2idx"], h_ck["idx2word"]
h_mod = CausalGPT(len(h_w2i), 128, num_layers=4)
h_mod.load_state_dict(h_ck["model_state"])
h_mod.eval()

y_ck = torch.load("symphony_gpt.pth", weights_only=True)
y_w2i, y_i2w = y_ck["word2idx"], y_ck["idx2word"]
y_mod = CausalGPT(len(y_w2i), 160, num_layers=3)
y_mod.load_state_dict(y_ck["model_state"])
y_mod.eval()
# --- 4. MEMORY & MATH ---
SERVER_MEMORY = []
CASUAL_WORDS = {"hi", "hello", "hey", "yo", "sup", "huh", "what", "lol", "haha", "ok", "okay", "cool", "nice", "wow", "bruh", "who are you", "what is your name", "how are you", "thank you", "thanks", "bye"}

def extract_topic(text):
    return re.sub(r"^(who is|what is|what are|where is|tell me about|explain|how old is|when was)\s+", "", text.lower()).strip("?.! ")

def build_context_query(msg, history):
    global SERVER_MEMORY
    past_users = [m["text"] for m in history[:-1] if m.get("role") == "user"] if history else list(SERVER_MEMORY)
    SERVER_MEMORY.append(msg)
    if len(SERVER_MEMORY) > 6:
        SERVER_MEMORY.pop(0)
    if not past_users:
        return msg
    follow_ups = {"he", "she", "it", "they", "them", "his", "her", "its", "their", "that", "this", "those", "why", "how", "more", "else"}
    words = set(re.findall(r"[a-z]+", msg.lower()))
    if words & follow_ups or len(msg.split()) <= 4:
        topic = extract_topic(past_users[-1])
        clean_f = re.sub(r"\b(he|she|it|they|them|his|her|its|their|that|this)\b", topic, msg.lower())
        return clean_f if topic in clean_f else f"{topic} {clean_f}".strip()
    return msg

TRANS = standard_transformations + (implicit_multiplication_application,)

def try_math(text):
    clean = re.sub(r"(what is|solve for x|solve|find x|if|then|\?|,|\s)", "", text.lower())
    clean = re.sub(r"[^0-9x\+\-\*\/\(\)\.\=\^]", "", clean).replace("^", "**")
    if not clean or not any(c.isdigit() for c in clean):
        return None
    try:
        x = sp.Symbol("x")
        if "=" in clean:
            ls, rs = clean.split("=", 1)
            sol = sp.solve(sp.Eq(parse_expr(ls, local_dict={"x": x}, transformations=TRANS), parse_expr(rs, local_dict={"x": x}, transformations=TRANS)), x)
            if sol:
                return f"For {ls} = {rs}, x = {', '.join(str(s) for s in sol)}."
        elif any(op in clean for op in ["+", "-", "*", "/"]):
            return f"{clean} = {parse_expr(clean, transformations=TRANS)}."
    except Exception:
        return None
    return None

# --- 5. CLEAN RESEARCH & BULLET FORMATTING ---
def _raw_web_search(q, max_sents=4):
    try:
        topic = re.sub(r"^(what is a|what is an|what is the|what is|who is|where is|tell me about|explain|how old is)\s+", "", q.lower()).strip("?.! ")
        if "how old is" in q.lower():
            topic += " age"
        summary = wikipedia.summary(topic, sentences=max_sents, auto_suggest=True)
        if summary and len(summary) > 30:
            return summary
    except Exception:
        pass

    out = []
    try:
        for r in DDGS().text(q, max_results=2):
            body = r.get("body", "").strip()
            if body:
                if body.endswith("...") or body.endswith("…"):
                    parts = re.split(r'(?<=[.!?])\s+', body)
                    if len(parts) > 1:
                        body = " ".join(parts[:-1])
                out.append(body)
    except Exception:
        pass
    return " ".join(out) if out else None

def make_bold_lead(sentence):
    words = sentence.split()
    if len(words) >= 5:
        lead = " ".join(words[:3]).rstrip(",;:")
        rest = " ".join(words[3:])
        return f"<strong>{lead}:</strong> {rest}"
    return sentence

def polish(text, query=""):
    if not text:
        return text
    text = re.sub(r"See full list on [a-zA-Z0-9.-]+\.?", "", text)
    text = re.sub(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}, \d{4}\s*[-–—]\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r'\bi\b', 'I', text)
    for name in ["Pulse", "Solo", "Harmony", "Symphony"]:
        text = re.sub(rf'\b{name.lower()}\b', name, text)

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 3 and not s.strip().endswith("...")]
    if not sentences:
        return f"<p>{text}</p>"
    sentences = [s if s[-1] in ".!?" else s + "." for s in sentences[:4]]

    if len(sentences) == 1:
        return f"<p>{sentences[0]}</p>"

    topic = re.sub(r"^(what is a|what is an|what is the|what is|who is|where is|tell me about|explain)\s+", "", query.lower()).strip("?.! ").title()
    heading = f"<h3>Key Facts About {topic}</h3>" if topic and len(topic) < 35 else "<h3>Key Details</h3>"

    lead = f"<p>{sentences[0]}</p>"
    items = "".join(f"<li>{make_bold_lead(s)}</li>" for s in sentences[1:])
    return f"{lead}{heading}<ul>{items}</ul>"

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    d = request.json
    m, raw_msg, hist = d.get("model", "symphony"), d.get("message", ""), d.get("history", [])
    raw_low = re.sub(r"[?!.,]", "", raw_msg.lower()).strip()
    is_casual = raw_low in CASUAL_WORDS
    msg = raw_msg if (is_casual or re.match(r"^(who|what|where|when|why|how)\b", raw_low)) else build_context_query(raw_msg, hist)

    if re.search(r"\b(your|ur)\s+(nam|name|nme)\b|\bwho are you\b", raw_low):
        name = "Harmony" if m == "harmony" else ("Pulse" if m == "pulse" else ("Solo" if m == "solo" else "Symphony"))
        return jsonify({"reply": f"My name is {name}."})
    if raw_low in {"ok", "oka", "okay", "okey", "oki", "okie", "k", "kk", "alright", "cool", "got it", "sure", "yep", "yes", "yeah"}:
        return jsonify({"reply": "Got it! What would you like to ask next?"})
    if raw_low in {"idk", "i dont know", "i don't know", "dunno", "not sure", "nothing", "nm", "nvm"}:
        return jsonify({"reply": "No worries! You can ask me about a topic, a quick fact, or just say hi."})
    if re.search(r"\b(best thing|favorite|favourite|meaning of life)\b", raw_low):
        return jsonify({"reply": "That depends on who you ask! Some people say good food, music, or spending time with friends and family. What about you?"})
    m_like = re.match(r"^(?:i\s+(?:really\s+)?(?:like|love|enjoy|prefer)|my\s+fav(?:ou?rite)?\s+is)\s+(.+)$", raw_low)
    if m_like:
        topic = m_like.group(1).strip()
        if difflib.get_close_matches(topic, ["stem", "science", "robotics", "engineering"], n=1, cutoff=0.75):
            if difflib.get_close_matches(topic, ["stem"], n=1, cutoff=0.75):
                return jsonify({"reply": "STEM (science, technology, engineering, and math) is awesome! Are you into coding, robotics, building, or something else?"})
        label = "STEM" if topic == "stem" else topic.capitalize()
        return jsonify({"reply": f"{label} is a great pick! What do you like most about it?"})

    # 1. Catch typos in greetings FIRST (e.g. "helo", "hllo", "hii", "heyy")
    _greet_words = ["hi", "hey", "hello", "yo", "sup", "hola", "greetings", "howdy"]
    _first_word = raw_low.split()[0] if raw_low.split() else ""
    if len(raw_low.split()) <= 2 and (
        _first_word in _greet_words
        or difflib.get_close_matches(_first_word, _greet_words, n=1, cutoff=0.72)
    ):
        return jsonify({"reply": "Hey! How can I help you today?"})

    # 2. Only hit Wikipedia for real questions/lookups (not casual 4-word chats)
    _is_question = bool(
        raw_msg.strip().endswith("?")
        or re.match(r"^(who|what|where|when|why|how|which|explain|define|tell me|can you)\b", raw_low)
    )
    if not _is_question:
        return jsonify({"reply": f"Gotcha! Feel free to ask me a question about {raw_low} or anything else."})
    if m == "pulse":
        res = run_pulse(msg)
    elif m == "solo":
        res = run_solo(msg)
    elif m == "harmony":
        res = clean_gpt_reply(gen_gpt(h_mod, h_w2i, h_i2w, msg, 24, 0.3)) if is_casual else (web_search(msg, 4) or clean_gpt_reply(gen_gpt(h_mod, h_w2i, h_i2w, msg, 24, 0.3)))
    else:
        res = try_math(raw_msg.lower().strip()) or (clean_gpt_reply(gen_gpt(y_mod, y_w2i, y_i2w, msg, 28, 0.35)) if is_casual else (web_search(msg, 4) or clean_gpt_reply(gen_gpt(y_mod, y_w2i, y_i2w, msg, 28, 0.35))))
    return jsonify({"reply": format_reply(res)})


@app.route("/search", methods=["POST"])
def search_route():
    data = request.get_json(silent=True) or {}
    q = (data.get("q") or data.get("query") or data.get("message") or "").strip()
    if not q:
        return jsonify({"error": "Missing query"}), 400
    return jsonify({"query": q, "results": web_search(q)})

if __name__ == "__main__":
    print("\nHARMONY SERVER READY!")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
