import torch
import torch.nn as nn

# 1. TRAINING DATA
training_data = [
    ("hello there", 0), ("hi friend", 0), ("good morning", 0), ("hey how are you", 0),
    ("what is the weather", 1), ("how does this work", 1), ("can you help me", 1), ("where is the file", 1),
    ("server is down", 2), ("fix this immediately", 2), ("critical error now", 2), ("emergency alert", 2)
]
categories = ["Greeting", "Question", "Urgent"]

# 2. VOCABULARY
vocab = {}
for text, _ in training_data:
    for word in text.split():
        if word not in vocab:
            vocab[word] = len(vocab)

def text_to_numbers(text):
    vec = torch.zeros(len(vocab))
    for word in text.lower().split():
        if word in vocab:
            vec[vocab[word]] = 1.0
    return vec

# 3. NEURAL NETWORK ("Pulse")
class PulseNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.layer2(self.relu(self.layer1(x)))

model = PulseNet(len(vocab), 16, len(categories))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 4. TRAIN
print("Training Pulse...")
for epoch in range(200):
    for text, label in training_data:
        optimizer.zero_grad()
        loss = loss_fn(model(text_to_numbers(text)), torch.tensor(label))
        loss.backward()
        optimizer.step()

torch.save({"model_state": model.state_dict(), "vocab": vocab, "categories": categories}, "pulse_model.pth")
print("Pulse is trained and saved! Type a message below (or 'quit' to exit):\n")

# 5. CHAT / TEST LOOP
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break
    with torch.no_grad():
        guess = torch.argmax(model(text_to_numbers(user_input))).item()
        print(f"Pulse: {categories[guess]}\n")
