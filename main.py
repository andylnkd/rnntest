import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import urllib.request
import ssl
import zipfile
import os

# Create unverified SSL context for development
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

# Download Shakespeare dataset (~5MB)
def download_data():
    if not os.path.exists('shakespeare.txt'):
        url = 'https://cs.stanford.edu/people/karpathy/char-rnn/shakespeare_input.txt'
        # Create request with unverified context
        req = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(req, context=ssl_context) as response:
                with open('shakespeare.txt', 'wb') as f:
                    f.write(response.read())
        except Exception as e:
            print(f"Could not download dataset: {e}")
            print("Please download manually from: https://cs.stanford.edu/people/karpathy/char-rnn/shakespeare_input.txt")
            return ""
    
    with open('shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    return text

# Rest of your code remains the same...
# Prepare data
text = download_data()
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

# Hyperparameters
context_length = 25
embedding_dim = 32
hidden_dim = 128
learning_rate = 0.002
epochs = 3

# Convert text to tensor
def text_to_tensor(text):
    return torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)

# Create training batches
def get_batches(text_tensor, batch_size=32):
    data_len = len(text_tensor) - context_length
    indices = torch.randperm(data_len)
    
    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        x = torch.stack([text_tensor[idx:idx+context_length] for idx in batch_indices])
        y = torch.stack([text_tensor[idx+1:idx+context_length+1] for idx in batch_indices])
        yield x, y

# Model definition
class MiniLLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(MiniLLM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        output, hidden = self.rnn(emb, hidden)
        logits = self.fc(output)
        return logits, hidden

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MiniLLM(vocab_size, embedding_dim, hidden_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

# Training loop
text_tensor = text_to_tensor(text).to(device)
print(f"Training on {len(text_tensor)} characters...")
print(f"Vocabulary size: {vocab_size}")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    batch_count = 0
    
    for x_batch, y_batch in get_batches(text_tensor):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        logits, _ = model(x_batch)
        loss = criterion(logits.reshape(-1, vocab_size), y_batch.reshape(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
        
        if batch_count % 50 == 0:
            print(f"Batch {batch_count}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / batch_count
    print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")

# Text generation function
def generate_text(model, start_str, length=200):
    model.eval()
    with torch.no_grad():
        context = torch.tensor([char_to_idx[c] for c in start_str], dtype=torch.long).unsqueeze(0).to(device)
        hidden = None
        generated = start_str
        
        for _ in range(length):
            logits, hidden = model(context[:, -1:], hidden)
            probs = torch.softmax(logits[:, -1], dim=-1)
            next_char_idx = torch.multinomial(probs, 1).item()
            next_char = idx_to_char[next_char_idx]
            generated += next_char
            context = torch.cat([context, torch.tensor([[next_char_idx]], device=device)], dim=1)
        
        return generated

# Generate sample text
print("\n" + "="*50)
print("Generated Text Sample:")
print("="*50)
print(generate_text(model, "To be or not to be", 300))