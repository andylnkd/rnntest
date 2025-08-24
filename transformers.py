import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import os
import matplotlib.pyplot as plt

# Download data function (same as before)
def download_data():
    if not os.path.exists('shakespeare.txt'):
        import urllib.request
        import ssl
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        
        url = 'https://cs.stanford.edu/people/karpathy/char-rnn/shakespeare_input.txt'
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, context=ssl_context) as response:
                with open('shakespeare.txt', 'wb') as f:
                    f.write(response.read())
        except Exception as e:
            print(f"Download failed: {e}")
            return ""
    
    with open('shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    return text

# Prepare data (same as before)
text = download_data()
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

# Hyperparameters
context_length = 32
embedding_dim = 64
num_heads = 4
hidden_dim = 128
num_layers = 2
learning_rate = 0.001
epochs = 3

# Convert text to tensor (same as before)
def text_to_tensor(text):
    return torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)

# Create training batches (same as before)
def get_batches(text_tensor, batch_size=16):
    data_len = len(text_tensor) - context_length
    indices = torch.randperm(data_len)
    
    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        x = torch.stack([text_tensor[idx:idx+context_length] for idx in batch_indices])
        y = torch.stack([text_tensor[idx+1:idx+context_length+1] for idx in batch_indices])
        yield x, y

# Positional Encoding (Transformer-specific)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# Simplified Transformer Model
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoding = PositionalEncoding(embedding_dim)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output projection
        self.fc = nn.Linear(embedding_dim, vocab_size)
        
    def forward(self, x):
        # Embedding + Positional encoding
        x = self.embedding(x) * math.sqrt(embedding_dim)
        x = self.pos_encoding(x)
        
        # Transformer processing
        x = self.transformer(x)
        
        # Output projection
        logits = self.fc(x)
        return logits

# Initialize model and training components
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MiniTransformer(vocab_size, embedding_dim, num_heads, hidden_dim, num_layers).to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

# Data preparation
text_tensor = text_to_tensor(text).to(device)
print(f"Training Transformer on {len(text_tensor)} characters...")
print(f"Vocabulary size: {vocab_size}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Training with loss tracking
loss_history = []
batch_numbers = []
epoch_losses = []

print("Starting training...")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    batch_count = 0
    epoch_batch_losses = []
    
    for x_batch, y_batch in get_batches(text_tensor):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits.reshape(-1, vocab_size), y_batch.reshape(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
        
        # Store loss for visualization
        loss_history.append(loss.item())
        batch_numbers.append(epoch * len(text_tensor) // 16 + batch_count)  # Approximate global batch number
        epoch_batch_losses.append(loss.item())
        
        if batch_count % 50 == 0:
            print(f"Batch {batch_count}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / batch_count
    epoch_losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")

# Add this at the very end of main.py, after training completes
print("Saving trained model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'char_to_idx': char_to_idx,
    'idx_to_char': idx_to_char,
    'vocab_size': vocab_size,
    'embedding_dim': embedding_dim,
    'num_heads': num_heads,
    'hidden_dim': hidden_dim,
    'num_layers': num_layers,
    'context_length': context_length,
    'final_training_loss': loss_history[-1] if loss_history else None
}, 'shakespeare_transformer.pth')

print("Model saved successfully as 'shakespeare_transformer.pth'!")
print(f"Model size: {sum(p.numel() for p in model.parameters()):,} parameters")
# Visualization function
def plot_training_curves(loss_history, batch_numbers, epoch_losses):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Batch loss curve (every 10th point for clarity)
    plot_indices = range(0, len(loss_history), 10)  # Plot every 10th point
    ax1.plot([batch_numbers[i] for i in plot_indices], 
             [loss_history[i] for i in plot_indices], 
             'b-', alpha=0.7, linewidth=1)
    ax1.set_xlabel('Batch Number')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss per Batch')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Epoch average losses
    ax2.plot(range(1, len(epoch_losses) + 1), epoch_losses, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Average Loss')
    ax2.set_title('Average Loss per Epoch')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on epoch plot
    for i, loss in enumerate(epoch_losses):
        ax2.annotate(f'{loss:.3f}', (i+1, loss), textcoords="offset points", 
                    xytext=(0,10), ha='center')
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Final loss: {loss_history[-1]:.4f}")
    print(f"Best loss: {min(loss_history):.4f}")
    print(f"Loss improvement: {loss_history[0] - loss_history[-1]:.4f}")

# Display training curves
print("\nGenerating training visualization...")
plot_training_curves(loss_history, batch_numbers, epoch_losses)

# Text generation function
def generate_text(model, start_str, length=200):
    model.eval()
    with torch.no_grad():
        context = torch.tensor([char_to_idx[c] for c in start_str], dtype=torch.long).unsqueeze(0).to(device)
        generated = start_str
        
        for _ in range(length):
            # Get predictions for entire context
            logits = model(context)
            # Take prediction for last token
            probs = torch.softmax(logits[:, -1], dim=-1)
            next_char_idx = torch.multinomial(probs, 1).item()
            next_char = idx_to_char[next_char_idx]
            generated += next_char
            # Add new token to context
            context = torch.cat([context, torch.tensor([[next_char_idx]], device=device)], dim=1)
            # Keep context length manageable
            if context.size(1) > context_length:
                context = context[:, -context_length:]
        
        return generated

# Generate sample text
print("\n" + "="*50)
print("Transformer Generated Text Sample:")
print("="*50)
print(generate_text(model, "To be or not to be", 300))

# Final model stats
print(f"\nModel Summary:")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Vocabulary size: {vocab_size}")
print(f"Embedding dimension: {embedding_dim}")
print(f"Context length: {context_length}")