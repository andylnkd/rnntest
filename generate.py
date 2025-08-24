import torch
import torch.nn as nn
import math

# Model classes (copy from your main script)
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

class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoding = PositionalEncoding(embedding_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(embedding_dim, vocab_size)
        
    def forward(self, x):
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        logits = self.fc(x)
        return logits

def generate_text(model, char_to_idx, idx_to_char, start_str, length=200, device='cpu', temperature=0.8):
    model.eval()
    with torch.no_grad():
        context = torch.tensor([char_to_idx[c] for c in start_str], dtype=torch.long).unsqueeze(0).to(device)
        generated = start_str
        
        for _ in range(length):
            logits = model(context)
            logits = logits[:, -1] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_char_idx = torch.multinomial(probs, 1).item()
            next_char = idx_to_char[next_char_idx]
            generated += next_char
            context = torch.cat([context, torch.tensor([[next_char_idx]], device=device)], dim=1)
            if context.size(1) > 100:
                context = context[:, -100:]
        
        return generated

def main():
    # Check if model file exists
    import os
    if not os.path.exists('shakespeare_transformer.pth'):
        print("Model file not found! Run training first.")
        return
    
    print("Loading model...")
    checkpoint = torch.load('shakespeare_transformer.pth', map_location='cpu')
    
    # Recreate model
    model = MiniTransformer(
        vocab_size=checkpoint['vocab_size'],
        embedding_dim=checkpoint['embedding_dim'],
        num_heads=checkpoint['num_heads'],
        hidden_dim=checkpoint['hidden_dim'],
        num_layers=checkpoint['num_layers']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    char_to_idx = checkpoint['char_to_idx']
    idx_to_char = checkpoint['idx_to_char']
    
    print("Model loaded successfully!")
    print(f"Vocabulary size: {len(char_to_idx)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Interactive generation
    print("\n=== Shakespeare Generator ===")
    print("Enter starting text (or 'quit' to exit)")
    
    while True:
        prompt = input("\nStarting text: ")
        if prompt.lower() == 'quit':
            break
        if not prompt:
            prompt = "The "
            
        try:
            result = generate_text(model, char_to_idx, idx_to_char, prompt, length=200, temperature=0.8)
            print(f"\nGenerated:")
            print("=" * 50)
            print(result)
            print("=" * 50)
        except KeyError as e:
            print(f"Error with character: {e}")

if __name__ == "__main__":
    main()