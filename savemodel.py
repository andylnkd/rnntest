import torch
import os

# Load your existing checkpoint (from training)
checkpoint = torch.load('model_checkpoint_epoch_3.pth', map_location='cpu')  # or whatever your checkpoint file is called

# Add the missing information to the checkpoint
checkpoint.update({
    'char_to_idx': char_to_idx,  # These should be available from your training script
    'idx_to_char': idx_to_char,
    'vocab_size': vocab_size,
    'embedding_dim': embedding_dim,
    'num_heads': num_heads,
    'hidden_dim': hidden_dim,
    'num_layers': num_layers,
    'context_length': context_length
})

# Save the complete model
torch.save(checkpoint, 'shakespeare_transformer.pth')
print("Model saved successfully!")