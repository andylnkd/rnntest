import torch

# Load the state dict
state_dict = torch.load('state_dict.pth')

# Convert to ASCII-readable format
print("State Dictionary Contents:")
print("=" * 40)

for key, value in state_dict.items():
    print(f"\nKey: {key}")
    print(f"Shape: {value.shape}")
    print(f"Data type: {value.dtype}")
    print(f"Values:")
    print(value)
    print("-" * 30)

# Save as text file
with open('state_dict_ascii.txt', 'w') as f:
    f.write("State Dictionary Contents:\n")
    f.write("=" * 40 + "\n")
    
    for key, value in state_dict.items():
        f.write(f"\nKey: {key}\n")
        f.write(f"Shape: {value.shape}\n")
        f.write(f"Data type: {value.dtype}\n")
        f.write(f"Values:\n")
        f.write(str(value) + "\n")
        f.write("-" * 30 + "\n")

print("\nASCII version saved to 'state_dict_ascii.txt'") 