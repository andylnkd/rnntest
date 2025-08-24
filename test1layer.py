import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

model = MyModel()
state_dict = model.state_dict()
#save the state_dict to a file
torch.save(state_dict, 'state_dict.pth')
print(state_dict.keys())
