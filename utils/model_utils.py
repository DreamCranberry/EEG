import torch

import torch.nn as nn

class EEGNet(nn.Module):

    def __init__(self, n_channels=22, n_classes=4, n_samples=1001,

                 F1=8, D=2, F2=16, kernel_length=64, drop_rate=0.3):

        super(EEGNet, self).__init__()

        self.F1 = F1

        self.D = D

        self.F2 = F2



        self.block1 = nn.Sequential(

            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),

            nn.BatchNorm2d(F1),

        )



        self.block2 = nn.Sequential(

            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),

            nn.BatchNorm2d(F1 * D),

            nn.ELU(),

            nn.AvgPool2d((1, 4)),

            nn.Dropout(drop_rate),

        )



        self.block3 = nn.Sequential(

            nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False),

            nn.BatchNorm2d(F2),

            nn.ELU(),

            nn.AvgPool2d((1, 8)),

            nn.Dropout(drop_rate),

        )



        tmp = torch.zeros(1, 1 ,n_channels, n_samples)

        with torch.no_grad():

            tmp_out = self.block3(self.block2(self.block1(tmp)))

        flatten_size = tmp_out.numel()



        self.classifier = nn.Linear(flatten_size, n_classes)



    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.block1(x)

        x = self.block2(x)

        x = self.block3(x)

        x = x.flatten(1)

        x = self.classifier(x)

        return x





if __name__ == "__main__":

    """

    Test function for model_utils module

    """

    print("="*60)

    print("Testing model_utils module")

    print("="*60)

    

    # Test 1: Model initialization

    print("\n[TEST 1] Model initialization")

    model = EEGNet(n_channels=22, n_classes=4, n_samples=1001)

    print(f"  Model created successfully")

    print(f"  Parameters: F1={model.F1}, D={model.D}, F2={model.F2}")

    

    # Count parameters

    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  Total parameters: {total_params:,}")

    print(f"  Trainable parameters: {trainable_params:,}")

    

    # Test 2: Forward pass

    print("\n[TEST 2] Forward pass")

    model.eval()

    batch_size = 4

    n_channels = 22

    n_samples = 1001

    

    test_input = torch.randn(batch_size, n_channels, n_samples)

    with torch.no_grad():

        output = model(test_input)

    

    print(f"  Input shape: {test_input.shape}")

    print(f"  Output shape: {output.shape}")

    print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    

    # Test 3: Different batch sizes

    print("\n[TEST 3] Different batch sizes")

    for bs in [1, 8, 16]:

        test_input = torch.randn(bs, n_channels, n_samples)

        with torch.no_grad():

            output = model(test_input)

        print(f"  Batch size {bs}: output shape {output.shape}")

    

    # Test 4: Model structure

    print("\n[TEST 4] Model structure")

    print(f"  Block 1: {model.block1}")

    print(f"  Block 2: {model.block2}")

    print(f"  Block 3: {model.block3}")

    print(f"  Classifier: {model.classifier}")

    

    print("\n" + "="*60)

    print("model_utils module test completed successfully!")

    print("="*60)

