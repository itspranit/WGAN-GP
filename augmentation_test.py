import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms
from model import Generator
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Running Experiment on: {DEVICE}")
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.classifier(self.features(x))
def train_and_evaluate(train_loader, test_loader, epochs=10):
    model = SimpleCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images.to(DEVICE))
            loss = criterion(outputs, labels.to(DEVICE))
            loss.backward()
            optimizer.step()
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels.to(DEVICE)).sum().item()
    return (correct / total) * 100
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
train_data = torchvision.datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
test_data = torchvision.datasets.FashionMNIST(root="./data", train=False, transform=transform, download=True)
def extract_tensors(indices, dataset):
    images = torch.stack([dataset[i][0] for i in indices])
    labels = torch.tensor([0 if dataset[i][1] == 7 else 1 for i in indices])
    return images, labels
sneaker_idx_train = [i for i, (_, label) in enumerate(train_data) if label == 7]
boot_idx_train = [i for i, (_, label) in enumerate(train_data) if label == 9]
sneaker_idx_test = [i for i, (_, label) in enumerate(test_data) if label == 7][:1000]
boot_idx_test = [i for i, (_, label) in enumerate(test_data) if label == 9][:1000]
test_img, test_lbl = extract_tensors(sneaker_idx_test + boot_idx_test, test_data)
test_loader = DataLoader(TensorDataset(test_img, test_lbl), batch_size=64, shuffle=False)
base_img, base_lbl = extract_tensors(sneaker_idx_train[:500] + boot_idx_train[:50], train_data)
baseline_loader = DataLoader(TensorDataset(base_img, base_lbl), batch_size=32, shuffle=True)
print("Generating 450 synthetic Ankle Boots from your saved model...")
gen = Generator(100, 1).to(DEVICE)
gen.load_state_dict(torch.load("generator_final.pth", map_location=DEVICE))
gen.eval()
with torch.no_grad():
    noise = torch.randn(450, 100, 1, 1).to(DEVICE)
    fake_boots = gen(noise).cpu()
    fake_labels = torch.ones(450, dtype=torch.long)
aug_img = torch.cat([base_img, fake_boots], dim=0)
aug_lbl = torch.cat([base_lbl, fake_labels], dim=0)
aug_loader = DataLoader(TensorDataset(aug_img, aug_lbl), batch_size=32, shuffle=True)
print("\nTraining Baseline Model (Imbalanced Dataset)...")
base_acc = train_and_evaluate(baseline_loader, test_loader, epochs=10)
print("Training Augmented Model (GAN-Balanced Dataset)...")
aug_acc = train_and_evaluate(aug_loader, test_loader, epochs=10)
print(f"\n{'='*45}")
print(f"BASELINE ACCURACY (No GAN):  {base_acc:.2f}%")
print(f"AUGMENTED ACCURACY (WGAN):   {aug_acc:.2f}%")
print(f"{'='*45}")
