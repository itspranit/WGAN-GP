import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torchmetrics.image.fid import FrechetInceptionDistance
from model import Generator 

# 1. Setup Devices
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CPU_DEVICE = torch.device("cpu") # Force CPU for the metric calculation
Z_DIM = 100
NUM_SAMPLES = 500 

def run_evaluation():
    print(f"Generating images on {DEVICE}, calculating FID on {CPU_DEVICE}...")
    
    # CRITICAL FIX: Keep FID strictly on the CPU to avoid the float64 MPS crash
    fid = FrechetInceptionDistance(feature=64).to(CPU_DEVICE)

    # 2. Load the Generator (Keep this on MPS for speed)
    gen = Generator(Z_DIM, 1).to(DEVICE)
    try:
        gen.load_state_dict(torch.load("generator_final.pth", map_location=DEVICE))
    except FileNotFoundError:
        print("Error: 'generator_final.pth' not found. Make sure you saved your model in train.py!")
        return
    gen.eval()

    # 3. Data Prep (FID needs 3 channels)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)), # Grayscale -> RGB
        transforms.Normalize([0.5], [0.5])
    ])
    
    dataset = torchvision.datasets.FashionMNIST(root="./data", train=False, transform=transform, download=True)
    target_class = 9 # Ankle Boots
    indices = [i for i, (img, label) in enumerate(dataset) if label == target_class][:NUM_SAMPLES]
    real_loader = DataLoader(Subset(dataset, indices), batch_size=50)

    # 4. Process Images
    with torch.no_grad():
        # Generate and update Fake
        for _ in range(NUM_SAMPLES // 50):
            noise = torch.randn(50, Z_DIM, 1, 1).to(DEVICE)
            fake = gen(noise)
            # Normalize and move specifically to CPU for FID
            fake_rgb = ((fake.repeat(1, 3, 1, 1) + 1) * 127.5).to(torch.uint8).to(CPU_DEVICE)
            fid.update(fake_rgb, real=False)

        # Update Real
        for real_batch, _ in real_loader:
            # Normalize and move specifically to CPU for FID
            real_batch = ((real_batch + 1) * 127.5).to(torch.uint8).to(CPU_DEVICE)
            fid.update(real_batch, real=True)

    # 5. Final Score
    print("Computing distance matrix (this takes a few seconds on CPU)...")
    score = fid.compute()
    print(f"\n" + "="*30)
    print(f"FINAL FID SCORE: {score.item():.2f}")
    print(f"="*30)

if __name__ == "__main__":
    run_evaluation()