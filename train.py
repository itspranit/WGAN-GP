import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from model import Generator, Critic
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on: {DEVICE}")
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
IMAGE_SIZE = 28
CHANNELS_IMG = 1
Z_DIM = 100
NUM_EPOCHS = 50
CRITIC_ITERATIONS = 5
LAMBDA_GP = 10
os.makedirs("saved_images", exist_ok=True)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])
print("Loading dataset...")
dataset = torchvision.datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
target_class = 9
indices = [i for i, (img, label) in enumerate(dataset) if label == target_class]
minority_dataset = Subset(dataset, indices)
loader = DataLoader(minority_dataset, batch_size=BATCH_SIZE, shuffle=True)
gen = Generator(Z_DIM, CHANNELS_IMG).to(DEVICE)
critic = Critic(CHANNELS_IMG).to(DEVICE)
opt_gen = optim.Adam(gen.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))
opt_critic = optim.Adam(critic.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))
def compute_gradient_penalty(critic, real_samples, fake_samples, device):
    alpha = torch.rand((real_samples.size(0), 1, 1, 1)).to(device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = critic(interpolates)
    fake = torch.ones(real_samples.shape[0]).to(device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates, inputs=interpolates,
        grad_outputs=fake, create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * LAMBDA_GP
    return gradient_penalty
fixed_noise = torch.randn(16, Z_DIM, 1, 1).to(DEVICE)
print("Starting Training Loop...")
for epoch in range(NUM_EPOCHS):
    loop = tqdm(loader, leave=True)
    for batch_idx, (real, _) in enumerate(loop):
        real = real.to(DEVICE)
        cur_batch_size = real.shape[0]
        for _ in range(CRITIC_ITERATIONS):
            noise = torch.randn(cur_batch_size, Z_DIM, 1, 1).to(DEVICE)
            fake = gen(noise)
            critic_real = critic(real).reshape(-1)
            critic_fake = critic(fake).reshape(-1)
            gp = compute_gradient_penalty(critic, real, fake, DEVICE)
            loss_critic = -(torch.mean(critic_real) - torch.mean(critic_fake)) + gp
            opt_critic.zero_grad()
            loss_critic.backward(retain_graph=True)
            opt_critic.step()
        gen_fake = critic(fake).reshape(-1)
        loss_gen = -torch.mean(gen_fake)
        opt_gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()
        loop.set_postfix(loss_c=loss_critic.item(), loss_g=loss_gen.item())
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Saving generated images...")
        with torch.no_grad():
            fake = gen(fixed_noise)
            img_grid = torchvision.utils.make_grid(fake[:16], normalize=True)
            plt.imshow(img_grid.cpu().permute(1, 2, 0))
            plt.axis('off')
            plt.savefig(f"saved_images/epoch_{epoch+1}.png")
            plt.close()
torch.save(gen.state_dict(), "generator_final.pth")
print("\n" + "="*50)
print("Training complete! Model successfully saved as 'generator_final.pth'")
print("="*50)
