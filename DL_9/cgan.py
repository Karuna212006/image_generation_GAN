"""
Conditional Generative Adversarial Network (cGAN) for Text-to-Image Generation
Generates FashionMNIST images based on class labels
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

# ===================== CONFIGURATION =====================
latent_dim = 100
embedding_dim = 10
img_size = 28
batch_size = 64
epochs = 30
learning_rate = 0.0002

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

CLASS_LABELS = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 
                'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot']

num_classes = 10

# ===================== DATA LOADING =====================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = torchvision.datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
print(f"✓ Dataset Loaded: {len(dataset)} images")

# ===================== GENERATOR =====================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.label_embed = nn.Embedding(num_classes, embedding_dim)
        
        self.model = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, 128),
            nn.ReLU(),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            
            nn.Linear(512, img_size * img_size),
            nn.Tanh()
        )
    
    def forward(self, noise, labels):
        label_embedding = self.label_embed(labels)
        x = torch.cat([noise, label_embedding], dim=1)
        img = self.model(x)
        return img.view(-1, 1, img_size, img_size)

# ===================== DISCRIMINATOR =====================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.label_embed = nn.Embedding(num_classes, embedding_dim)
        
        self.model = nn.Sequential(
            nn.Linear(img_size * img_size + embedding_dim, 512),
            nn.LeakyReLU(0.2),
            
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, img, labels):
        label_embedding = self.label_embed(labels)
        img_flat = img.view(img.size(0), -1)
        x = torch.cat([img_flat, label_embedding], dim=1)
        return self.model(x)

# ===================== INITIALIZE MODELS =====================
G = Generator().to(device)
D = Discriminator().to(device)

loss_fn = nn.BCELoss()

opt_G = optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))

print("✓ Models initialized")

# ===================== TRAINING =====================
print("\n🚀 Training cGAN Model...\n")

for epoch in range(epochs):
    g_losses = []
    d_losses = []
    
    for imgs, labels in loader:
        batch_size_curr = imgs.size(0)
        
        # Labels for real and fake images
        real = torch.ones(batch_size_curr, 1).to(device)
        fake = torch.zeros(batch_size_curr, 1).to(device)
        
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        # ===== Train Generator =====
        opt_G.zero_grad()
        
        noise = torch.randn(batch_size_curr, latent_dim).to(device)
        random_labels = torch.randint(0, num_classes, (batch_size_curr,)).to(device)
        
        fake_imgs = G(noise, random_labels)
        
        g_loss = loss_fn(D(fake_imgs, random_labels), real)
        g_loss.backward()
        opt_G.step()
        
        # ===== Train Discriminator =====
        opt_D.zero_grad()
        
        real_loss = loss_fn(D(imgs, labels), real)
        fake_loss = loss_fn(D(fake_imgs.detach(), random_labels), fake)
        
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        opt_D.step()
        
        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())
    
    avg_g_loss = sum(g_losses) / len(g_losses)
    avg_d_loss = sum(d_losses) / len(d_losses)
    
    print(f"Epoch [{epoch+1:2d}/{epochs}] | G Loss: {avg_g_loss:.4f} | D Loss: {avg_d_loss:.4f}")

print("\n✓ Training Complete!")

# ===================== GENERATE & VISUALIZE =====================
print("\n🖼 Generating Images from Text Labels...\n")

G.eval()

num_samples = 10
noise = torch.randn(num_samples, latent_dim).to(device)
labels = torch.arange(0, num_samples).to(device)

with torch.no_grad():
    gen_imgs = G(noise, labels).cpu()

# Create output directory if it doesn't exist
os.makedirs("./output", exist_ok=True)

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flatten()):
    ax.imshow(gen_imgs[i].squeeze(), cmap="gray")
    ax.set_title(CLASS_LABELS[i], fontsize=10, fontweight='bold')
    ax.axis("off")

plt.suptitle("Generated Fashion Images from Text Labels (cGAN)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("./output/generated_images.png", dpi=150, bbox_inches='tight')
print("✓ Generated images saved to ./output/generated_images.png")
plt.show()

# ===================== SAVE MODEL =====================
torch.save(G.state_dict(), "./output/generator_model.pth")
torch.save(D.state_dict(), "./output/discriminator_model.pth")
print("✓ Models saved to ./output/")

print("\n✅ cGAN project complete!")
