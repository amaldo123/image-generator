import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==================== DATA PREPARATION ====================
def get_dataloader(batch_size=128, image_size=32):
    """Prepare MNIST dataset with appropriate transforms"""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
    ])
    
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    return dataloader

# ==================== NOISE SCHEDULE ====================
class NoiseScheduler:
    """Defines the noise schedule for diffusion process"""
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device
        
        # Linear schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        
        # Pre-calculate alphas
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        
    def add_noise(self, x_0, t):
        """
        Add noise to clean image x_0 at timestep t
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        # Get alpha_bar for each timestep in the batch
        alpha_bar = self.alpha_bars[t].to(self.device)
        
        # Reshape alpha_bar to match x_0 dimensions for broadcasting
        alpha_bar = alpha_bar.view(-1, 1, 1, 1)
        
        noise = torch.randn_like(x_0)
        
        # Reparameterization trick
        x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * noise
        
        return x_t, noise

# ==================== UNET MODEL ====================
class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embeddings for timestep"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb

class UNetBlock(nn.Module):
    """Basic UNet block with skip connection"""
    def __init__(self, in_channels, out_channels, time_embed_dim, down=False, up=False):
        super().__init__()
        self.down = down
        self.up = up
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        # Time embedding projection
        self.time_embed = nn.Linear(time_embed_dim, out_channels)
        
        # Down/Up sampling
        if down:
            self.downsample = nn.Conv2d(out_channels, out_channels, 4, stride=2, padding=1)
        elif up:
            self.upsample = nn.ConvTranspose2d(out_channels, out_channels, 4, stride=2, padding=1)
        
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x, t_emb):
        # Time embedding
        t_emb = self.time_embed(t_emb).unsqueeze(-1).unsqueeze(-1)
        
        # First conv block
        x = self.relu(self.bn1(self.conv1(x)))
        x = x + t_emb
        
        # Second conv block
        x = self.relu(self.bn2(self.conv2(x)))
        
        # Down/Up sampling
        if self.down:
            x = self.downsample(x)
        elif self.up:
            x = self.upsample(x)
            
        return x

class UNet(nn.Module):
    """UNet architecture for diffusion model - fixed to maintain dimensions"""
    def __init__(self, in_channels=1, base_channels=64, time_embed_dim=128):
        super().__init__()
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Encoder
        self.enc1 = UNetBlock(in_channels, base_channels, time_embed_dim)
        self.enc2 = UNetBlock(base_channels, base_channels*2, time_embed_dim, down=True)
        self.enc3 = UNetBlock(base_channels*2, base_channels*4, time_embed_dim, down=True)
        self.enc4 = UNetBlock(base_channels*4, base_channels*8, time_embed_dim, down=True)
        
        # Bottleneck
        self.bottleneck = UNetBlock(base_channels*8, base_channels*8, time_embed_dim)
        
        # Decoder
        self.dec1 = UNetBlock(base_channels*8 + base_channels*8, base_channels*8, time_embed_dim, up=True)
        self.dec2 = UNetBlock(base_channels*8 + base_channels*4, base_channels*4, time_embed_dim, up=True)
        self.dec3 = UNetBlock(base_channels*4 + base_channels*2, base_channels*2, time_embed_dim, up=True)
        self.dec4 = UNetBlock(base_channels*2 + base_channels, base_channels, time_embed_dim, up=True)
        
        # Final output
        self.final = nn.Conv2d(base_channels, in_channels, 3, padding=1)
        
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Encoder
        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(e1, t_emb)
        e3 = self.enc3(e2, t_emb)
        e4 = self.enc4(e3, t_emb)
        
        # Bottleneck
        b = self.bottleneck(e4, t_emb)
        
        # Decoder with skip connections
        d1 = self.dec1(torch.cat([b, e4], dim=1), t_emb)
        d2 = self.dec2(torch.cat([d1, e3], dim=1), t_emb)
        d3 = self.dec3(torch.cat([d2, e2], dim=1), t_emb)
        d4 = self.dec4(torch.cat([d3, e1], dim=1), t_emb)
        
        # Final output
        out = self.final(d4)
        return out

# ==================== SIMPLIFIED UNET (MORE STABLE) ====================
class SimplifiedUNet(nn.Module):
    """Simpler UNet that maintains dimensions properly"""
    def __init__(self, in_channels=1, base_channels=64, time_embed_dim=128):
        super().__init__()
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Encoder - Using padding to maintain dimensions
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU()
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(),
            nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU()
        )
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(),
            nn.Conv2d(base_channels*4, base_channels*4, 3, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU()
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels*4, base_channels*8, 3, padding=1),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU(),
            nn.Conv2d(base_channels*8, base_channels*8, 3, padding=1),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU()
        )
        
        # Decoder
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*8, base_channels*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU()
        )
        
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels*2, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU()
        )
        
        self.dec3 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU()
        )
        
        # Final output
        self.final = nn.Conv2d(base_channels, in_channels, 3, padding=1)
        
        # Time embedding adapters for each level
        self.time_adapt1 = nn.Linear(time_embed_dim, base_channels)
        self.time_adapt2 = nn.Linear(time_embed_dim, base_channels*2)
        self.time_adapt3 = nn.Linear(time_embed_dim, base_channels*4)
        self.time_adapt_bottleneck = nn.Linear(time_embed_dim, base_channels*8)
        self.time_adapt_dec1 = nn.Linear(time_embed_dim, base_channels*4)
        self.time_adapt_dec2 = nn.Linear(time_embed_dim, base_channels*2)
        self.time_adapt_dec3 = nn.Linear(time_embed_dim, base_channels)
        
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Encoder
        e1 = self.enc1(x) + self.time_adapt1(t_emb).unsqueeze(-1).unsqueeze(-1)
        e2 = self.enc2(e1) + self.time_adapt2(t_emb).unsqueeze(-1).unsqueeze(-1)
        e3 = self.enc3(e2) + self.time_adapt3(t_emb).unsqueeze(-1).unsqueeze(-1)
        
        # Bottleneck
        b = self.bottleneck(e3) + self.time_adapt_bottleneck(t_emb).unsqueeze(-1).unsqueeze(-1)
        
        # Decoder
        d1 = self.dec1(b) + self.time_adapt_dec1(t_emb).unsqueeze(-1).unsqueeze(-1)
        d2 = self.dec2(d1) + self.time_adapt_dec2(t_emb).unsqueeze(-1).unsqueeze(-1)
        d3 = self.dec3(d2) + self.time_adapt_dec3(t_emb).unsqueeze(-1).unsqueeze(-1)
        
        # Final output
        out = self.final(d3)
        return out

# ==================== DIFFUSION MODEL ====================
class DiffusionModel:
    """Diffusion model for image generation"""
    def __init__(self, model, noise_scheduler, device):
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.device = device
        
    def train_step(self, x):
        """Single training step"""
        batch_size = x.shape[0]
        
        # Sample random timestep
        t = torch.randint(0, self.noise_scheduler.num_timesteps, (batch_size,), device=self.device)
        
        # Add noise
        x_t, noise = self.noise_scheduler.add_noise(x, t)
        
        # Predict noise
        predicted_noise = self.model(x_t, t)
        
        # Ensure same size
        if predicted_noise.shape != noise.shape:
            predicted_noise = F.interpolate(predicted_noise, size=noise.shape[2:], mode='bilinear', align_corners=False)
        
        # Loss (MSE between predicted and actual noise)
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss
    
    @torch.no_grad()
    def sample(self, num_samples=16, shape=(1, 32, 32), progress=True):
        """
        Generate samples from noise
        """
        self.model.eval()
        
        # Start from random noise
        x = torch.randn(num_samples, *shape, device=self.device)
        
        # Progress bar
        iterator = range(self.noise_scheduler.num_timesteps - 1, -1, -1)
        if progress:
            iterator = tqdm(iterator, desc="Sampling")
        
        # Reverse diffusion
        for t in iterator:
            t_tensor = torch.full((num_samples,), t, device=self.device, dtype=torch.long)
            
            # Predict noise
            predicted_noise = self.model(x, t_tensor)
            
            # Ensure same size
            if predicted_noise.shape != x.shape:
                predicted_noise = F.interpolate(predicted_noise, size=x.shape[2:], mode='bilinear', align_corners=False)
            
            # Calculate alpha parameters
            alpha = self.noise_scheduler.alphas[t]
            alpha_bar = self.noise_scheduler.alpha_bars[t]
            beta = self.noise_scheduler.betas[t]
            
            # Sample z ~ N(0, I) except at t=0
            if t > 0:
                z = torch.randn_like(x)
            else:
                z = torch.zeros_like(x)
            
            # Denoise step
            x = (1 / torch.sqrt(alpha)) * (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * predicted_noise) + \
                torch.sqrt(beta) * z
        
        self.model.train()
        return x

# ==================== TRAINING ====================
def train_diffusion_model(
    model, diffusion, dataloader, optimizer, 
    num_epochs=50, save_interval=10, sample_interval=5
):
    """Train the diffusion model"""
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('samples', exist_ok=True)
    
    losses = []
    
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{num_epochs}")
        
        for batch_idx, (data, _) in enumerate(progress_bar):
            data = data.to(device)
            
            # Training step
            optimizer.zero_grad()
            loss = diffusion.train_step(data)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
            
        # Average epoch loss
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch} average loss: {avg_loss:.4f}")
        
        # Save samples
        if epoch % sample_interval == 0:
            samples = diffusion.sample(num_samples=16)
            samples = (samples + 1) / 2  # Denormalize to [0, 1]
            save_image(samples, f'samples/epoch_{epoch}.png', nrow=4)
            print(f"Saved samples for epoch {epoch}")
        
        # Save model
        if epoch % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f'models/diffusion_epoch_{epoch}.pth')
            print(f"Saved model checkpoint for epoch {epoch}")
    
    # Save final model
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
    }, 'models/diffusion_final.pth')
    
    return losses

# ==================== VISUALIZATION ====================
def plot_losses(losses):
    """Plot training losses"""
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.savefig('loss_plot.png')
    plt.show()

def visualize_samples(model, diffusion, model_path=None, num_samples=16):
    """Generate and visualize samples from trained model"""
    
    # Load model if path provided
    if model_path:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {model_path}")
    
    # Generate samples
    samples = diffusion.sample(num_samples=num_samples)
    
    # Denormalize
    samples = (samples + 1) / 2
    
    # Plot
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            img = samples[i].cpu().squeeze().numpy()
            ax.imshow(img, cmap='gray')
            ax.axis('off')
    plt.tight_layout()
    plt.savefig('generated_samples.png')
    plt.show()
    
    return samples

# ==================== MAIN ====================
if __name__ == "__main__":
    # Configuration
    image_size = 32
    batch_size = 128
    num_timesteps = 500  # Reduced for faster training on CPU
    num_epochs = 30  # Reduced for faster training
    
    # Prepare data
    dataloader = get_dataloader(batch_size=batch_size, image_size=image_size)
    
    # Initialize model and diffusion - using SimplifiedUNet
    model = SimplifiedUNet(in_channels=1, base_channels=32).to(device)  # Reduced channels for CPU
    noise_scheduler = NoiseScheduler(num_timesteps=num_timesteps, device=device)
    diffusion = DiffusionModel(model, noise_scheduler, device)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Starting training...")
    
    # Train
    losses = train_diffusion_model(
        model, diffusion, dataloader, optimizer,
        num_epochs=num_epochs
    )
    
    # Plot training losses
    plot_losses(losses)
    
    # Generate final samples
    print("\nGenerating final samples...")
    final_samples = visualize_samples(model, diffusion)
    
    print("\nTraining completed!")
    print("Generated samples saved to 'generated_samples.png'")
    print("Loss plot saved to 'loss_plot.png'")
    print("Model checkpoints saved to 'models/' directory")