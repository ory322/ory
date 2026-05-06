import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==================== 1. 数据集类 ====================
class SpeechEnhanceDataset(Dataset):
    def __init__(self, clean_dir, noise_dir, duration=1.0, sr=16000, train=True):
        self.sr = sr
        self.duration = duration
        self.n_samples = int(sr * duration)
        self.n_fft = 512
        self.hop_length = 128
        self.train = train

        clean_files = [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith('.wav')]
        noise_files = [os.path.join(noise_dir, f) for f in os.listdir(noise_dir) if f.endswith('.wav')]

        random.seed(42)
        random.shuffle(clean_files)
        split_idx = int(0.8 * len(clean_files))
        if train:
            self.clean_files = clean_files[:split_idx]
        else:
            self.clean_files = clean_files[split_idx:]
        self.noise_files = noise_files

        print(f"{'训练集' if train else '验证集'}: {len(self.clean_files)} 个干净语音, {len(self.noise_files)} 个噪声")

    def __len__(self):
        if self.train:
            return 2000  # 每个 epoch 只随机抽 4000 个样本
        else:
            return len(self.clean_files)  # 验证集保持全部
    def load_audio(self, path):
        audio, _ = librosa.load(path, sr=self.sr, duration=self.duration)
        if len(audio) < self.n_samples:
            audio = np.pad(audio, (0, self.n_samples - len(audio)))
        else:
            audio = audio[:self.n_samples]
        return audio

    def augment(self, audio):
        audio *= random.uniform(0.7, 1.3)
        if random.random() < 0.3:
            audio = librosa.effects.time_stretch(audio, rate=random.uniform(0.9, 1.1))
            if len(audio) < self.n_samples:
                audio = np.pad(audio, (0, self.n_samples - len(audio)))
            else:
                audio = audio[:self.n_samples]
        return audio

    def __getitem__(self, idx):
        clean = self.load_audio(self.clean_files[idx])
        noise = self.load_audio(random.choice(self.noise_files))

        if self.train:
            clean = self.augment(clean)

        # SNR 随机或固定
        if self.train:
            snr_db = random.uniform(-5, 15)
        else:
            snr_db = 5
        snr = 10 ** (snr_db / 10)
        clean_power = np.mean(clean ** 2)
        noise_power = np.mean(noise ** 2)
        noise = noise * np.sqrt(clean_power / (snr * noise_power + 1e-8))
        noisy = clean + noise

        # STFT
        clean_spec = librosa.stft(clean, n_fft=self.n_fft, hop_length=self.hop_length, window='hann')
        noisy_spec = librosa.stft(noisy, n_fft=self.n_fft, hop_length=self.hop_length, window='hann')

        clean_mag = np.abs(clean_spec)
        noisy_mag = np.abs(noisy_spec)
        noisy_phase = np.angle(noisy_spec)

        MAG_MAX = 10.0
        noisy_mag = np.clip(noisy_mag / MAG_MAX, 0, 1)
        clean_mag = np.clip(clean_mag / MAG_MAX, 0, 1)

        return (torch.from_numpy(noisy_mag).unsqueeze(0).float(),
                torch.from_numpy(clean_mag).unsqueeze(0).float(),
                torch.from_numpy(noisy_phase).float(),
                clean)

# ==================== 2. CBAM模块 ====================
class CBAM(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        x = x * self.sigmoid(avg_out + max_out)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * spatial_out

# ==================== 3. U-Net模型 ====================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )
    def forward(self, x):
        return self.mpconv(x)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, skip_ch, 2, stride=2)
        self.conv = DoubleConv(skip_ch + skip_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)

        self.up1 = Up(512, 512, 256)
        self.up2 = Up(256, 256, 128)
        self.up3 = Up(128, 128, 64)
        self.up4 = Up(64, 64, 64)

        self.cbam = CBAM(64)
        self.outc = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        x = self.cbam(x)
        return torch.sigmoid(self.outc(x))

# ==================== 4. 损失函数 ====================
class SpeechEnhanceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
    def forward(self, pred, target):
        return 0.7 * self.mse(pred, target) + 0.3 * self.l1(pred, target)

# ==================== 5. 训练主函数 ====================
def train_model(clean_dir, noise_dir, epochs=20, batch_size=8, device='cuda'):
    train_dataset = SpeechEnhanceDataset(clean_dir, noise_dir, train=True)
    val_dataset = SpeechEnhanceDataset(clean_dir, noise_dir, train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = UNet().to(device)
    criterion = SpeechEnhanceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    best_val_loss = float('inf')
    patience = 4
    es_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for noisy_mag, clean_mag, _, _ in pbar:
            noisy_mag, clean_mag = noisy_mag.to(device), clean_mag.to(device)
            optimizer.zero_grad()
            pred = model(noisy_mag)
            loss = criterion(pred, clean_mag)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            train_loss += loss.item() * noisy_mag.size(0)
            pbar.set_postfix({'loss': loss.item()})

        train_loss /= len(train_dataset)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for noisy_mag, clean_mag, _, _ in val_loader:
                noisy_mag, clean_mag = noisy_mag.to(device), clean_mag.to(device)
                pred = model(noisy_mag)
                val_loss += criterion(pred, clean_mag).item() * noisy_mag.size(0)
        val_loss /= len(val_dataset)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model_new.pth")
            es_counter = 0
        else:
            es_counter += 1
            if es_counter >= patience:
                print("早停触发")
                break

    # 绘制损失曲线并保存为 fig4_1
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training and Validation Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig('fig4_1_loss_curve2.png', dpi=300)
    plt.close()
    print("损失曲线已保存: fig4_1_loss_curve2.png")

    # 生成图5-1和图5-2（使用验证集第一个样本）
    model.eval()
    noisy_mag, clean_mag, noisy_phase, clean_audio = val_dataset[0]
    with torch.no_grad():
        input_tensor = noisy_mag.unsqueeze(0).to(device)
        pred_mask = model(input_tensor).cpu().squeeze().numpy()

    # 重建含噪音频（用于语谱图）
    noisy_audio = librosa.istft(noisy_mag.squeeze().numpy() * np.exp(1j * noisy_phase.numpy()),
                                hop_length=128, win_length=512)
    # 重建增强音频
    enh_mag = noisy_mag.squeeze().numpy() * pred_mask
    enh_spec = enh_mag * np.exp(1j * noisy_phase.numpy())
    enhanced = librosa.istft(enh_spec, hop_length=128, win_length=512)

    # 图5-1 语谱图对比
    plt.figure(figsize=(12,4))
    plt.subplot(131)
    plt.specgram(clean_audio, Fs=16000, NFFT=512, noverlap=384, cmap='jet')
    plt.title('Clean Speech')
    plt.subplot(132)
    plt.specgram(noisy_audio, Fs=16000, NFFT=512, noverlap=384, cmap='jet')
    plt.title('Noisy Speech')
    plt.subplot(133)
    plt.specgram(enhanced, Fs=16000, NFFT=512, noverlap=384, cmap='jet')
    plt.title('Enhanced Speech')
    plt.tight_layout()
    plt.savefig('fig5_1_spectrogram2.png', dpi=300)
    plt.close()
    print("语谱图已保存: fig5_1_spectrogram2.png")

    # 图5-2 掩蔽对比
    clean_mag_np = clean_mag.squeeze().numpy()
    noisy_mag_np = noisy_mag.squeeze().numpy()
    target_irm = np.clip(clean_mag_np / (noisy_mag_np + 1e-8), 0, 1)

    plt.figure(figsize=(12,4))
    plt.subplot(131)
    plt.imshow(noisy_mag_np, origin='lower', aspect='auto', cmap='viridis')
    plt.title('Noisy Magnitude')
    plt.colorbar()
    plt.subplot(132)
    plt.imshow(target_irm, origin='lower', aspect='auto', cmap='viridis')
    plt.title('Target IRM')
    plt.colorbar()
    plt.subplot(133)
    plt.imshow(pred_mask, origin='lower', aspect='auto', cmap='viridis')
    plt.title('Predicted Mask')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('fig5_2_mask_comparison2.png', dpi=300)
    plt.close()
    print("掩蔽对比已保存: fig5_2_mask_comparison2.png")

    return model

# ==================== 6. 主程序 ====================
if __name__ == "__main__":
    # 请根据你的实际路径修改
    clean_dir = r"C:\Users\ory\Desktop\毕设\U-Net\data\clean\data_thchs30\data_thchs30\data_thchs30\train"
    noise_dir = r"C:\Users\ory\Desktop\毕设\U-Net\data\noise\NoiseX-92"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model = train_model(clean_dir, noise_dir, epochs=20, batch_size=8, device=device)
    print("训练完成，所有图片已生成。")