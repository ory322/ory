import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
import os
import matplotlib.pyplot as plt

# ==================== 模型结构（与训练完全一致）====================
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
        x1 = F.pad(x1, [diffX // 2, diffX - diffX//2, diffY // 2, diffY - diffY//2])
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

# ==================== 全局参数 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {DEVICE}")

MODEL_PATH = r"C:\Users\ory\Desktop\毕设\U-Net\best_model_new.pth"

model = UNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("✅ 模型加载成功")

SR = 16000
N_FFT = 512
HOP_LENGTH = 128
MAG_MAX = 10.0

# ==================== 增强 + 频谱可视化（修正版） ====================
def enhance_with_plot(audio_path, prog=gr.Progress()):
    if audio_path is None:
        return None, None, "请上传音频"

    fig = None   # 确保异常时能关闭
    try:
        prog(0.1, "加载音频…")
        # 关键修正：不限制 duration，加载完整音频
        audio, _ = librosa.load(audio_path, sr=SR)

        # 保护：音频太短无法做 STFT
        if len(audio) < N_FFT:
            return None, None, f"❌ 音频时长不足 {len(audio)/SR:.2f} 秒，至少需要 {N_FFT/SR:.2f} 秒"

        prog(0.3, "STFT 变换…")
        spec = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH, window='hann')
        mag = np.abs(spec)
        phase = np.angle(spec)
        mag_norm = np.clip(mag / MAG_MAX, 0, 1)

        prog(0.6, "模型推理…")
        with torch.no_grad():
            tensor = torch.from_numpy(mag_norm).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            pred_mask = model(tensor).cpu().squeeze().numpy()

        prog(0.8, "语音重建…")
        enh_mag = mag * pred_mask
        enh_spec = enh_mag * np.exp(1j * phase)
        enh_audio = librosa.istft(enh_spec, hop_length=HOP_LENGTH, window='hann')

        # 长度对齐（iSTFT 可能产生细微差异）
        min_len = min(len(audio), len(enh_audio))
        enh_audio = enh_audio[:min_len]

        # 绘制频谱对比图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.specgram(audio, Fs=SR, NFFT=512, noverlap=384, cmap="jet")
        ax1.set_title("带噪语音频谱")
        ax1.set_xlabel("时间 (s)")
        ax1.set_ylabel("频率 (Hz)")
        ax1.set_ylim(0, 4000)   # 聚焦语音频带

        ax2.specgram(enh_audio, Fs=SR, NFFT=512, noverlap=384, cmap="jet")
        ax2.set_title("增强后语音频谱")
        ax2.set_xlabel("时间 (s)")
        ax2.set_ylabel("频率 (Hz)")
        ax2.set_ylim(0, 4000)

        plt.tight_layout()

        prog(1.0, "完成！")
        return (SR, enh_audio), fig, "✅ 增强完成，噪声已显著抑制"

    except Exception as e:
        return None, None, f"❌ 处理失败：{str(e)}"
    finally:
        if fig is not None:
            plt.close(fig)   # 释放内存

# ==================== 界面 ====================
with gr.Blocks(title="语音增强系统", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎙️ 基于 U-Net + CBAM 的语音增强系统
    <h3 style="color:#444; text-align:center;">实时语音降噪演示 | 频谱可视化对比</h3>
    <hr>
    """)

    with gr.Row():
        with gr.Column():
            input_audio = gr.Audio(label="输入音频", type="filepath", sources=["upload", "microphone"])
            status = gr.Textbox(label="处理状态", interactive=False)
        with gr.Column():
            output_audio = gr.Audio(label="增强后语音", interactive=False)
            plot_out = gr.Plot(label="频谱对比")

    btn = gr.Button("🚀 开始增强", variant="primary", size="lg")
    btn.click(enhance_with_plot, inputs=input_audio, outputs=[output_audio, plot_out, status])

    gr.Markdown("""
    <hr>
    <div style="text-align:center; color:#777;">
    模型基于 THCHS-30 中文语音库 + NoiseX-92 噪声库训练<br>
    支持 wav/mp3/flac，自动重采样 16kHz，为毕业设计
    </div>
    """)

if __name__ == "__main__":
    demo.launch(server_port=7860)