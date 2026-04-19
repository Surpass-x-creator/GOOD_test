import torch
import torch.nn as nn
import time
from torch.profiler import profile, ProfilerActivity

# ======================
# 1. 轻量版模型（和原版forward逻辑一致）
# ======================
class MiniDDPM(nn.Module):
    def __init__(self, hidden_channels=4):
        super().__init__()
        self.num_timesteps = 10
        self.conv = nn.Conv3d(3, hidden_channels, kernel_size=3, padding=1)

    def forward(self, x):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=x.device).long()
        return self.p_losses(x, t)

    def p_losses(self, x, t):
        x = self.conv(x)
        return x.mean()

# ======================
# 2. 初始化（强制用CPU，避开CUDA问题）
# ======================
if __name__ == "__main__":
    # 强制用CPU
    device = torch.device("cpu")
    model = MiniDDPM().to(device)
    # 输入数据（视频格式）
    x = torch.randn(1, 3, 16, 224, 224).to(device)

    # 切换到推理模式
    model.eval()

    # ======================
    # 3. 预热（必须步骤）
    # ======================
    print("模型预热中...")
    with torch.no_grad():
        model(x)

    # ======================
    # 4. 测速（CPU版）
    # ======================
    print("\n===== 开始测速 =====")
    times = []
    for i in range(5):
        start = time.time()
        with torch.no_grad():
            model(x)
        end = time.time()
        cost = (end - start) * 1000
        times.append(cost)
        print(f"第{i+1}次推理：{cost:.2f} ms")

    # 计算结果
    avg_ms = sum(times) / len(times)
    fps = 1000 / avg_ms

    print("\n===== 测速结果 =====")
    print(f"平均延迟：{avg_ms:.2f} ms")
    print(f"帧率 FPS：{fps:.2f}")

    # ======================
    # 5. Profiling性能分析（CPU版）
    # ======================
    print("\n===== 性能分析结果 =====")
    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True
    ) as prof:
        with torch.no_grad():
            model(x)

    # 输出耗时最多的模块
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
