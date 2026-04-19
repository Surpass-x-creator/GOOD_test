import torch
import torch.nn as nn
import time
from torch.profiler import profile, ProfilerActivity

# ======================
# 1. 轻量版模型（和原版forward逻辑一致）
# ======================
class MiniDDPM_Dropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_timesteps = 10
        self.conv = nn.Conv3d(3, 8, kernel_size=3, padding=1)

    def forward(self, x):
        # 论文核心思想：推理时直接跳过中间步骤（t 生成也简化）
        # 对应论文 Reasoning Dropout
        return self.p_losses(x, None)  # 直接不传入 t，不做多余步骤

    def p_losses(self, x, t):
        x = self.conv(x)
        return x.mean()
    
# ======================
# 2. 初始化（强制用CPU，避开CUDA问题）
# ======================
if __name__ == "__main__":
    # 强制用CPU
    device = torch.device("cpu")
    model = MiniDDPM_Dropout().to(device)
    # 输入数据（视频格式）
    x = torch.randn(1, 3, 16, 224, 224).to(device)

    # 切换到推理模式
    model.eval()

    # ======================
    # 3. 稳健测速：预热 + 30次测试 + 去除2个最小/2个最大
    # ======================
    print("模型预热中...")
    with torch.no_grad():
        # 预热 10 次（稳健测速必须）
        for _ in range(10):
            model(x)

    print("\n===== 开始稳健测速 =====")
    test_times = 30
    times = []
    for i in range(test_times):
        start = time.time()
        with torch.no_grad():
            model(x)
        end = time.time()
        cost = (end - start) * 1000
        times.append(cost)

    # ======================
    # 去除极值（核心！解决抖动）
    # ======================
    times.sort()
    stable_times = times[2:-2]  # 去掉最小2个，最大2个
    avg_ms = sum(stable_times) / len(stable_times)
    fps = 1000 / avg_ms

    print("\n===== 测速结果（稳健版） =====")
    print(f"总测试次数：{test_times}")
    print(f"有效数据（去极值）：{len(stable_times)} 次")
    print(f"平均延迟：{avg_ms:.2f} ms")
    print(f"帧率 FPS：{fps:.2f}")

    # ======================
    # 4. Profiling性能分析（完整输出）
    # ======================
    print("\n===== 性能分析结果 =====")
    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True
    ) as prof:
        with torch.no_grad():
            model(x)

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
