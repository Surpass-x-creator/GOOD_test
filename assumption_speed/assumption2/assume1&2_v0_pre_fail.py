import torch
import time
from torch.profiler import profile, ProfilerActivity

# 导入真实模型
from models.ddpms import DDPM

# 加载真实模型
model = DDPM(wma_config=None)
model.eval()

# 构造输入
x = torch.randn(1, 3, 16, 224, 224)
t = torch.randint(0, 1000, (1,))

# 预热
with torch.no_grad():
    model(x, t)

# 测速
times = []
for i in range(5):
    torch.cpu.synchronize()
    start = time.time()

    with torch.no_grad():
        model(x, t)

    torch.cpu.synchronize()
    end = time.time()
    ms = (end - start) * 1000
    times.append(ms)
    print(f"第{i+1}次: {ms:.2f}ms")

avg_ms = sum(times) / len(times)
fps = 1000 / avg_ms

print("\n===== 真实模型测速结果 =====")
print(f"平均延迟: {avg_ms:.2f} ms")
print(f"FPS: {fps:.2f}")

# Profiling
print("\n===== 性能分析 =====")
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    with torch.no_grad():
        model(x, t)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
