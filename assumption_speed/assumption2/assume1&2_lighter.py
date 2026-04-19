import torch
import torch.nn as nn
import time

# 轻量版模型（完全对应原版 DDPM 的 forward 逻辑）
class MiniDDPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_timesteps = 10  # 模拟扩散步数
        # 模拟原模型的核心：3D卷积
        self.conv = nn.Conv3d(3, 8, kernel_size=3, padding=1)

    def forward(self, x):
        # 1. 生成随机时间步 t
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=x.device).long()
        
        # 2. 调用 p_losses（原模型最耗时的部分）
        loss = self.p_losses(x, t)
        return loss

    # 模拟原模型最耗时的计算部分
    def p_losses(self, x, t):
        # 原模型这里是巨大的 UNet + 3D Conv
        x = self.conv(x)
        return x.mean()

# ======================
# 运行测试
# ======================
model = MiniDDPM().cuda()
x = torch.randn(1, 3, 16, 224, 224).cuda()  # 视频格式输入

out = model(x)
print("模型运行成功！输出：", out.item())
