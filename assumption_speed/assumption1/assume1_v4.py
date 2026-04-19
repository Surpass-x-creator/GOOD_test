import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from torch.profiler import profile, ProfilerActivity, record_function, tensorboard_trace_handler

# ============================================
# 修正版轻量模型：结构更接近真实 UNet
# ============================================

class MiniResBlock(nn.Module):
    """轻量版残差块，模拟真实 ResBlock 的计算模式"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        
        # 跳跃连接
        self.skip = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        with record_function("MiniResBlock"):
            h = self.norm1(x)
            h = F.silu(h)
            h = self.conv1(h)
            h = self.norm2(h)
            h = F.silu(h)
            h = self.conv2(h)
            return h + self.skip(x)


class MiniUNet(nn.Module):
    """轻量版 UNet，包含多个 ResBlock，模拟真实 forward 路径"""
    
    def __init__(self, base_channels=32, num_res_blocks=2):
        super().__init__()
        self.base_channels = base_channels
        self.num_res_blocks = num_res_blocks
        
        # 输入层
        self.conv_in = nn.Conv3d(3, base_channels, 3, padding=1)
        
        # 下采样路径（3个分辨率）
        self.down1 = self._make_layer(base_channels, base_channels * 2, num_res_blocks)
        self.downsample1 = nn.Conv3d(base_channels * 2, base_channels * 2, 3, stride=2, padding=1)
        
        self.down2 = self._make_layer(base_channels * 2, base_channels * 4, num_res_blocks)
        self.downsample2 = nn.Conv3d(base_channels * 4, base_channels * 4, 3, stride=2, padding=1)
        
        self.down3 = self._make_layer(base_channels * 4, base_channels * 4, num_res_blocks)
        
        # 中间层
        self.mid_block1 = MiniResBlock(base_channels * 4, base_channels * 4)
        self.mid_block2 = MiniResBlock(base_channels * 4, base_channels * 4)
        
        # 上采样路径
        self.upsample1 = nn.ConvTranspose3d(base_channels * 4, base_channels * 4, 3, stride=2, padding=1, output_padding=1)
        self.up1 = self._make_layer(base_channels * 8, base_channels * 2, num_res_blocks)
        
        self.upsample2 = nn.ConvTranspose3d(base_channels * 2, base_channels * 2, 3, stride=2, padding=1, output_padding=1)
        self.up2 = self._make_layer(base_channels * 4, base_channels, num_res_blocks)
        
        # 输出层
        self.norm_out = nn.GroupNorm(8, base_channels)
        self.conv_out = nn.Conv3d(base_channels, 3, 3, padding=1)
        
        # 时间嵌入（模拟扩散模型）
        self.time_embed = nn.Sequential(
            nn.Linear(base_channels, base_channels * 4),
            nn.SiLU(),
            nn.Linear(base_channels * 4, base_channels * 4),
        )
    
    def _make_layer(self, in_channels, out_channels, num_blocks):
        layers = []
        for i in range(num_blocks):
            ch_in = in_channels if i == 0 else out_channels
            layers.append(MiniResBlock(ch_in, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x, t=None):
        with record_function("MiniUNet_forward"):
            # 时间嵌入
            with record_function("time_embedding"):
                if t is None:
                    t = torch.randint(0, 1000, (x.shape[0],), device=x.device)
                t_emb = self._timestep_embedding(t, self.base_channels)
                t_emb = self.time_embed(t_emb)
            
            # 输入
            with record_function("conv_in"):
                h0 = self.conv_in(x)
            
            # 下采样
            with record_function("downsample_path"):
                h1 = self.down1(h0)
                h1_down = self.downsample1(h1)
                
                h2 = self.down2(h1_down)
                h2_down = self.downsample2(h2)
                
                h3 = self.down3(h2_down)
            
            # 中间
            with record_function("mid_blocks"):
                h = self.mid_block1(h3)
                h = self.mid_block2(h)
            
            # 上采样（带跳跃连接）
            with record_function("upsample_path"):
                h = self.upsample1(h)
                h = torch.cat([h, h2], dim=1)
                h = self.up1(h)
                
                h = self.upsample2(h)
                h = torch.cat([h, h1], dim=1)
                h = self.up2(h)
            
            # 输出
            with record_function("conv_out"):
                h = self.norm_out(h)
                h = F.silu(h)
                h = self.conv_out(h)
            
            return h
    
    def _timestep_embedding(self, timesteps, dim, max_period=10000):
        """正弦时间步嵌入"""
        half = dim // 2
        freqs = torch.exp(-torch.log(torch.tensor(max_period, device=timesteps.device)) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


# ============================================
# 性能分析函数
# ============================================

def run_profiling(model, x, t, device, save_dir="./profiler_logs"):
    """运行详细的性能分析"""
    print("\n" + "=" * 70)
    print("运行 PyTorch Profiler 性能分析...")
    print("=" * 70)
    
    model.eval()
    
    # 预热
    print("预热中...")
    for _ in range(5):
        with torch.no_grad():
            _ = model(x, t)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    # 详细性能分析
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
        on_trace_ready=tensorboard_trace_handler(save_dir)
    ) as prof:
        with torch.no_grad():
            for _ in range(10):
                _ = model(x, t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
    
    # 输出分析结果
    print("\n" + "-" * 70)
    print("CPU 时间排名（前 15）:")
    print("-" * 70)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
    
    if device.type == "cuda":
        print("\n" + "-" * 70)
        print("CUDA 时间排名（前 15）:")
        print("-" * 70)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    
    print(f"\nProfiler 日志已保存到: {save_dir}")
    return prof


def analyze_module_breakdown(prof):
    """分析各模块的时间占比"""
    print("\n" + "=" * 70)
    print("模块时间占比分析")
    print("=" * 70)
    
    events = prof.key_averages()
    total_cpu_time = sum([e.cpu_time_total for e in events])
    
    # 分类统计
    categories = {
        "Conv3d": 0,
        "ConvTranspose3d": 0,
        "GroupNorm": 0,
        "Linear": 0,
        "ResBlock": 0,
        "Downsample": 0,
        "Upsample": 0,
        "Other": 0
    }
    
    for e in events:
        name = e.key
        cpu_time = e.cpu_time_total
        
        if "conv" in name.lower() and "transpose" in name.lower():
            categories["ConvTranspose3d"] += cpu_time
        elif "conv" in name.lower():
            categories["Conv3d"] += cpu_time
        elif "norm" in name.lower():
            categories["GroupNorm"] += cpu_time
        elif "linear" in name.lower():
            categories["Linear"] += cpu_time
        elif "resblock" in name.lower():
            categories["ResBlock"] += cpu_time
        elif "downsample" in name.lower():
            categories["Downsample"] += cpu_time
        elif "upsample" in name.lower():
            categories["Upsample"] += cpu_time
        else:
            categories["Other"] += cpu_time
    
    print(f"{'模块类型':<20} {'CPU时间(ms)':<15} {'占比':<10}")
    print("-" * 50)
    for cat, cpu_time in categories.items():
        if cpu_time > 0:
            percentage = (cpu_time / total_cpu_time) * 100
            print(f"{cat:<20} {cpu_time/1000:<15.2f} {percentage:<10.1f}%")


# ============================================
# 对比实验：不同通道数的配置
# ============================================

def run_channel_reduction_experiment(enable_profiling=True):
    """对比不同 base_channels 的参数量和推理时间"""
    
    print("=" * 70)
    print("通道数缩减实验（GPU 版本）")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("警告：未检测到 GPU，使用 CPU 测速（数据仅供参考）")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        print(f"使用 GPU: {torch.cuda.get_device_name()}")
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"PyTorch 版本: {torch.__version__}")
    
    # 配置列表
    configs = {
        "Base (ch=64)": {"base_channels": 64, "num_res_blocks": 2},
        "Half (ch=32)": {"base_channels": 32, "num_res_blocks": 2},
        "ch=24": {"base_channels": 24, "num_res_blocks": 2},      # 新增
        "Quarter (ch=16)": {"base_channels": 16, "num_res_blocks": 2},
    }
    
    results = []
    input_shape = (1, 3, 16, 64, 64)  # (B, C, T, H, W)
    
    for idx, (name, cfg) in enumerate(configs.items()):
        print(f"\n--- {name} ---")
        
        model = MiniUNet(**cfg).to(device).eval()
        
        # 参数量
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"参数量: {params:.2f}M")
        
        # 计算 FLOPs（估算）
        try:
            from fvcore.nn import FlopCountAnalysis
            x_for_flops = torch.randn(input_shape).to(device)
            t_for_flops = torch.tensor([500]).to(device)
            flops = FlopCountAnalysis(model, (x_for_flops, t_for_flops))
            total_flops = flops.total() / 1e9  # GFLOPs
            print(f"FLOPs: {total_flops:.2f}G")
        except ImportError:
            total_flops = 0
            print("提示: 安装 fvcore 可计算 FLOPs: pip install fvcore")
        
        x = torch.randn(input_shape).to(device)
        t = torch.tensor([500]).to(device)
        
        # 预热
        print("预热中...")
        for _ in range(10):
            with torch.no_grad():
                _ = model(x, t)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        
        # 测速
        n_runs = 30
        times = []
        start = time.time()
        for _ in range(n_runs):
            run_start = time.time()
            with torch.no_grad():
                _ = model(x, t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            run_end = time.time()
            times.append((run_end - run_start) * 1000)
        
        avg_time = sum(times) / len(times)
        std_time = (sum([(t - avg_time)**2 for t in times]) / len(times))**0.5
        
        print(f"平均推理时间: {avg_time:.2f}ms (±{std_time:.2f}ms)")
        print(f"帧率 FPS: {1000/avg_time:.2f}")
        
        # 显存占用（仅 GPU）
        if device.type == "cuda":
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"峰值显存: {mem:.2f}GB")
        else:
            mem = 0
        
        # 运行详细 profiling（仅第一个配置，避免输出过多）
        if enable_profiling and idx == 0:
            prof = run_profiling(model, x, t, device)
            analyze_module_breakdown(prof)
        
        results.append({
            "name": name,
            "params": params,
            "flops": total_flops if 'total_flops' in dir() else 0,
            "time_ms": avg_time,
            "time_std_ms": std_time,
            "memory_gb": mem,
            "cfg": cfg
        })
    
    # 汇总结果
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    base = results[0]
    print(f"{'配置':<20} {'参数量(M)':<12} {'时间(ms)':<15} {'加速比':<10} {'参数减少':<10}")
    print("-" * 85)
    for r in results:
        speedup = base["time_ms"] / r["time_ms"]
        param_reduction = (1 - r["params"] / base["params"]) * 100
        print(f"{r['name']:<20} {r['params']:<12.2f} {r['time_ms']:<12.2f}±{r['time_std_ms']:.2f} "
              f"{speedup:<10.2f}x {param_reduction:<10.1f}%")
    
    return results


# ============================================
# 主函数
# ============================================

if __name__ == "__main__":
    # 可以选择是否启用详细 profiling
    # 如果只想快速测速，设置 enable_profiling=False
    results = run_channel_reduction_experiment(enable_profiling=True)
