# Step1X-Edit 架构学习指南 🎓

> 作为CV专家，我将帮助你**边跑代码边理解**这个 SOTA 图像编辑模型的架构

## 📋 核心概念速览

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Step1X-Edit 整体流程                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   [参考图像] ──┬──► [VAE编码器] ──► latent (16通道)                      │
│               │                                                         │
│               └──► [Qwen2.5-VL]                                         │
│                        │                                                │
│   [编辑指令] ────────►│──► [文本嵌入 4096维]                             │
│                        │                                                │
│                        ▼                                                │
│              [Qwen2Connector] ←─── timestep                             │
│                        │                                                │
│                        ▼                                                │
│  ┌─────────────────────────────────────────┐                           │
│  │         Step1XEdit DiT                  │                           │
│  │  ┌─────────────────────────────────┐    │                           │
│  │  │   Double-Stream Blocks (19x)   │    │  ◄── 图像+文本双流处理      │
│  │  └─────────────────────────────────┘    │                           │
│  │  ┌─────────────────────────────────┐    │                           │
│  │  │   Single-Stream Blocks (38x)   │    │  ◄── 联合注意力            │
│  │  └─────────────────────────────────┘    │                           │
│  └─────────────────────────────────────────┘                           │
│                        │                                                │
│                        ▼                                                │
│              [去噪后的latent]                                            │
│                        │                                                │
│                        ▼                                                │
│              [VAE解码器] ──► [编辑后的图像]                              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 学习路线图 (建议顺序)

| 阶段 | 主题 | 核心文件 | 目标 |
|:---:|:---|:---|:---|
| 1 | 跑通推理 | `inference.py` | 先跑起来，建立直观感受 |
| 2 | 图像表示 | `autoencoder.py` | 理解 VAE 如何压缩图像 |
| 3 | 文本理解 | `conditioner.py` | 理解 MLLM 如何处理指令 |
| 4 | 注入机制 | `connector_edit.py` | 理解条件如何注入扩散模型 |
| 5 | 核心模型 | `model_edit.py`, `layers.py` | 理解 DiT 架构 |
| 6 | 采样过程 | `sampling.py` | 理解扩散去噪过程 |

---

## 阶段 1: 先跑起来！建立直观感受

### 1.1 最简单的推理脚本

创建文件 `learn_step1_run.py`:

```python
"""
阶段1: 跑通一次推理，感受整个流程
"""
import torch
from inference import ImageGenerator

# 初始化生成器
generator = ImageGenerator(
    dit_path="stepfun-ai/Step1X-Edit",  # DiT模型
    qwen2vl_path="Qwen/Qwen2.5-VL-7B-Instruct",  # MLLM
    max_length=640,
    ae_path=None,  # 使用默认VAE
    device="cuda:0",
)

# 准备输入
ref_image_path = "examples/000000000285.jpg"  # 参考图像
instruction = "Change the color of the bus to red"  # 编辑指令

# 生成！
edited_image = generator.generate_image(
    image_prompt=ref_image_path,
    prompt=instruction,
    seed=42,
    num_steps=28,
    cfg_guidance=6.0,
)

# 保存结果
edited_image.save("my_first_edit.png")
print("Done! Check my_first_edit.png")
```

**观察点:**
- [ ] 模型加载了哪些组件？(打印 generator 的属性)
- [ ] 输入是什么形状？
- [ ] 输出是什么形状？

---

## 阶段 2: 图像表示 (Image Representation)

### 2.1 理解 VAE 编解码

VAE 的作用：将高分辨率图像压缩到低维 latent space

```python
"""
阶段2: 理解VAE如何表示图像
关键文件: modules/autoencoder.py
"""
import torch
from PIL import Image
from torchvision import transforms
from modules.autoencoder import AutoEncoder

# === 创建VAE ===
ae = AutoEncoder(
    resolution=256,
    in_channels=3,
    ch=128,
    out_ch=3,
    ch_mult=[1, 2, 4, 4],  # 通道逐层增加
    num_res_blocks=2,
    z_channels=16,  # latent通道数!
)

# === 加载一张图像 ===
img = Image.open("examples/000000000285.jpg").resize((256, 256))
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # 归一化到 [-1, 1]
])
x = transform(img).unsqueeze(0)  # (1, 3, 256, 256)

print(f"输入图像形状: {x.shape}")
print(f"  - Batch=1, Channels=3(RGB), H=256, W=256")

# === 编码 ===
with torch.no_grad():
    latent = ae.encode(x)  # (1, 16, 32, 32)

print(f"\n编码后latent形状: {latent.shape}")
print(f"  - 通道: 3 → 16 (增加了语义信息)")
print(f"  - 空间: 256 → 32 (压缩8倍)")
print(f"  - 压缩比: {256*256*3 / (32*32*16):.1f}x")

# === 解码 ===
with torch.no_grad():
    reconstructed = ae.decode(latent)  # (1, 3, 256, 256)

print(f"\n解码后形状: {reconstructed.shape}")
print(f"  - 恢复到原始RGB空间")

# === 可视化 ===
# 保存对比图
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img); axes[0].set_title("Original")
axes[1].imshow(latent[0, 0].numpy(), cmap='viridis'); axes[1].set_title("Latent (channel 0)")
axes[2].imshow((reconstructed[0].permute(1,2,0).numpy()*0.5+0.5).clip(0,1)); axes[2].set_title("Reconstructed")
plt.savefig("vae_visualization.png")
print("\n已保存 vae_visualization.png")
```

### 2.2 关键参数解析

```python
# 在 autoencoder.py 中的关键配置:
scale_factor = 0.3611   # latent标准化因子
shift_factor = 0.1159   # latent偏移因子

# 编码时: latent = (raw_latent - shift_factor) * scale_factor
# 解码时: raw_latent = latent / scale_factor + shift_factor
```

**为什么要这样做?** 让 latent 分布接近标准正态分布 N(0,1)，方便扩散模型处理

---

## 阶段 3: MLLM 的输入输出

### 3.1 理解 Qwen2.5-VL 如何处理多模态输入

```python
"""
阶段3: 理解MLLM的输入输出
关键文件: modules/conditioner.py
"""
from modules.conditioner import Qwen2VLEmbedder
from PIL import Image

# === 创建MLLM Embedder ===
embedder = Qwen2VLEmbedder(
    qwen2vl_path="Qwen/Qwen2.5-VL-7B-Instruct",
    max_length=640,  # 最大token长度
    device="cuda:0"
)

# === 准备输入 ===
ref_image = Image.open("examples/000000000285.jpg")
instruction = "Change the color of the bus to red"

# === 前向传播 ===
# 看 conditioner.py:42-71 的 forward 方法
embedding, mask = embedder(
    text=[instruction],
    ref_images=[ref_image]
)

print(f"=== MLLM 输出 ===")
print(f"Embedding 形状: {embedding.shape}")
print(f"  - Batch=1")
print(f"  - Sequence Length=640 (包含图像+文本tokens)")
print(f"  - Hidden Dim=4096 (Qwen2.5-VL的隐藏维度)")
print(f"\nMask 形状: {mask.shape}")
print(f"  - 标记哪些位置是有效token (1=有效, 0=padding)")
print(f"  - 有效token数量: {mask.sum().item()}")

# === 输入格式详解 ===
print(f"\n=== 内部处理过程 ===")
print("1. 构建消息格式:")
print('   messages = [{"role": "user", "content": [...]}]')
print("2. content包含两部分:")
print("   - {'type': 'image', 'image': <PIL.Image>}  # 参考图像")
print("   - {'type': 'text', 'text': <instruction>}  # 编辑指令")
print("3. Qwen2.5-VL Processor处理:")
print("   - 图像 → 视觉tokens (前217个)")
print("   - 文本 → 文本tokens")
print("4. 提取隐藏状态:")
print("   - outputs.hidden_states[-1]  # 最后一层")
print("   - 移除视觉tokens: embedding[:, 217:]")
```

### 3.2 深入理解 Enhanced Prompt 机制

```python
# 在 conditioner.py 中，系统会添加一个前缀:
PREFIX_PROMPT = '''Given a user prompt, generate an 'Enhanced prompt'
that provides detailed visual descriptions...'''

# 完整的消息结构:
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": ref_image},
            {"type": "text", "text": f"{PREFIX_PROMPT}\nUser Prompt: {instruction}"}
        ]
    }
]
```

**为什么要 Enhanced Prompt?**
- 让 MLLM 理解编辑意图
- 生成更详细的视觉描述
- 类似于"思考"过程

---

## 阶段 4: 注入机制 (Injection)

### 4.1 理解 Qwen2Connector

```python
"""
阶段4: 理解条件注入机制
关键文件: modules/connector_edit.py
"""
import torch
from modules.connector_edit import Qwen2Connector

# === 创建 Connector ===
connector = Qwen2Connector(
    text_dim=4096,        # MLLM输出维度
    hidden_size=4096,     # DiT的context维度
    num_attention_heads=32,
    num_layers=2,         # Token refiner层数
    seq_len=640,          # 序列长度
)

# === 模拟输入 ===
batch_size = 1
seq_len = 640
text_dim = 4096

# MLLM的输出
llm_embedding = torch.randn(batch_size, seq_len, text_dim)
mask = torch.ones(batch_size, seq_len)
timestep = torch.tensor([0.5])  # 当前扩散步的时间

# === 前向传播 ===
txt_embedding, scalar = connector(
    llm_embedding=llm_embedding,
    attention_mask=mask,
    timesteps=timestep
)

print(f"=== Injection 输出 ===")
print(f"txt_embedding: {txt_embedding.shape}")
print(f"  - 精炼后的文本嵌入，送入DiT的txt流")
print(f"\nscalar: {scalar.shape}")
print(f"  - 全局标量，调制timestep向量")
print(f"  - 公式: vec = vec + vector_in(scalar)")

# === 内部流程 ===
print(f"\n=== 内部处理流程 ===")
print("1. SingleTokenRefiner:")
print("   - 输入: (B, 640, 4096) LLM嵌入")
print("   - 融合timestep信息")
print("   - 通过Transformer精炼每个token")
print("   - 输出: (B, 640, 4096) 精炼后嵌入")
print("")
print("2. Global Projection:")
print("   - 取第一个token: embedding[:, 0]")
print("   - 投影到768维: (B, 768)")
print("   - 作为全局调制信号")
```

### 4.2 注入的三个层次

```
层次1: 序列级注入 (txt_embedding)
    ┌─────────────────────────────────────────┐
    │  DiT 的 txt_in 层                        │
    │  txt = self.txt_in(txt_embedding)       │
    │  维度: 4096 → 3072 (hidden_size)        │
    └─────────────────────────────────────────┘

层次2: 全局向量注入 (scalar → vec)
    ┌─────────────────────────────────────────┐
    │  调制整个timestep向量                    │
    │  vec = vec + self.vector_in(scalar)     │
    │  影响所有Double/Single Stream Block     │
    └─────────────────────────────────────────┘

层次3: 逐层AdaLN调制
    ┌─────────────────────────────────────────┐
    │  每个Block的AdaLN                        │
    │  (shift, scale, gate) = modulation(vec) │
    │  hidden = gate * attention(...)         │
    └─────────────────────────────────────────┘
```

---

## 阶段 5: DiT 核心架构

### 5.1 整体结构

```python
"""
阶段5: 理解 Step1XEdit DiT
关键文件: modules/model_edit.py, modules/layers.py
"""
# Step1XEdit 的核心参数:
config = {
    "in_channels": 64,        # VAE latent patch大小
    "out_channels": 64,       # 输出同样大小
    "hidden_size": 3072,      # Transformer隐藏维度
    "num_heads": 24,          # 注意力头数
    "depth": 19,              # Double-stream blocks数量
    "depth_single_blocks": 38, # Single-stream blocks数量
    "context_in_dim": 4096,   # 文本输入维度
    "vec_in_dim": 768,        # 全局向量维度
}
```

### 5.2 Double-Stream Block 详解

```python
"""
Double-Stream: 图像和文本分别处理，但共享注意力
"""
class DoubleStreamBlock:
    def forward(self, img, txt, vec, pe):
        # vec: timestep + 全局条件向量

        # === 1. AdaLN调制 (各自独立) ===
        img_mod1, img_mod2 = self.img_mod(vec)  # (shift, scale, gate) x 2
        txt_mod1, txt_mod2 = self.txt_mod(vec)

        # === 2. 预归一化 + 调制 ===
        img_modulated = (1 + img_mod1.scale) * self.img_norm1(img) + img_mod1.shift
        txt_modulated = (1 + txt_mod1.scale) * self.txt_norm1(txt) + txt_mod1.shift

        # === 3. 准备QKV ===
        img_qkv = self.img_attn.qkv(img_modulated)
        txt_qkv = self.txt_attn.qkv(txt_modulated)

        # === 4. 拼接进行联合注意力 ===
        q = concat([img_q, txt_q], dim=1)  # 图像和文本的Q拼接
        k = concat([img_k, txt_k], dim=1)  # 图像和文本的K拼接
        v = concat([img_v, txt_v], dim=1)  # 图像和文本的V拼接

        attn_output = attention(q, k, v, pe=pe)  # 带RoPE位置编码

        # === 5. 分割回各自流 ===
        img_attn_out, txt_attn_out = split(attn_output)

        # === 6. 门控残差连接 ===
        img = img + img_mod1.gate * img_attn_out
        txt = txt + txt_mod1.gate * txt_attn_out

        # === 7. FFN (各自独立) ===
        img = img + img_mod2.gate * self.img_mlp(...)
        txt = txt + txt_mod2.gate * self.txt_mlp(...)

        return img, txt
```

### 5.3 Single-Stream Block 详解

```python
"""
Single-Stream: 图像和文本完全融合
"""
class SingleStreamBlock:
    def forward(self, x, vec, pe):
        # x = concat([img, txt], dim=1)  # 已经拼接好

        # === 1. AdaLN调制 ===
        mod, _ = self.modulation(vec)

        # === 2. 并行计算 QKV + MLP输入 ===
        # 效率技巧: 一个Linear同时计算所有
        x_mod = (1 + mod.scale) * self.pre_norm(x) + mod.shift
        qkv_mlp = self.linear1(x_mod)  # 一次计算全部

        q, k, v, mlp_in = split(qkv_mlp, [q_dim, k_dim, v_dim, mlp_dim])

        # === 3. 自注意力 ===
        attn_out = attention(q, k, v, pe=pe)

        # === 4. MLP ===
        mlp_out = self.mlp(mlp_in)

        # === 5. 门控残差 ===
        x = x + mod.gate * (attn_out + mlp_out)

        return x
```

### 5.4 手动跟踪数据流

```python
"""
跟踪一次完整的前向传播
"""
def trace_forward(dit, img_latent, txt_embedding, timestep, vec):
    """
    img_latent: (B, 16, H/8, W/8) VAE输出
    txt_embedding: (B, 640, 4096) Connector输出
    timestep: (B,) 当前扩散步
    vec: (B, 768) 全局条件向量
    """

    # === Step 1: Patchify 图像 ===
    # 将 (B, 16, H/8, W/8) → (B, num_patches, 64)
    img = dit.img_in(patchify(img_latent))
    print(f"Patchified img: {img.shape}")  # (1, 1024, 3072)

    # === Step 2: 处理文本 ===
    txt = dit.txt_in(txt_embedding)
    print(f"Processed txt: {txt.shape}")  # (1, 640, 3072)

    # === Step 3: 时间嵌入 ===
    t_emb = dit.time_in(timestep)  # MLPEmbedder
    vec = t_emb + dit.vector_in(vec)  # 融合全局条件
    print(f"Timestep vec: {vec.shape}")  # (1, 3072)

    # === Step 4: 位置编码 ===
    img_ids = create_image_ids(H//8, W//8)  # 2D位置
    txt_ids = create_text_ids(640)           # 1D位置
    pe = dit.pe_embedder(concat([txt_ids, img_ids]))

    # === Step 5: Double-Stream Blocks ===
    for i, block in enumerate(dit.double_blocks):  # 19次
        img, txt = block(img=img, txt=txt, vec=vec, pe=pe)
        if i == 0:
            print(f"After double block 0: img={img.shape}, txt={txt.shape}")

    # === Step 6: 拼接 ===
    x = torch.cat([txt, img], dim=1)
    print(f"Concatenated: {x.shape}")  # (1, 1664, 3072)

    # === Step 7: Single-Stream Blocks ===
    for i, block in enumerate(dit.single_blocks):  # 38次
        x = block(x, vec=vec, pe=pe)
        if i == 0:
            print(f"After single block 0: {x.shape}")

    # === Step 8: 提取图像部分 ===
    img_out = x[:, 640:]  # 去掉文本部分

    # === Step 9: Final Layer ===
    noise_pred = dit.final_layer(img_out, vec)
    print(f"Predicted noise: {noise_pred.shape}")  # (1, 1024, 64)

    # === Step 10: Unpatchify ===
    noise_pred = unpatchify(noise_pred)  # → (1, 16, H/8, W/8)

    return noise_pred
```

---

## 阶段 6: 扩散采样过程

### 6.1 理解 Flow Matching

```python
"""
阶段6: 理解扩散去噪
关键文件: sampling.py, inference.py
"""
from sampling import get_schedule, get_noise

# === 核心概念 ===
# Flow Matching: 从噪声 x_T 逐步"流动"到干净图像 x_0
# 公式: x_t = (1 - t) * x_0 + t * noise

# === 获取时间表 ===
num_steps = 28
timesteps = get_schedule(
    num_steps=num_steps,
    image_seq_len=1024,  # 图像patch数量
    shift=True,          # 时间偏移
)
print(f"Timesteps: {timesteps}")
print(f"  从 {timesteps[0]:.3f} 到 {timesteps[-1]:.3f}")
print(f"  共 {len(timesteps)} 步")

# === 去噪循环 ===
def denoise_loop(dit, img_latent, txt_emb, vec, timesteps, cfg_scale=6.0):
    """
    img_latent: (B, 16, H/8, W/8) 初始噪声
    """
    x = img_latent

    for i, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        # t_curr: 当前噪声水平 (较高)
        # t_prev: 目标噪声水平 (较低)

        # === 1. 模型预测 ===
        # 预测从 x_t 到 x_0 的"速度场"
        v_pred = dit(
            img=x,
            txt=txt_emb,
            timesteps=torch.tensor([t_curr]),
            vec=vec
        )

        # === 2. CFG (Classifier-Free Guidance) ===
        # 同时预测有条件和无条件的结果
        v_uncond = dit(img=x, txt=empty_txt, timesteps=t_curr, vec=vec)
        v_pred = v_uncond + cfg_scale * (v_pred - v_uncond)

        # === 3. Euler步进 ===
        dt = t_prev - t_curr  # 时间步长 (负数，因为噪声减少)
        x = x + dt * v_pred

        print(f"Step {i}: t={t_curr:.3f} → {t_prev:.3f}")

    return x  # 去噪后的latent
```

### 6.2 CFG 的直观理解

```
CFG (Classifier-Free Guidance) = 条件引导

无条件预测:  "随机生成一张图"
有条件预测:  "生成符合指令的图"

最终预测 = 无条件 + scale * (有条件 - 无条件)
         = 往"符合条件"的方向多走几步

scale越大 → 越严格遵循指令 → 但可能过拟合/不自然
scale越小 → 越自由发挥 → 但可能忽略指令
```

---

## 阶段 7: Reflection 机制 (v1.2新特性)

### 7.1 Thinking Mode

```python
"""
v1.2 引入的思考模式
"""
# 在推理时启用:
result = generator.generate_image(
    ...,
    enable_thinking=True,  # 启用思考
)

# 内部流程:
# 1. MLLM 先"思考"编辑指令
# 2. 生成 reformat_prompt (重构的指令)
# 3. 使用重构指令进行生成

# 示例:
# 原指令: "把车变红"
# 重构后: "将图像中的白色汽车的车身颜色更改为鲜艳的红色，
#          保持汽车的形状、纹理和周围环境不变"
```

### 7.2 Reflection Mode

```python
"""
反思模式: 迭代优化生成结果
"""
result = generator.generate_image(
    ...,
    enable_reflection=True,   # 启用反思
    max_reflection_steps=3,   # 最多反思3次
)

# 内部流程:
# 1. 生成初始图像
# 2. MLLM评估: "这个结果好吗？哪里需要改进？"
# 3. 如果不满意:
#    - 调整参数/重构指令
#    - 重新生成
# 4. 选择最佳结果输出

# 返回信息:
# - think_info: 思考过程的trace
# - best_info: 最终选择的评估信息
```

---

## 📝 实践练习

### 练习1: 追踪Tensor形状

运行推理，打印每个阶段的tensor形状:

```python
# 在 inference.py 的关键位置添加:
print(f"[Stage] tensor_name: {tensor.shape}")
```

### 练习2: 可视化中间结果

```python
# 保存VAE latent的可视化
import matplotlib.pyplot as plt

def visualize_latent(latent, name):
    # latent: (1, 16, H, W)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        ax.imshow(latent[0, i].cpu().numpy(), cmap='viridis')
        ax.set_title(f'Channel {i}')
        ax.axis('off')
    plt.savefig(f'{name}_latent.png')
```

### 练习3: 比较不同CFG值

```python
for cfg in [2.0, 4.0, 6.0, 8.0, 10.0]:
    result = generator.generate_image(
        ...,
        cfg_guidance=cfg
    )
    result.save(f"cfg_{cfg}.png")
```

### 练习4: 理解Double-Stream的交互

在 `layers.py` 的 `DoubleStreamBlock.forward` 中:
1. 打印注意力权重矩阵的形状
2. 可视化img对txt的attention分布

---

## 🔑 关键概念总结

| 概念 | 文件位置 | 一句话解释 |
|:---|:---|:---|
| **VAE Latent** | `autoencoder.py` | 图像的压缩表示 (256x256 → 32x32x16) |
| **MLLM Embedding** | `conditioner.py` | 编辑指令的语义理解 (640x4096) |
| **Connector** | `connector_edit.py` | 桥接MLLM和DiT，注入timestep感知 |
| **Double-Stream** | `layers.py:300+` | 图像/文本分开处理但联合注意力 |
| **Single-Stream** | `layers.py:400+` | 图像/文本完全融合处理 |
| **AdaLN** | `layers.py` | 用timestep向量调制每层输出 |
| **CFG** | `inference.py` | 控制遵循指令的程度 |
| **Flow Matching** | `sampling.py` | 从噪声逐步"流动"到干净图像 |

---

## 🚀 下一步

1. 跑通基础推理 → 建立直观感受
2. 逐个阶段添加print语句 → 理解数据流
3. 修改参数观察变化 → 建立因果理解
4. 阅读论文 → 补充理论背景
5. 尝试LoRA微调 → 实践应用

有问题随时问我！ 🎉
