import torch

# 加载模型权重
state_dict = torch.load("checkpoints/dotdash_pretrained.pth", map_location="cpu")

# 打印所有 key 和对应的 shape
for k, v in state_dict.items():
    print(k, v.shape)