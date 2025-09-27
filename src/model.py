"""
Belief-State → Policy + Value
PyTorch 1.10+ , Python 3.8+
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary
import numpy as np
from typing import Tuple, Optional
import torch.nn.functional as F
from sgfmill import ascii_boards
from BeliefStateManager import ParticleFilter, move_to_sgf

BoardSize = int(9)  # 9 or 19



# ---------- 骨干：轻量 ResNet ----------
class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class BeliefNet(nn.Module):
    def __init__(self, board_size = BoardSize, channels: int = 256, num_blocks: int = 8):
        super().__init__()
        self.board_size = board_size
        self.ch = channels

        # 输入 6 通道
        self.stem = nn.Sequential(
            nn.Conv2d(6, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # ResNet 骨干
        self.backbone = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        # Policy Head  (输出 logits，后续用 softmax 归一化)
        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size + 1)

        # Value Head   (输出 [-1, 1] 胜率，黑视角)
        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc = nn.Sequential(
            nn.Linear(board_size * board_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 5, B, B)
        return:
            policy_logits: (B, B*B)   未归一化 logit
            value:         (B, 1)     [-1, 1]
        """
        B, C, H, W = x.shape
        x = self.stem(x)
        x = self.backbone(x)

        # Policy
        pol = F.relu(self.policy_bn(self.policy_conv(x)))
        pol = pol.view(B, -1)                      # (B, 2*H*W)
        pol_logits = self.policy_fc(pol)           # (B, H*W)

        # Value
        val = F.relu(self.value_bn(self.value_conv(x)))
        val = val.view(B, -1)
        value = self.value_fc(val)                 # (B, 1)  [-1, 1]

        return pol_logits, value

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BeliefNet().to(device)
    out = summary(model,input_size=(6,9,9))
    print(out)
    writer = SummaryWriter('./data/model')
    tensor_input = torch.randn(1,6,9,9)
    tensor_input = tensor_input.to(device)
    writer.add_graph(model, tensor_input)





# # ---------- 快速测试 ----------
# if __name__ == "__main__":

#     # 1. 创建 9×9 滤波器
#     pf = ParticleFilter(board_size=9, num_particles=1000)
#     # 2. 初始：黑先手， uniform 随机第一手
#     pf.initialize_uniform(first_player="b")
#     # 3. 自己（白）下 D4
#     # B = 9
#     # policy = torch.zeros(B * B + 1)
#     # for idx in range(B * B):
#     #     r, c = divmod(idx, B)
#     #     policy[idx] = 9 - max(abs(r - 4), abs(c - 4))  # 中心高
#     # policy += 0.1  # 平滑
#     # policy[-1] = 0.01  # pass
#     # policy = policy.softmax(dim=0)  # 归一化
#     # pf.update_my_move(policy, current_color="w")
#     # 4. 预测对手一步和自己一步（均匀策略）
#     pf.predict_opponent_uniform()
#     # pf.predict_opponent_uniform()
#     # 5. 观测：服务器说 “D4 非法（已有子）”
#     # pf.filter_observation(move=(3, 3), obs_type="illegal")
#     # 6. 再来一次对手真实落子观测
#     # pf.filter_observation(move=(2, 2), obs_type="opponent_played")  # 对手 C3
#     print("=== 全流程通过 ===")
#     # 7. 落子记录
#     best_particle = pf.most_likely_particle()
#     print("最可能局面：")
#     print(ascii_boards.render_board(best_particle.board), "\n")
#     print("对应历史（共 {} 手）：".format(len(best_particle.history)))
#     for i, (color, mv) in enumerate(best_particle.history, 1):
#         print(f"{i:2d}. {color} {move_to_sgf(mv)}")
#     print("-" * 20)
#     pf.showParticles()

#     tensor = pf.belief_to_tensor("self", "b", pf.particles, 9)
#     print("当前颜色棋子全部落子位置", tensor[0][0])
#     print("对方棋子存在概率", tensor[0][1])
#     print("当前一步落子", tensor[0][2])
#     print("上一步落子", tensor[0][3])
#     print("合法位置", tensor[0][4])
#     print("是否我方视角", tensor[0][5])

#     B = 9
#     net = BeliefNet(B)
#     # 6 通道输入

#     pol, val = net(tensor)
#     print("Policy shape:", pol.shape)   # torch.Size([1, 81])
#     print("Policy :", pol)
#     print("Value shape:", val.shape)    # torch.Size([1, 1])
#     print("Value range:", val.item())   # ∈ [-1, 1]