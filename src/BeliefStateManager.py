"""
Phantom Go 信念状态管理器
"""
from __future__ import annotations
import random
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
import torch
from sgfmill.boards import Board #基于sgfmill规则就不用检查

# 类型别名
Color = str  # 'b' | 'w'
Move = Tuple[int, int]  # (row, col)

# ---------- 工具 ----------
def other(c: Color) -> Color:
    if c == "b":
        return "w"
    else:
        return "b"

def move_to_sgf(move: Move) -> str:
    r, c = move
    return "ABCDEFGHJKLMNOPQRSTUVWXYZ"[c] + str(r + 1)

def colour_to_str(colour: str) -> str:
    """sgfmill 内部就是把 'b'/'w' 原样返回，我们自己写一份即可。"""
    if colour not in {"b", "w"}:
        raise ValueError("colour must be 'b' or 'w'")
    return colour
# over
# 规则定义
def _sigmill_is_legal(board, move, color):
    r, c = move
    bsize = len(board.board)          # 先修好 size 问题
    # 1. 出界
    if not (0 <= r < bsize and 0 <= c < bsize):
        return False
    # 2. 非空
    if board.get(r, c) is not None:
        return False
    # 3. 一眼（四周同色且非边界）
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    eye = True
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < bsize and 0 <= nc < bsize:
            if board.get(nr, nc) != color:
                eye = False
                break
        else:
            eye = False
            break
    if eye:
        return False
    # 4. 自杀 heuristic（四周有气即可）
    libs = 0
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < bsize and 0 <= nc < bsize:
            s = board.get(nr, nc)
            if s is None:
                libs += 1
            elif s == color and _count_liberties(board, nr, nc) >= 2:
                libs += 1
            elif s != color and _count_liberties(board, nr, nc) == 1:
                libs += 1
            if libs:
                break
    return libs > 0

def _count_liberties(board, r, c):
    """给一块石头数气，BFS 只数边界空点，不递归整个块，够用即可"""
    from collections import deque
    bsize = len(board.board)
    color = board.get(r, c)
    if color is None:
        return 0
    seen, q = set(), deque([(r, c)])
    libs = 0
    while q:
        cr, cc = q.popleft()
        if (cr, cc) in seen:
            continue
        seen.add((cr, cc))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < bsize and 0 <= nc < bsize:
                s = board.get(nr, nc)
                if s is None:
                    libs += 1
                    if libs >= 2:          # 早停，够用
                        return libs
                elif s == color:
                    q.append((nr, nc))
    return libs
# over

# ---------- 粒子 ----------
class Particle:
    """一个平行世界：棋盘快照 + 下一手是谁."""
    __slots__ = ("board", "next_player", "history") ## 只许有这俩属性,把动态字典换成固定数组，省内存 + 防手滑

    def __init__(self, board: Board, next_player: Color, history=None):
        self.board = board.copy()
        self.next_player = next_player
        self.history = history.copy() if history else []    # List[Tuple[Color, Move]]

    def __repr__(self):
        # 把棋盘转成人类可读字符串
        from sgfmill import ascii_boards
        return (f"Particle(next={self.next_player}, "
                f"board=\n{ascii_boards.render_board(self.board)}\n"
                f"history={self.history})")

    def copy(self) -> "Particle":
        return Particle(self.board, self.next_player, self.history.copy())

    def board_key(self) -> tuple:
        """返回可哈希的棋盘指纹（含 next_player）"""
        # 把二维棋盘展平成元组
        flat = tuple(
            tuple(col if col is not None else '' for col in row)
            for row in self.board.board
        )
        return flat + (self.next_player,)  # 加上颜色，防止镜像混淆
# over

# ---------- 滤波器 ----------
class ParticleFilter:
    def __init__(self, board_size: int = 9, num_particles: int = 100):
        self.size = board_size
        self.N = num_particles
        self.particles: List[Particle] = []

    # ---- 1. 初始化 ----
    def initialize_uniform(self, first_player: Color = "b") -> None:
        """对手第一手：均匀随机采样所有空点."""
        legal = [(r, c) for r in range(self.size) for c in range(self.size)] #[9x9:[[(0,0),(0,1)...],[...]...]]
        # 允许重复采样，保证粒子数恰好 = N
        self.particles = []
        for _ in range(self.N):
            r, c = random.choice(legal)  # 每粒子独立抽一次
            b = Board(self.size)
            b.play(r, c, first_player)
            self.particles.append(Particle(b, other(first_player), [(first_player, (r, c))]))

    # ---- 2. 自己落子（批量并行版） ----
    def update_my_move(self, policy: torch.Tensor, next_color: Color) -> None:
        """
        policy: (B*B+1,) 的 softmax 向量
        并行版：一次性算出 N 个粒子的合法掩码 → 一次性采样 → 一次性落子
        """
        B, N = self.size, self.N
        device = policy.device

        # 1. 先一次性把「全图所有空点」扫一遍，得到全局合法掩码
        base_mask = torch.zeros(B * B + 1, dtype=torch.bool, device=device)
        # 先扫空点
        empty_rc = [(r, c) for r in range(B) for c in range(B)]
        for idx, (r, c) in enumerate(empty_rc):
            # 只要有一个粒子认为 (r,c) 合法，就保留 1
            # 这里用“any”逻辑，后面真正落子时每个粒子还会再检查一次自杀/打劫，
            # 但采样阶段我们允许稍微“宽松”一点，保证不丢可行点即可。
            if any(_sigmill_is_legal(p.board, (r, c), next_color) for p in self.particles):
                base_mask[idx] = True
        base_mask[B * B] = True  # pass 永远合法

        # 2. 铺成 (N, B*B+1) 的.bool 矩阵
        mask = base_mask.unsqueeze(0).expand(N, -1)  # (N, B*B+1)

        # 3. 零化非法动作并重新归一化
        prob = policy.unsqueeze(0).expand(N, -1)  # (N, B*B+1)
        prob = torch.where(mask, prob, 0.0)
        sum_p = prob.sum(dim=1, keepdim=True)
        # 极端情况：某一行全 0 → 强制 pass
        prob = torch.where(sum_p > 0, prob / sum_p, 0.0)
        prob[:, B * B] = torch.where(sum_p.squeeze() == 0, 1.0, prob[:, B * B])

        # 4. 一次性采样 N 个动作
        mv_idx = torch.multinomial(prob, num_samples=1, replacement=True).squeeze(1)  # (N,)

        # 5. 并行落子（容错版）
        new_parts = []
        for i, p in enumerate(self.particles):
            idx = mv_idx[i].item()
            tmp = p.copy()
            if idx == B * B:  # 采样到 pass
                tmp.next_player = other(next_color)
            else:  # 采样到具体坐标
                r, c = divmod(idx, B)
                try:
                    tmp.board.play(r, c, next_color)
                except ValueError:  # 自杀/劫/已占
                    # 当场退赛 → 强制 pass
                    tmp = p.copy()
                    tmp.next_player = other(next_color)
                else:  # 落子成功
                    tmp.history.append((next_color, (r, c)))
                    tmp.next_player = other(next_color)
            new_parts.append(tmp)

        self.particles = new_parts
        if len(self.particles) < self.N:
            self._replenish_to_N()

    # ---- 3. 对手预测（均匀版）----
    def predict_opponent_uniform(self) -> None:
        """
        每个粒子 → 枚举全部合法点 → 均匀权重 → 系统重采样压回 N。
        后期可替换为 KataGo 加权策略。
        """
        new_parts: List[Particle] = []
        weights: List[float] = []

        for p in self.particles:
            legal = []
            for r in range(self.size):
                for c in range(self.size):
                    if p.board.get(r, c) is None:
                        tmp = p.board.copy()
                        try:
                            tmp.play(r, c, p.next_player)
                            legal.append((r, c))
                        except Exception:
                            continue
            if not legal:          # 无子可下 → pass
                legal = ["pass"]

            w = 1.0 / len(legal)   # 均匀（代替换成katago预测）TODO
            for mv in legal: #[(r,c)...]
                tmp = p.copy()
                if mv == "pass":
                    tmp.next_player = other(p.next_player)
                else:
                    tmp.board.play(*mv, p.next_player)
                    tmp.history = p.history + [(p.next_player, mv)]  # 历史也要分叉
                    tmp.next_player = other(p.next_player)
                new_parts.append(tmp)
                weights.append(w)

        # 系统重采样
        self.particles = self._systematic_resample(new_parts, weights, self.N)
        if len(self.particles) < self.N:
            self._replenish_to_N()

    # ---- 4. 观测过滤 ----
    def filter_observation(self, move: Move, obs_type: str) -> None:
        """
        obs_type:
          'illegal'          – 该点已有子，保留“该点为空”的粒子
          'opponent_played'  – 对手确实下在这，保留“该点有对手子”的粒子
        """
        r, c = move
        weights = []
        for p in self.particles:
            stone = p.board.get(r, c)
            if obs_type == "opponent_played":
                # 给“对手确实在此”的粒子高权重
                w = 1.0 if stone == other(p.next_player) else 0.1
            elif obs_type == "illegal":
                w = 0.1 if stone is not None else 1.0
            weights.append(w)
        # 权重重采样，保留低概率但不让它归零
            # 权重归一化后系统重采样
        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        self.particles = self._systematic_resample(self.particles, weights, self.N)
        if len(self.particles) < self.N:
            self._replenish_to_N()

    # ---- 5. 重采样 ---- （可优化）
    @staticmethod
    def _systematic_resample(parts: List[Particle], weights: List[float], N: int) -> List[Particle]:
        positions = (np.arange(N) + random.random()) / N
        cumsum = np.cumsum(weights)
        idx = np.searchsorted(cumsum, positions)
        return [parts[i].copy() for i in idx]

    # ---- 6. 维护粒子数 ----TODO
    def _replenish_to_N(self):
        shortage = self.N - len(self.particles)
        if shortage <= 0:
            return
        # 1. 用“最可能粒子”做母本
        base = self.most_likely_particle()
        # 2. 在合法空点里**高斯扰动**或**KataGo 策略采样**
        legal = [(r, c) for r in range(self.size) for c in range(self.size)
                 if base.board.get(r, c) is None]
        if not legal:
            legal = ["pass"]
        # 3. 采样并克隆
        choices = random.choices(legal, k=shortage)
        for mv in choices:
            new_p = base.copy()
            if mv != "pass":
                new_p.board.play(*mv, new_p.next_player)
                new_p.history.append((new_p.next_player, mv))
                new_p.next_player = other(new_p.next_player)
            self.particles.append(new_p)

    # ---- 7. 诊断 ----
    def most_likely_board(self) -> Board:
        """投票：出现次数最多的棋盘。"""
        from collections import Counter

        def key(p: Particle):
            return p.board.encode()

        c = Counter(self.particles)
        best_p, _ = c.most_common(1)[0]
        return best_p.board.copy()

    def __len__(self):
        return len(self.particles)

    # ---- 8. 诊断 + 历史 ----
    def most_likely_particle(self) -> Particle:
        from collections import defaultdict
        vote = defaultdict(float)
        for p in self.particles:
            key = p.board_key()
            vote[key] += 1.0 / len(self.particles)

        best_key, _ = max(vote.items(), key=lambda kv: kv[1])
        for p in self.particles:
            if p.board_key() == best_key:
                return p


    # ---- 9. 格式转换 ----
    def belief_to_tensor(self,
            perspective: str,
            next_color: Color,
            particles: List[Particle],
            board_size: int,
    ) -> torch.Tensor:
        """现场计算全部 5 图 → (1, 5, B, B)"""
        N = len(particles)
        my_stones = np.zeros((board_size, board_size), dtype=np.float32)
        opp_prob = np.zeros((board_size, board_size), dtype=np.float32)
        my_last = np.zeros((board_size, board_size), dtype=np.float32)
        opp_last = np.zeros((board_size, board_size), dtype=np.float32)
        legal = np.ones((board_size, board_size), dtype=np.uint8)
        if (perspective == "self"):
            side = np.ones((board_size, board_size), dtype=np.float32) # 0表示对方视角，# 强制我方视角
        else:
            side = np.zeros((board_size, board_size), dtype=np.float32)
        # 1. 我方石头 + 对手存在概率
        for p in particles:
            for r in range(board_size):
                for c in range(board_size):
                    stone = p.board.get(r, c)
                    if stone == next_color:
                        my_stones[r, c] += 1.0 / N
                    elif stone == other(next_color):
                        opp_prob[r, c] += 1.0 / N

        # 2. 最后一手（与当前玩家对齐）
        for p in particles:
            if p.history:
                color, (r, c) = p.history[-1]
                if color == other(next_color):
                    opp_last[r, c] += 1.0 / N
                if len(p.history) >= 2:
                    color, (r, c) = p.history[-2]
                    if color == next_color:
                        my_last[r, c] += 1.0 / N

        # 3. 合法掩码（硬 0/1）
        for r in range(board_size):
            for c in range(board_size):
                legal[r, c] = int(any(
                    _sigmill_is_legal(p.board, (r, c), next_color) for p in particles
                ))

        stacked = np.stack([my_stones, opp_prob, my_last, opp_last, legal, side], axis=0)
        #my_stones	当前玩家自己的棋子	0 或 1	表示我方棋子的位置。
        # opp_prob	对手存在概率（粒子平均）	0 ~ 1	表示对手棋子存在的概率。
        # my_last	当前玩家最近 1 手落子	0 或 1	表示我方最近一步的落子位置。
        # opp_last	对手最近 1 手落子	0 或 1	表示对手最近一步的落子位置。提示网络“对手刚攻哪”，学反击/夹击
        # legal	合法掩码, 表示每个位置是否可以合法落子。（自杀/打劫=0）
        # 当前玩家指的是该落子的一方
        return torch.from_numpy(stacked).float().unsqueeze(0)


    def showParticles(self):
        for i, p in enumerate(self.particles):
            print(f"--- particle {i} ---")
            print(p)
# over

#  测试
from sgfmill import ascii_boards

def main():
    # 1. 创建 9×9 滤波器
    pf = ParticleFilter(board_size=9, num_particles=1000)
    # 2. 初始：黑先手， uniform 随机第一手
    pf.initialize_uniform(first_player="b")
    # 3. 自己（白）下 D4
    # B = 9
    # policy = torch.zeros(B * B + 1)
    # for idx in range(B * B):
    #     r, c = divmod(idx, B)
    #     policy[idx] = 9 - max(abs(r - 4), abs(c - 4))  # 中心高
    # policy += 0.1  # 平滑
    # policy[-1] = 0.01  # pass
    # policy = policy.softmax(dim=0)  # 归一化
    # pf.update_my_move(policy, next_color="w")
    # 4. 预测对手一步和自己一步（均匀策略）
    pf.predict_opponent_uniform()
    pf.predict_opponent_uniform()
    # 5. 观测：服务器说 “D4 非法（已有子）”
    # pf.filter_observation(move=(3, 3), obs_type="illegal")
    # 6. 再来一次对手真实落子观测
    # pf.filter_observation(move=(2, 2), obs_type="opponent_played")  # 对手 C3
    print("=== 全流程通过 ===")
    #7. 落子记录
    best_particle = pf.most_likely_particle()
    print("最可能局面：")
    print(ascii_boards.render_board(best_particle.board), "\n")
    print("对应历史（共 {} 手）：".format(len(best_particle.history)))
    for i, (color, mv) in enumerate(best_particle.history, 1):
        print(f"{i:2d}. {color} {move_to_sgf(mv)}")
    print("-" * 20)
    pf.showParticles()

    tensor = pf.belief_to_tensor("self","w", pf.particles, 9)
    print("当前颜色棋子全部落子位置",tensor[0][0])
    print("对方棋子存在概率",tensor[0][1])
    print("my_last",tensor[0][2])
    print("opp_last",tensor[0][3])
    print("合法位置",tensor[0][4])
    print("是否落子方视角",tensor[0][5])



if __name__ == "__main__":
    main()