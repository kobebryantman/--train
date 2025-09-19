#     1.  从 `ParticleFilter` 获取当前的信念状态。
#     2.  将其转换为神经网络所需的输入张量格式。
#     3.  将张量送入网络，进行一次前向传播。
#     4.  获取策略头的输出。
#     5.  根据这个概率分布选择一个落子点（例如，总是选择概率最高的点，或者在训练时加入一些随机探索）。
from BeliefStateManager import ParticleFilter