import torch
import torch.distributed as dist
from collections import deque

class SGPHook:
    """
    动态阈值随机梯度扰动 (Stochastic Gradient Perturbation with Dynamic Threshold)
    用队列存储最近的梯度范数均值，自动调整阈值
    """
    def __init__(self, alpha=1e-3, window=100, factor=0.1, decay=False):
        """
        参数:
            alpha: 扰动强度
            window: 动态窗口大小，计算最近多少步的平均梯度范数
            factor: 阈值比例，例如 0.1 表示 (平均梯度范数 * 0.1)
            decay: 是否随 epoch 衰减扰动
        """
        self.alpha = alpha
        self.window = window
        self.factor = factor
        self.decay = decay
        self.epoch = 0
        self.grad_history = deque(maxlen=window)

    def apply_sgp(self, model):
        # 计算梯度范数
        total_grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_grad_norm += (param.grad.norm() ** 2)
        total_grad_norm = total_grad_norm.sqrt()

        # 更新历史
        self.grad_history.append(total_grad_norm.item())
        avg_norm = sum(self.grad_history) / len(self.grad_history)
        grad_threshold = avg_norm * self.factor

        if total_grad_norm < grad_threshold:
            alpha_eff = self.alpha
            if self.decay:
                alpha_eff = self.alpha / (1 + 0.1 * self.epoch)

            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        noise = torch.randn_like(param.grad) * alpha_eff

                        # ✅ 仅在分布式环境下做同步
                        if dist.is_available() and dist.is_initialized():
                            dist.broadcast(noise, src=0)

                        param.grad += noise

        return total_grad_norm.item(), grad_threshold

    def step_epoch(self):
        self.epoch += 1
