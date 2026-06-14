import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearAdaptiveCrossEntropyLoss(nn.Module):
    def __init__(self, reduction='mean', eps=1e-12):
        """
        loss = - (1 - q) * log(q), 其中 q 是正确类别的 softmax 概率 Q(x_c)
        reduction: 'mean'|'sum'|'none'
        eps: 为了数值稳定性，在 log 中防止 log(0)
        """
        super().__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, logits, targets):
        """
        logits: [B, C] 未归一化的得分
        targets: [B] 整数标签
        """
        log_probs = F.log_softmax(logits, dim=1)  # [B, C]
        # 取出正确类别的 log q
        log_q = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B]
        q = log_q.exp()  # q = Q(x_c)
        loss = - (1.0 - q) * log_q  # 等价于 -(1 - q) * log(q)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class LabelSmoothingCrossEntropyLoss(nn.Module):
    def __init__(self,num_classes, smoothing=0.1, reduction='mean'):
        """
        解决过拟合损失
        smoothing: 0.1
        reduction: 'mean'|'sum'|'none'
        """
        super(LabelSmoothingCrossEntropyLoss,self).__init__()
        self.confidence = 1.0 - smoothing
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        logits: [B, C] 未归一化的得分
        targets: [B] 整数标签
        """
        n_classes = logits.size(1)
        pred = logits.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist  = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1,targets.unsqueeze(1),self.confidence)

        loss = torch.sum(-true_dist * pred , dim =-1)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

class FocalLoss(nn.Module):
    def __init__(self,  gamma=2,alpha=None, reduction='mean'):
        """
        解决类别不平衡
        alpha: 0.25
        gamma: 2
        reduction: 'mean'|'sum'|'none'
        """
        super(FocalLoss,self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self,logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none',weight=self.alpha)
        pt = torch.exp(-ce_loss)
        loss = ((1-pt)**self.gamma) *ce_loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

class ConsistencyLossKL(nn.Module):
    def __init__(self, reduction="batchmean", symmetric=False, eps=1e-8):
        """
        KL 散度一致性损失
        Args:
            reduction: "batchmean" | "mean" | "sum"
            symmetric: 是否使用对称 KL (True 时返回 0.5*(KL(p||q)+KL(q||p)))
            eps: 防止 log(0)
        """
        super().__init__()
        self.reduction = reduction
        self.symmetric = symmetric
        self.eps = eps

    def forward(self, logits1, logits2):
        """
        Args:
            logits1, logits2: [B, C] 或 [B, C, H, W]
                模型输出的 logits（推荐），也可以是概率
        """
        # 转换为概率分布
        p = F.softmax(logits1, dim=1)
        q = F.softmax(logits2, dim=1)

        # 避免 log(0)
        p = torch.clamp(p, self.eps, 1.0)
        q = torch.clamp(q, self.eps, 1.0)

        # 计算 KL(p||q)
        kl_pq = F.kl_div(p.log(), q, reduction=self.reduction)

        if self.symmetric:
            kl_qp = F.kl_div(q.log(), p, reduction=self.reduction)
            return 0.5 * (kl_pq + kl_qp)
        else:
            return kl_pq



class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (稳定版)"""
    def __init__(self, temperature=0.1, eps=1e-8):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, features, labels):
        """
        features: [B, C]
        labels: [B]
        """
        # 防止 features 里有 NaN/Inf
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)

        # 归一化特征向量，避免 norm=0
        features = F.normalize(features, dim=1, eps=self.eps)

        device = features.device
        batch_size = features.shape[0]

        # 相似度矩阵 [B, B]
        similarity_matrix = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # 防止数值爆炸，减去最大值
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()

        # 构造 mask，mask[i,j]=1 表示同类
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # 去掉自己跟自己的对比
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size).to(device)
        mask = mask * logits_mask

        # log-softmax 计算对比概率
        log_prob = F.log_softmax(logits, dim=1)

        # 只取正样本的 log_prob
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1).clamp(min=1))

        # loss = - E[log_prob_pos]
        loss = -mean_log_prob_pos.mean()

        # 防护：如果 loss 出现 nan，就替换成 0
        if torch.isnan(loss):
            print("⚠️ NaN detected in loss, replacing with 0.0")
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        return loss



if __name__ == '__main__':
    torch.manual_seed(42)

    B, D = 8, 16  # batch size=8, feature_dim=16
    # 模拟特征（通常来自CNN/RNN）
    features = torch.randn(B, D)

    # 模拟标签（同类会有多个）
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    print("Features shape:", features.shape)
    print("Labels:", labels)



