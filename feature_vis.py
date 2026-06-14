import torch
import numpy as np
import random
from tqdm import tqdm

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


# ===============================
# 1. 固定随机种子（论文必做）
# ===============================
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

features = []

# ===============================
# 2. 特征提取（只用 x, y）
# ===============================
@torch.no_grad()
def extract_features(
    model,
    dataloader,
    device="cuda",
    max_samples=1000
):
    model.eval()

    feats = []
    labels = []

    for batch in tqdm(dataloader, desc="Extracting features"):
        x, y = batch
        x = x.to(device)

        # ===== 你的模型输出 =====
        output, time_feature, spatial_feature, kl_loss_1, kl_loss_2 = model(x)
        # _ , feat= model(x)
        # _ = model(x)

        # ===== 选择你要画的特征 =====
        # 推荐：time_feature（512 维）
        feat = 0.8*spatial_feature + 0.2*time_feature
        feat = feat.detach().cpu()


        # feat =  features[-1].detach().cpu()
        feats.append(feat)
        labels.append(y.cpu())

        if sum(f.shape[0] for f in feats) >= max_samples:
            break

    feats = torch.cat(feats, dim=0)[:max_samples]
    labels = torch.cat(labels, dim=0)[:max_samples]

    # L2 normalize（强烈推荐）
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6)

    return feats.numpy(), labels.numpy()


# ===============================
# 3. PCA + t-SNE
# ===============================
def run_tsne(
    features,
    pca_dim=50,
    perplexity=30,
    n_iter=3000,
    seed=0
):
    """
    features: [N, D]
    return:   [N, 2]
    """
    print("Running PCA...")
    pca = PCA(n_components=pca_dim, random_state=seed)
    features_pca = pca.fit_transform(features)

    print("Running t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        init="pca",
        learning_rate="auto",
        random_state=seed
    )
    features_tsne = tsne.fit_transform(features_pca)

    return features_tsne


# ===============================
# 4. 可视化（颜色 = 类别）
# ===============================
def plot_tsne(
    tsne_feat,
    labels,
    title="ActLDR Feature Visualization",
    save_path=None
):
    plt.figure(figsize=(6, 6))

    classes = np.unique(labels)
    colors = plt.cm.get_cmap("tab10", len(classes))  # 离散颜色

    for i, c in enumerate(classes):
        idx = labels == c
        plt.scatter(
            tsne_feat[idx, 0],
            tsne_feat[idx, 1],
            s=14,
            alpha=0.8,
            color=colors(i),
            label=f"Class {c}"
        )

    # plt.legend(
    #     fontsize=8,
    #     markerscale=1.5,
    #     frameon=True
    # )

    plt.xticks([])
    plt.yticks([])
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


# ===============================
# 5. 主函数
# ===============================
def main(
    model,
    dataloader,
    device="cuda",
    max_samples=1000
):
    set_seed(0)

    features, labels = extract_features(
        model=model,
        dataloader=dataloader,
        device=device,
        max_samples=max_samples
    )

    # ===== 强烈建议你保留这行 =====
    print("Unique labels:", np.unique(labels))

    tsne_feat = run_tsne(
        features,
        pca_dim=50,
        perplexity=30,
        n_iter=1000
    )

    plot_tsne(
        tsne_feat,
        labels,
        title="ActLDR Feature Visualization",
        save_path="ActLDR_fuse_feature_ucf101.png"
    )


# ===============================
# 6. 直接运行（按你工程来）
# ===============================
if __name__ == "__main__":
    def hook_fn(module, input, output):
        features.append(output.flatten(1))
    from common import *
    from torch.utils.data import DataLoader

    # ===== 模型 =====
    model = load_model_from_config(
        r"/data1/lh/PyCharmProject/Skmamba/config/UCF_TempConvModelRGBConfig.yaml"
    )
    model = load_model(
        model,
        r"/data1/lh/PyCharmProject/Skmamba/my_ucf_acc8111.pth"
    ).cuda()

    # R3d
    # model = video_models.r3d_18()
    # model.fc = torch.nn.Linear(model.fc.in_features, 120)  # 修改输出类别
    # handle = model.avgpool.register_forward_hook(hook_fn)

    #mc3
    # model = video_models.mc3_18()
    # model.fc = torch.nn.Linear(model.fc.in_features, 120)
    # handle = model.avgpool.register_forward_hook(hook_fn)


    # swin3d
    # model = video_models.swin3d_b()
    # model.head = torch.nn.Linear(model.head.in_features, 120)
    # handle = model.avgpool.register_forward_hook(hook_fn)

    # VideoMAE
    # from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    #
    # config = VideoMAEConfig(
    #     image_size=56,
    #     num_frames=16,
    #     num_labels=120
    # )
    # model = VideoMAEForVideoClassification(config)  # (1, 16,3, 56, 56)
    # handle = model.fc_norm.register_forward_hook(hook_fn)

    # Timesformer
    # from transformers import TimesformerConfig, TimesformerForVideoClassification
    #
    #
    # def hook_fn(module, input, output):
    #     """
    #     output shape:
    #     [B, N+1, 768]
    #     第 0 个 token 是 CLS
    #     """
    #     cls_feat = output[:, 0, :]  # 取 CLS token
    #     features.append(cls_feat.detach().cpu())
    #
    # config = TimesformerConfig(
    #     image_size=56,
    #     num_frames=16,
    #     num_labels=120,
    #     attention_type='divided_space_time'
    # )
    # model = TimesformerForVideoClassification(config)  # (1, 16,3, 56, 56)
    # handle = model.timesformer.layernorm.register_forward_hook(hook_fn)
    # model = load_model(
    #     model,
    #     r"D:\PyCharmProject\Skmamba\timesformer_ntu_xset_acc0720.pth"
    # ).cuda()


    # ConvAcTransformer
    # def hook_fn(module, input, output):
    #     """
    #     output shape:
    #     [B, N+1, 768]
    #     第 0 个 token 是 CLS
    #     """
    #     cls_feat = output[:, 0, :]  # 取 CLS token
    #     features.append(cls_feat.detach().cpu())
    # model = load_model_from_config(
    #     r"D:\PyCharmProject\Skmamba\config\NTU_ConvAcTransformerConfig.yaml"
    # )
    # handle = model.transformer_encoder.ln.register_forward_hook(hook_fn)



    # model = load_model(
    #     model,
    #     r"D:\PyCharmProject\Skmamba\convactransformer_ntu_xset_acc1253.pth"
    # ).cuda()


    # ConvAcTransformer
    # def hook_fn(module, input, output):
    #     """
    #     output shape:
    #     [B, N+1, 768]
    #     第 0 个 token 是 CLS
    #     """
    #     cls_feat = output[:, 0, :]  # 取 CLS token
    #     features.append(cls_feat.detach().cpu())
    # model = load_model_from_config(
    #     r"D:\PyCharmProject\Skmamba\config\NTU_STCrossTransformerConfig.yaml"
    # )
    #
    # model = load_model(
    #     model,
    #     r"D:\PyCharmProject\Skmamba\cast_ntu_xset_acc0083.pth"
    # ).cuda()


    # ===== 数据 =====
    data_path = r"/data1/lh/PyCharmProject/datasets/ucf101"
    split = "test_vis"

    dataset = UCFDataset(data_path, split,is_transformers_model=False)
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=1,
        drop_last=False
    )

    main(model, dataloader)

