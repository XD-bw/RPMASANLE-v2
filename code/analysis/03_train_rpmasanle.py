import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import itertools
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
import pandas as pd

# Core configuration (GISAID-specific paths)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Feature output paths, shared with 02_extract_esm2_embeddings.py
# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

DATA_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")

# GISAID model checkpoint directory
CKPT_DIR = os.path.join(OUT_ROOT, "checkpoints_gisaid")

if not os.path.exists(CKPT_DIR):
    os.makedirs(CKPT_DIR)

class CFG:
    BATCH_SIZE = 32
    EPOCHS = 100
    LR = 1e-4
    WEIGHT_DECAY = 1e-2
    LMMD_WEIGHT = 1.0
    LAMBDA_GAMMA = -10
    ENTROPY_WEIGHT = 0.1
    MHA_HEADS = 4
    DROPOUT = 0.3
    BOTTLENECK_DIM = 256

    # Two-level alignment weight allocation
    LAYER_WEIGHTS = {'sf1': 0.3, 'sf2': 0.7}
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 1. Standard LMMD loss function
class LMMDLoss(nn.Module):
    def __init__(self, num_class):
        super(LMMDLoss, self).__init__()
        self.num_class = num_class

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))

        L2_distance = ((total0 - total1) ** 2).sum(2)
        bandwidth = torch.sum(L2_distance.detach()) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target, s_label, t_probs):
        batch_size = source.size()[0]
        kernels = self.gaussian_kernel(source, target)

        # Labels are cast to long so scatter_ does not fail
        s_sca = torch.zeros(batch_size, self.num_class).to(CFG.DEVICE).scatter_(1, s_label.long().view(-1, 1), 1)

        s_sum = torch.sum(s_sca, dim=0) + 1e-10
        t_sum = torch.sum(t_probs, dim=0) + 1e-10

        s_weight = s_sca / s_sum
        t_weight = t_probs / t_sum

        weight_ss = torch.matmul(s_weight, s_weight.t())
        weight_tt = torch.matmul(t_weight, t_weight.t())
        weight_st = torch.matmul(s_weight, t_weight.t())

        loss = (torch.sum(weight_ss * kernels[:batch_size, :batch_size]) + \
                torch.sum(weight_tt * kernels[batch_size:, batch_size:]) - \
                2 * torch.sum(weight_st * kernels[:batch_size, batch_size:]))
        return loss


# 2. Network architecture
class FinalMHANet(nn.Module):
    # input_dim defaults to 1280, matching the ESM-2 650M output
    def __init__(self, input_dim=1280, num_classes=3, use_residual=True):
        super(FinalMHANet, self).__init__()
        self.use_residual = use_residual
        self.input_proj = nn.Sequential(nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU())
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=CFG.MHA_HEADS, batch_first=True, dropout=0.1)
        self.bottleneck = nn.Sequential(
            nn.Linear(512, CFG.BOTTLENECK_DIM),
            nn.BatchNorm1d(CFG.BOTTLENECK_DIM),
            nn.ReLU(),
            nn.Dropout(CFG.DROPOUT)
        )
        self.classifier = nn.Linear(CFG.BOTTLENECK_DIM, num_classes)

    def forward(self, x):
        proj = self.input_proj(x)
        proj_sq = proj.unsqueeze(1)
        attn_out, _ = self.mha(proj_sq, proj_sq, proj_sq)
        f_attn = attn_out.squeeze(1)
        if self.use_residual:
            f_attn = f_attn + proj
        f2 = self.bottleneck(f_attn)
        out = self.classifier(f2)
        return f_attn, f2, out


def train_one_run(seed, use_lmmd, use_residual, trial_idx, config_name):
    set_seed(seed)

    # Load the feature files produced by 02_extract_esm2_embeddings.py with absolute paths
    s_pt = torch.load(os.path.join(DATA_DIR, 'source_features.pt'))
    t_pt = torch.load(os.path.join(DATA_DIR, 'target_features.pt'))

    # Cast the labels to long
    s_loader = DataLoader(TensorDataset(s_pt['features'], s_pt['labels'].long()), batch_size=CFG.BATCH_SIZE,
                          shuffle=True, drop_last=True)
    t_loader = DataLoader(TensorDataset(t_pt['features'], t_pt['labels'].long()), batch_size=CFG.BATCH_SIZE,
                          shuffle=True, drop_last=True)

    model = FinalMHANet(use_residual=use_residual).to(CFG.DEVICE)
    lmmd_fn = LMMDLoss(num_class=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.EPOCHS)

    # Checkpoints are saved under the GISAID checkpoint directory
    save_name = os.path.join(CKPT_DIR, f"trial_{trial_idx}_{config_name}.pth")
    best_source_f1 = -1.0

    for epoch in range(CFG.EPOCHS):
        model.train()
        p = epoch / CFG.EPOCHS
        lambd = 2 / (1 + np.exp(CFG.LAMBDA_GAMMA * p)) - 1

        len_s = len(s_loader)
        len_t = len(t_loader)

        if len_s > len_t:
            loader_zip = zip(s_loader, itertools.cycle(t_loader))
        else:
            loader_zip = zip(itertools.cycle(s_loader), t_loader)

        for (s_x, s_y), (t_x, _) in loader_zip:
            s_x, s_y, t_x = s_x.to(CFG.DEVICE), s_y.to(CFG.DEVICE), t_x.to(CFG.DEVICE)
            optimizer.zero_grad()
            sf1, sf2, sout = model(s_x)
            tf1, tf2, tout = model(t_x)

            loss = F.cross_entropy(sout, s_y)
            if use_lmmd:
                t_probs = F.softmax(tout, dim=1)

                l_mha = lmmd_fn(sf1, tf1, s_y, t_probs)
                l_bot = lmmd_fn(sf2, tf2, s_y, t_probs)
                lmmd_l = (CFG.LAYER_WEIGHTS['sf1'] * l_mha) + (CFG.LAYER_WEIGHTS['sf2'] * l_bot)

                entropy_loss = -torch.mean(torch.sum(t_probs * torch.log(t_probs + 1e-9), dim=1))
                loss += (CFG.LMMD_WEIGHT * lambd * lmmd_l) + (CFG.ENTROPY_WEIGHT * entropy_loss)

            loss.backward()
            optimizer.step()

        scheduler.step()

        # Model selection stage
        model.eval()
        with torch.no_grad():
            _, _, out_s = model(s_pt['features'].to(CFG.DEVICE))
            preds_s = out_s.max(1)[1].cpu().numpy()
            f1_s = f1_score(s_pt['labels'].numpy(), preds_s, average='macro')

            if f1_s > best_source_f1:
                best_source_f1 = f1_s
                torch.save(model.state_dict(), save_name)

    # Load the best source-domain weights and evaluate the target domain
    model.load_state_dict(torch.load(save_name))
    model.eval()
    with torch.no_grad():
        _, _, out_t = model(t_pt['features'].to(CFG.DEVICE))
        preds_t = out_t.max(1)[1].cpu().numpy()
        final_target_f1 = f1_score(t_pt['labels'].numpy(), preds_t, average='macro')

    print(f"   > [{config_name}] Trial {trial_idx} Target F1: {final_target_f1:.4f}")
    return final_target_f1


# Experiment execution
if __name__ == "__main__":
    print("=" * 60)
    print("Running the LMMD cross-domain fine-tuning ablation study (GISAID dataset)")
    print("=" * 60)

    seeds = [53,554,2026,996,127]

    configs = [
        {"name": "baseline", "lmmd": False, "res": False},
        {"name": "residual_only", "lmmd": False, "res": True},
        {"name": "LMMD_only", "lmmd": True, "res": False},
        {"name": "RPMASANLE", "lmmd": True, "res": True}
    ]

    results = {cfg["name"]: [] for cfg in configs}

    for trial_idx, s in enumerate(seeds):
        print(f"\n- Trial {trial_idx + 1}/{len(seeds)} | Seed: {s}")
        for cfg in configs:
            f1 = train_one_run(
                seed=s,
                use_lmmd=cfg["lmmd"],
                use_residual=cfg["res"],
                trial_idx=trial_idx,
                config_name=cfg["name"]
            )
            results[cfg["name"]].append(f1)

    print("\n" + "=" * 60)
    print("FINAL ABLATION STUDY SUMMARY (Selected by Source) - GISAID")
    print("-" * 60)
    summary_list = []
    for name, scores in results.items():
        mean_val = np.mean(scores)
        std_val = np.std(scores)
        summary_list.append([name, f"{mean_val:.4f} ± {std_val:.4f}"])

    df_res = pd.DataFrame(summary_list, columns=["Config Name", "Macro F1 (Mean ± Std)"])
    print(df_res.to_string(index=False))
    print("=" * 60)