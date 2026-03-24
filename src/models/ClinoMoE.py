import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class ConditionalDomainClassifier(nn.Module):
    def __init__(self, in_dim=256, cond_dim=10, n_domains=3):
        super().__init__()
        self.in_dim = in_dim
        self.cond_dim = cond_dim
        self.norm = nn.LayerNorm(in_dim * cond_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim * cond_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, n_domains),
        )

    def forward(self, x, g, alpha):
        x = ReverseLayerF.apply(x, alpha)
        joint_feature = torch.bmm(g.unsqueeze(2), x.unsqueeze(1))
        joint_feature = joint_feature.view(-1, self.in_dim * self.cond_dim)
        joint_feature = self.norm(joint_feature)
        return self.net(joint_feature)


class Attention_Gated(nn.Module):
    def __init__(self, L=256, D=128, K=3, dropout=0.0):
        super().__init__()
        self.L, self.D, self.K = L, D, K
        self.attention_V = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh(), nn.Dropout(dropout))
        self.attention_U = nn.Sequential(nn.Linear(self.L, self.D), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_weights = nn.Linear(self.D, self.K)

    def forward(self, x, isNorm=True):
        attention_v = self.attention_V(x)
        attention_u = self.attention_U(x)
        attention = self.attention_weights(attention_v * attention_u)
        attention = torch.transpose(attention, 1, 0)
        if isNorm:
            attention = F.softmax(attention, dim=1)
        return attention


class Classifier_1fc(nn.Module):
    def __init__(self, n_channels, out_channels, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_channels, out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.net(x)


class ClinoMoE(nn.Module):
    def __init__(
        self,
        in_dim=1024,
        L=256,
        D=128,
        K=3,
        dropout=0.25,
        num_experts_stage=4,
        num_experts_T=4,
        num_experts_N=3,
        num_experts_M=2,
        n_domains=3,
        top_k=2,
    ):
        super().__init__()
        self.L = L
        self.top_k = top_k
        self.temperature = nn.Parameter(torch.ones(1) * 0.9)
        self.num_experts_stage = num_experts_stage
        self.num_experts_T = num_experts_T
        self.num_experts_N = num_experts_N
        self.num_experts_M = num_experts_M

        self.bias_TNM = np.log(1.0)
        self.bias_val = np.log(7.0)

        self._fc1 = nn.Sequential(nn.Linear(in_dim, L), nn.GELU(), nn.Dropout(dropout))
        self.attention = Attention_Gated(L, D, K, dropout=dropout)

        self.T_router = nn.Linear(L, num_experts_T)
        self.experts_T = nn.ModuleList([Classifier_1fc(L, L, dropout) for _ in range(num_experts_T)])
        self.N_router = nn.Linear(L, num_experts_N)
        self.experts_N = nn.ModuleList([Classifier_1fc(L, L, dropout) for _ in range(num_experts_N)])
        self.M_router = nn.Linear(L, num_experts_M)
        self.experts_M = nn.ModuleList([Classifier_1fc(L, L, dropout) for _ in range(num_experts_M)])

        self.synthesis_layer = nn.Sequential(nn.Linear(L * 3, L), nn.LayerNorm(L), nn.SiLU())
        self.cond_dim = num_experts_stage + num_experts_T + num_experts_N + num_experts_M
        self.domain_classifier = ConditionalDomainClassifier(L, self.cond_dim, n_domains)

        self.stage_router = nn.Linear(L, num_experts_stage)
        self.experts_stage = nn.ModuleList([Classifier_1fc(L, 1, dropout) for _ in range(num_experts_stage)])

    def _get_moe_output(self, input_feat, router, experts, label=None, bias_val=None):
        batch_size = input_feat.size(0)
        logits = router(input_feat)
        if label is not None and bias_val is not None:
            bias_mask = torch.zeros_like(logits)
            bias_mask[torch.arange(batch_size), label.long()] = bias_val
            weights = F.softmax((logits + bias_mask) / self.temperature, dim=-1)
        else:
            weights = F.softmax(logits / self.temperature, dim=-1)
        expert_outputs = torch.stack([expert(input_feat) for expert in experts], dim=1)
        return torch.bmm(weights.unsqueeze(1), expert_outputs).squeeze(1), logits

    def forward(self, feat, stage_label, t_label, n_label, m_label, alpha=1.0, return_atten=False):
        wsi_list = feat["wsi"]
        batch_size = len(wsi_list)
        device = stage_label.device

        aggregated_features = []
        attention_list = []
        for sample_idx in range(batch_size):
            hidden = self._fc1(wsi_list[sample_idx].to(device))
            attention = self.attention(hidden)
            if return_atten:
                attention_list.append(attention)
            aggregated_features.append(torch.mm(attention, hidden).unsqueeze(0))

        aggregated_features = torch.cat(aggregated_features, dim=0)

        out_t, t_logits = self._get_moe_output(aggregated_features[:, 0, :], self.T_router, self.experts_T, t_label, self.bias_TNM)
        out_n, n_logits = self._get_moe_output(aggregated_features[:, 1, :], self.N_router, self.experts_N, n_label, self.bias_TNM)
        out_m, m_logits = self._get_moe_output(aggregated_features[:, 2, :], self.M_router, self.experts_M, m_label, self.bias_TNM)

        f_sync = self.synthesis_layer(torch.cat([out_t, out_n, out_m], dim=1))
        condition = torch.cat(
            [
                F.one_hot(stage_label.long(), num_classes=self.num_experts_stage),
                F.one_hot(t_label.long(), num_classes=self.num_experts_T),
                F.one_hot(n_label.long(), num_classes=self.num_experts_N),
                F.one_hot(m_label.long(), num_classes=self.num_experts_M),
            ],
            dim=1,
        ).float()

        domain_logits = self.domain_classifier(f_sync, condition, alpha)
        stage_logits_raw = self.stage_router(f_sync)
        stage_bias = torch.zeros_like(stage_logits_raw)
        stage_bias[torch.arange(batch_size), stage_label.long()] = self.bias_val

        stage_weights = F.softmax((stage_logits_raw + stage_bias) / self.temperature, dim=-1)
        top_weights, top_indices = torch.topk(stage_weights, k=self.top_k, dim=-1)
        top_weights_norm = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-8)

        all_expert_logits = torch.stack([expert(f_sync) for expert in self.experts_stage], dim=1)
        selected_logits = torch.gather(all_expert_logits, 1, top_indices.unsqueeze(-1).expand(-1, -1, 1))
        logits = torch.sum(selected_logits.squeeze(-1) * top_weights_norm, dim=1, keepdim=True)

        outputs = {
            "logits": logits,
            "risk": torch.exp(logits),
            "t_logits": t_logits,
            "n_logits": n_logits,
            "m_logits": m_logits,
            "stage_logits": stage_logits_raw,
            "domain_logits": domain_logits,
            "gate_weights": stage_weights,
        }
        if return_atten:
            outputs["atten"] = attention_list
            outputs["feature"] = f_sync
        return outputs
