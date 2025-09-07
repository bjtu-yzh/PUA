import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class MarkovB(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim

        self.W_q = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(input_dim, hidden_dim, bias=False)

        self.mask_layer = nn.Linear(hidden_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, X):
        Q = self.W_q(X)  # [N, hidden_dim]
        K = self.W_k(X)  # [N, hidden_dim]
        V = self.W_v(X)  # [N, hidden_dim]

        attn_scores = torch.matmul(Q, K.T) / (self.hidden_dim ** 0.5)  # [N, N]
        attn_weights = F.softmax(attn_scores, dim=-1)

        MB = torch.matmul(attn_weights, V)  # [N, hidden_dim]
        MB_mask = torch.sigmoid(self.mask_layer(MB))  # [N, d]

        C = MB_mask * X
        P = (1 - MB_mask) * X

        return C, P, MB_mask


class AdaptivePseudoFeatureSelector(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.selector = nn.Linear(input_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')  #
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, P):
        selection_weight = torch.sigmoid(self.selector(P))  # [N, d]
        P_adaptive = selection_weight * P

        return P_adaptive, selection_weight

    def consistency_loss(self, P, P_adaptive):
        return F.mse_loss(P, P_adaptive)


class GatedFusion(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )

    def forward(self, C, P):
        concat = torch.cat([C, P], dim=1)  # [N, 2d]
        alpha = self.gate(concat)          # [N, d]
        fused = alpha * C + (1 - alpha) * P
        return fused, alpha


class CausalGAT(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, args, head1, head2, dropout_pct) -> None:
        super(CausalGAT, self).__init__()
        num_conv_layers = args.layers
        self.dropout_pct = dropout_pct
        self.args = args

        self.hid = hid_dim
        self.head = head1
        self.conv_feat = GATConv(in_dim, hid_dim, heads=head1, dropout=dropout_pct)
        self.bns_conv = nn.ModuleList()
        self.convs = nn.ModuleList()
        for i in range(num_conv_layers):
            self.bns_conv.append(nn.BatchNorm1d(hid_dim))
            self.convs.append(GATConv(hid_dim, hid_dim, heads=head1, dropout=dropout_pct))
        self.objects_convs = GATConv(hid_dim * head1, out_dim, heads=head2, concat=False, dropout=dropout_pct)
        self.context_convs = GATConv(hid_dim * head1, out_dim, heads=head2, concat=False, dropout=dropout_pct)
        self.context_objects_convs = GATConv(hid_dim * head1, out_dim, heads=head2, concat=False, dropout=dropout_pct)
        self.markov_blanket = MarkovB(hid_dim * head1, hid_dim * head1)
        self.pseudo_feature_selector = AdaptivePseudoFeatureSelector(hid_dim * head1)
        self.gated_fusion = GatedFusion(hid_dim * head1)
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self, x, edge_index):
        x = x.to(torch.float32)
        x = F.dropout(x, p=self.dropout_pct, training=self.training)
        x = F.elu(self.conv_feat(x, edge_index))
        x = F.dropout(x, self.dropout_pct, training=self.training)
        for i, conv in enumerate(self.convs):
            x = self.bns_conv[i](x)
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, self.dropout_pct, training=self.training)

        xo, xc, _ = self.markov_blanket(x)

        xo_logis = self.objects_readout_layer(xo, edge_index)
        xc_logis = self.context_readout_layer(xc, edge_index)
        xco_logis, xc_adaptive = self.random_readout_layer(xc, xo, edge_index)

        cons_loss = (xc - xc_adaptive) ** 2

        return xo_logis, xc_logis, xco_logis, F.elu(xo), F.elu(xc), cons_loss

    def objects_readout_layer(self, xo, edge_index):

        xo = xo.to(torch.float32)
        xo = self.objects_convs(xo, edge_index)
        xo_logis = F.log_softmax(xo, dim=-1)
        return xo_logis

    def context_readout_layer(self, xc, edge_index):

        xc = xc.to(torch.float32)
        xc = self.context_convs(xc, edge_index)
        xc_logis = F.log_softmax(xc, dim=-1)
        return xc_logis

    def random_readout_layer(self, xc, xo, edge_index):
        xc_mean, _, = self.pseudo_feature_selector(xc)
        x_fused, _ = self.gated_fusion(xo, xc_mean)

        x = x_fused.to(torch.float32)
        x = self.context_objects_convs(x, edge_index)
        x_logis = F.log_softmax(x, dim=-1)
        return x_logis, xc_mean
