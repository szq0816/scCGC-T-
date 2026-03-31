import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import GraphConvolution
import numpy as np
from torch import optim
from sklearn.cluster import KMeans
from torch.autograd import Variable
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
class scCGC2T(nn.Module):
    def __init__(self, input_feat_dim, hidden_dim1, hidden_dim2, dropout):
        super(scCGC2T, self).__init__()
        self.gc1 = GraphConvolution(input_feat_dim, hidden_dim1, dropout, act=F.relu)
        self.gc2 = GraphConvolution(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.gc3 = GraphConvolution(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.dc = InnerProductDecoder(dropout, act=lambda x: x)


    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        # return self.gc2(hidden1, adj, False), self.gc3(hidden1, adj, False)
        return self.gc2(hidden1, adj), self.gc3(hidden1, adj)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, adj):
        mu, logvar = self.encode(x, adj)
        z = self.reparameterize(mu, logvar)
        return self.dc(z), mu, logvar, z

class Discriminator(nn.Module):
    def __init__(self,hidden_dim1, hidden_dim2,hidden_dim3):
        super(Discriminator, self).__init__()
        self.dis = nn.Sequential(
            nn.Linear(hidden_dim2,hidden_dim3),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim3,hidden_dim1),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim1, 1),
        )
    def forward(self,x):
        torch.manual_seed(1)
        torch.cuda.manual_seed(1)
        z = self.dis(x)
        return z

class InnerProductDecoder(nn.Module):
    """Decoder for using inner product for prediction."""
    def __init__(self, dropout, act=torch.sigmoid):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act


    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.mm(z, z.t()))
        return adj








# CrossViewModel 模型
class CrossViewModel(nn.Module):
    def __init__(self, input_feat_dim, hidden_dim1, hidden_dim2, dropout):
        super(CrossViewModel, self).__init__()
        # 图卷积层
        self.gc1 = GraphConvolution(input_feat_dim, hidden_dim1, dropout, act=F.relu)
        self.gc2 = GraphConvolution(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.gc3 = GraphConvolution(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.dc = InnerProductDecoder(dropout, act=lambda x: x)

    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        # 使用两种不同的图卷积进行编码
        return self.gc2(hidden1, adj), self.gc3(hidden1, adj)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, adj):
        mu, logvar = self.encode(x, adj)
        z = self.reparameterize(mu, logvar)
        return self.dc(z), mu, logvar, z


class GraphConvolution(nn.Module):
    # 用于图卷积层的实现
    def __init__(self, in_features, out_features, dropout, act=None):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.act = act

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, input, adj):
        if isinstance(input, np.ndarray):
            input = torch.tensor(input).float()  # 转换为 Tensor
        support = torch.mm(input, self.weight)
        output = torch.mm(adj, support) + self.bias
        if self.act is not None:
            output = self.act(output)
        return F.dropout(output, self.dropout, training=self.training)


class InnerProductDecoder(nn.Module):
    """Decoder for using inner product for prediction."""
    def __init__(self, dropout, act=torch.sigmoid):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act

    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.mm(z, z.t()))
        return adj


class Discriminator(nn.Module):
    def __init__(self, hidden_dim1, hidden_dim2, hidden_dim3):
        super(Discriminator, self).__init__()
        self.dis = nn.Sequential(
            nn.Linear(hidden_dim2, hidden_dim3),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim3, hidden_dim1),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim1, 1),
        )

    def forward(self, x):
        torch.manual_seed(1)
        torch.cuda.manual_seed(1)
        z = self.dis(x)
        return z



def loss_function(preds, labels, n_nodes, norm, pos_weight, mu, logvar):
    # 计算重构损失
    re_loss = F.binary_cross_entropy_with_logits(preds.view(-1), labels.view(-1), pos_weight=pos_weight)

    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return re_loss + norm * kl_loss


def loss_func(mu, cluster_centers):
    q = torch.mm(mu, cluster_centers.t())
    p = q.detach().softmax(dim=-1)
    loss = F.kl_div(p.log(), q, reduction='batchmean')
    return loss, p, q


def cluster_accuracy(cluster_pred, labels, cluster_num):
    acc = normalized_mutual_info_score(labels, cluster_pred)
    ari = adjusted_rand_score(labels, cluster_pred)
    f1 = f1_score(labels, cluster_pred, average='weighted')
    return acc, ari, f1


def dist_2_label(q):
    cluster_pred_score, cluster_pred = q.max(dim=1)
    return cluster_pred_score, cluster_pred

