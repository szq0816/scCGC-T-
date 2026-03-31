from __future__ import division
from __future__ import print_function
import os
import argparse
import numpy as np
import scipy.sparse as sp
import torch
from torch import optim
import torch.nn.functional as F
from torch.autograd import Variable
from model import PLCSR, Discriminator
from optimizer import loss_function, dis_loss
from utils import mask_gae_edges, preprocess_graph, weights_init, load_ds, load_data
from sklearn.cluster import KMeans
from metric import cluster_accuracy
from optim_weight import WeightEMA
import random
import copy
import warnings

from sklearn.neighbors import kneighbors_graph
from sklearn.decomposition import PCA
import scipy.sparse
from model import CrossViewModel
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import seaborn as sns

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()
# parser.add_argument('--ds', type=str, default='Quake_10x_Bladder', help='Type of dataset.')
parser.add_argument('--sds', type=int, default=0, help='Whether to use small datasets, 0/1.')
parser.add_argument('--lr_dec', type=float, default=0.15, help='Initial learning rate.')
parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
parser.add_argument('--lr_dis', type=float, default=0.001, help='Discriminator learning rate.')
parser.add_argument('--dropout', type=float, default=0., help='Dropout rate (1 - keep probability).')
parser.add_argument('--gpu', type=int, default=0, help='GPU id.')
parser.add_argument('--model', type=str, default='arvga', help="Models used")
parser.add_argument('--arga', type=int, default=1, help='Whether to use arga, 0/1.')
parser.add_argument('--hidden1', type=int, default=512, help='Number of units in hidden layer 1.')
parser.add_argument('--hidden2', type=int, default=256, help='Number of units in hidden layer 2.')
parser.add_argument('--hidden3', type=int, default=512, help='Number of units in hidden layer 3.')
parser.add_argument('--save_ckpt', type=int, default=0, help='Whether to save checkpoint, 0/1.')
parser.add_argument('--use_ckpt', type=int, default=0, help='Whether to use checkpoint, 0/1.')
parser.add_argument('--optimi', type=str, default='SGD', help="Optimizers used, [SGD ADAM]")
parser.add_argument('--e', type=int, default=150, help='Number of epochs to pretrain.')
parser.add_argument('--e1', type=int, default=250, help='Number of epochs.')
parser.add_argument('--epochs', type=int, default=500, help='Number of epochs to train.')

parser.add_argument('--alpha', type=float, default=0.999, help='Rate of updating teacher parameters.')
parser.add_argument('--w_re', type=float, default=0.1, help='Weight of lossre.')
parser.add_argument('--w_pq', type=float, default=2, help='Weight of losspq.')
parser.add_argument('--w_con', type=float, default=2.0, help='Weight of losscon.')
parser.add_argument('--w_pos', type=float, default=1.0, help='Weight of losspos.')
parser.add_argument('--w_nega', type=float, default=0.005, help='Weight of lossnega.')

parser.add_argument('--edp', type=float, default=0.4, help='Edge drop percent.')
parser.add_argument('--fdp', type=float, default=0.5, help='Feature drop percent.')
parser.add_argument('--sta_high', type=float, default=0.95, help='Static high threshold.')
parser.add_argument('--ini_dyn', type=float, default=0.96, help='Initial dynamic threshold.')
parser.add_argument('--tt', type=float, default=0.3, help='Dynamic teacher threshold.')
parser.add_argument('--st', type=float, default=0.5, help='Dynamic student threshold.')
parser.add_argument('--sta_low', type=float, default=0.2, help='Static low threshold.')
parser.add_argument('--replace', type=int, default=1, help='Sampling with replacement, 0/1.')
parser.add_argument('--encoder', type=str, default='c', help="Encoder for selecting nodes, [s, t, c]")
parser.add_argument('--epoch', type=int, default=100, help='Number of training epochs')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--device', type=str, default='cuda', help='the training device')
parser.add_argument('--w_contrastive', type=float, default=1.0, help='Weight of contrastive loss')
parser.add_argument('--w_inst', type=float, default=1.0, help='Weight of instance contrastive loss')
parser.add_argument('--w_clu', type=float, default=1.0, help='Weight of cluster contrastive loss')
parser.add_argument('--topk_ratio', type=float, default=0.1,
                    help='Ratio of Top-K samples to select as pseudo-labeled.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def buildGraphNN(X, neighborK):
    A = kneighbors_graph(X, neighborK, mode='connectivity', metric='cosine', include_self=True)
    return A
def to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    elif isinstance(x, torch.Tensor):
        return x.float().to(device)
    else:
        raise TypeError(f"Unsupported type: {type(x)}")
def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

def init_cluster_centers(model, features, adj, cluster_num, use_gpu=True):
    model.eval()
    with torch.no_grad():
        _, mu, _, _ = model(features, adj)
        hidden_emb = mu.cpu().data
        kmeans = KMeans(n_clusters=cluster_num, random_state=0, n_init=20).fit(hidden_emb)
        centers = torch.from_numpy(kmeans.cluster_centers_).float()
        if use_gpu:
            centers = centers.cuda()
        return Variable(centers, requires_grad=True)

def instance_contrastive_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim_matrix = torch.mm(z1, z2.t()) / temperature
    positives = torch.diag(sim_matrix)
    exp_sim = torch.exp(sim_matrix)
    denominator = exp_sim.sum(dim=1)
    loss = -torch.log(torch.exp(positives) / denominator)
    return loss.mean()

def cluster_contrastive_loss(cluster_centers, temperature=0.5):
    cluster_centers = F.normalize(cluster_centers, dim=1)
    sim_matrix = torch.mm(cluster_centers, cluster_centers.t()) / temperature
    mask = torch.eye(sim_matrix.size(0), device=sim_matrix.device).bool()
    negatives = sim_matrix[~mask].view(sim_matrix.size(0), -1)
    loss = -torch.log(1 - torch.sigmoid(negatives) + 1e-8).mean()
    return loss

def dynamic_threshold(epoch, max_epoch, init_threshold=0.9, final_threshold=0.5):
    if epoch >= max_epoch:
        return final_threshold
    delta = init_threshold - final_threshold
    return init_threshold - (delta * epoch / max_epoch)


def aug_random_edge(input_adj, drop_percent=0.2):
    """
    Randomly drops edges from an undirected graph's adjacency matrix.
    Only considers the upper triangle to avoid double counting symmetric edges.
    """
    if not sp.isspmatrix_csr(input_adj):
        input_adj = sp.csr_matrix(input_adj)

    input_adj = input_adj.tocoo()
    row, col = input_adj.row, input_adj.col

    # Only keep upper triangle (i < j) for undirected edges
    upper_indices = (row < col)
    row_idx = row[upper_indices]
    col_idx = col[upper_indices]

    edge_list = list(zip(row_idx, col_idx))
    edge_num = len(edge_list)

    drop_num = int(edge_num * drop_percent)
    drop_edges = random.sample(edge_list, drop_num)

    # Convert to set for fast lookup
    drop_set = set(drop_edges + [(j, i) for i, j in drop_edges])

    data = []
    rows = []
    cols = []

    for i, j, val in zip(input_adj.row, input_adj.col, input_adj.data):
        if (i, j) not in drop_set:
            rows.append(i)
            cols.append(j)
            data.append(val)

    aug_adj = sp.csr_matrix((data, (rows, cols)), shape=input_adj.shape)
    return aug_adj

def aug_random_fea(input_feature, drop_percent=0.05):
    node_num = input_feature.shape[0]
    mask_num = int(node_num * drop_percent)
    node_idx = [i for i in range(node_num)]
    mask_idx = random.sample(node_idx, mask_num)
    aug_feature = copy.deepcopy(input_feature)
    zeros = torch.zeros_like(torch.tensor(aug_feature[0]))


    # zeros = torch.zeros_like(aug_feature[0])
    for j in mask_idx:
        aug_feature[j] = zeros
    return aug_feature

def loss_func(feat,cluster_centers):
    alpha = 1.0
    if cluster_centers is None:
        raise ValueError("cluster_centers is None, please check the initialization")

    q = 1.0 / (1.0 + torch.sum((feat.unsqueeze(1) - cluster_centers) ** 2, dim=2) / alpha)
    q = q ** (alpha + 1.0) / 2.0
    q = (q.t() / torch.sum(q, dim=1)).t()

    weight = q ** 2 / torch.sum(q, dim=0)
    p = (weight.t() / torch.sum(weight, dim=1)).t()
    p = p.detach()

    log_q = torch.log(q)
    loss = F.kl_div(log_q, p)
    return loss, p, q


def dist_2_label(q_t):
    maxlabel, label = torch.max(q_t, dim=1)
    return maxlabel, label

def init():
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

def contrastive_loss(hidden_emb, hidden_emb_SS, temperature=0.5):
    # 对比学习损失函数
    similarity_matrix = torch.matmul(hidden_emb, hidden_emb_SS.T)
    labels = torch.arange(hidden_emb.size(0)).cuda()

    # 计算正样本对和负样本对
    positive_samples = torch.diag(similarity_matrix)
    negative_samples = similarity_matrix - torch.diag(torch.diag(similarity_matrix))

    # 对比学习损失
    positive_loss = torch.exp(positive_samples / temperature)
    negative_loss = torch.sum(torch.exp(negative_samples / temperature), dim=1)

    loss = -torch.log(positive_loss / negative_loss)
    return loss.mean(), None  # 返回 loss 和一个占位符（None）



def check_nan_inf(tensor, name=""):
    if torch.any(torch.isnan(tensor)):
        print(f"NaN detected in {name}")
    if torch.any(torch.isinf(tensor)):
        print(f"Inf detected in {name}")

def main():
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    # load data
    for args.dataset in ["Romanov"]:
        print("Using {} dataset".format(args.dataset))
        file = open("result_baseline.csv", "a+")
        print(args.dataset, file=file)
        file.close()

        if args.dataset == 'Romanov':
            args.cluster_num = 4
            args.gnnlayers = 1
            args.dims = 500
            args.lr = 1e-5
            args.w_inst = 0.2
            args.w_cluster = 0.2
            args.w_pq = 2

        load_path = "." + args.dataset + "/data.h5"
        x, y, _, _, _ = load(load_path, n_gene=2000)

        features = x
        labels = y
        KNN_adj = buildGraphNN(x, 30)
        adj = sp.csr_matrix(KNN_adj)


    adj_A = adj
    if args.edp != 0:
        adj_A = aug_random_edge(adj, drop_percent=args.edp)
    features_A = features
    if args.fdp != 0:
        features_A = aug_random_fea(features, drop_percent=args.fdp)


    raw_nnz = adj_A.nnz

    adj_A_masked = mask_gae_edges(adj_A)
    masked_nnz = adj_A_masked.nnz
    print(f"edges before mask: {raw_nnz}, after mask: {masked_nnz}")


    adj_O_masked = mask_gae_edges(adj)
    adj_0 = preprocess_graph(adj_O_masked)
    adj_A = preprocess_graph(adj_A_masked)
    cluster_num = labels.max().item() + 1
    n_nodes, feat_dim = features.shape
    adj_label = adj + sp.eye(adj.shape[0])
    adj_label = torch.FloatTensor(adj_label.toarray())
    pos_weight = torch.Tensor([float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()])
    norm = adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2)

    features_A = torch.from_numpy(features_A).float().to(device)
    adj_A = to_tensor(adj_A, device)
    model_S = CrossViewModel(feat_dim, args.hidden1, args.hidden2, args.dropout)  # Cross-View model
    modeldis_S = Discriminator(args.hidden1, args.hidden2, args.hidden3)
    modeldis_S.apply(weights_init)

    modeldis_S = modeldis_S.cuda()
    model_S = model_S.cuda()
    pseudo_labels = torch.full(labels.shape, -1, dtype=torch.long)
    n_pseudo_labels = torch.ones([n_nodes, cluster_num]).cuda()

    # Build optimizer
    optimizer_S = optim.Adam(model_S.parameters(), lr=args.lr)
    optimizer_dis_S = optim.Adam(modeldis_S.parameters(), lr=args.lr_dis, betas=(0.5, 0.9))

    idx_con = []  # 初始化 idx_con
    cluster_centers = None
    optimizer_dec_S = None
    saccs = []
    accs = []
    nums = []

    use_gpu = 1

    if use_gpu == 1:
        pos_weight = pos_weight.cuda()
        adj_O = adj_O.cuda()
        adj_A = adj_A.cuda()
        adj_label = adj_label.cuda()
        pseudo_labels = pseudo_labels.cuda()
        n_pseudo_labels = n_pseudo_labels.cuda()

        # features = features.cuda()
        features = torch.tensor(features).to(device)
        adj_T = torch.tensor(adj_O).to(device)
        adj_T = adj_T.cuda()

    ee = 0
    if args.use_ckpt == 1:
        ee = args.e1
        checkpoint = torch.load('checkpoint_{}.pkl'.format(args.ds))
        model_S.load_state_dict(checkpoint['models_save'])
        modeldis_S.load_state_dict(checkpoint['modelds_save'])
        model_S.eval()
        recovered, mu, logvar, z = model_S(features, adj_O)
        hidden_emb = mu.cpu().data
        kmeans = KMeans(n_clusters=cluster_num, random_state=0, n_init=20).fit(hidden_emb)
        if use_gpu == 1:
            cluster_centers = Variable((torch.from_numpy(kmeans.cluster_centers_).type(torch.FloatTensor)).cuda(),
                                       requires_grad=True)

    loss_instance = torch.tensor(0.0).to(device)
    loss_cluster = torch.tensor(0.0).to(device)
    loss_re = torch.tensor(0.0).to(device)
    losspq = torch.tensor(0.0).to(device)

    for epoch in range(ee, args.epochs + 1):
        print('-' * 30)
        print(epoch)
        model_S.train()
        modeldis_S.train()

        if epoch == args.e and cluster_centers is None:
            print("Initializing cluster_centers without checkpoint...")
            cluster_centers = init_cluster_centers(model_S, features, adj_O, cluster_num)

        # Pretraining
        if epoch < args.e:
            optimizer_S.zero_grad()
            recovered, mu, logvar, z = model_S(features, adj_O)
            hidden_emb = mu
            loss = loss_function(preds=model_S.dc(z), labels=adj_label, n_nodes=n_nodes, norm=norm,
                                 pos_weight=pos_weight, mu=mu, logvar=logvar)
            loss.backward()
            optimizer_S.step()

            hidden_emb = hidden_emb.cpu().data
            kmeans = KMeans(n_clusters=cluster_num, random_state=0, n_init=20).fit(hidden_emb)
            cluster_pred = kmeans.predict(hidden_emb)
            if isinstance(labels, np.ndarray):
                labels_tensor = torch.LongTensor(labels)
            else:
                labels_tensor = labels.cpu()
            acc, nmi, f1, ari = cluster_accuracy(cluster_pred, labels_tensor, cluster_num)
            print('Pretrained model result: {:.2f},{:.2f},{:.2f},{:.2f}'.format(acc * 100, nmi * 100, f1 * 100,
                                                                                ari * 100))

            # Eval
            model_S.eval()
            recovered, mu, logvar, z = model_S(features, adj_O)
            hidden_emb = mu.cpu().data
            embedding = hidden_emb
            kmeans = KMeans(n_clusters=cluster_num, random_state=0, n_init=20).fit(embedding )
            cluster_pred = kmeans.predict(embedding )
            if isinstance(labels, np.ndarray):
                labels = torch.LongTensor(labels)
            labels = labels.cpu().numpy()
            acc, nmi, f1, ari = cluster_accuracy(cluster_pred, labels_tensor, cluster_num)
            print('Eval model result: {:.2f},{:.2f},{:.2f},{:.2f}'.format(acc * 100, nmi * 100, f1 * 100, ari * 100))

            if epoch == args.epoch and args.save_ckpt == 1:
                torch.save({'models_save': model_S.state_dict(),
                            'modelds_save': modeldis_S.state_dict(),
                            },
                           'checkpoint_{}.pkl'.format(args.ds))

        else:
            recovered_SS, mu_SS, logvar_SS, z_SS = model_S(features_A, adj_A)
            recovered, mu, logvar, z = model_S(features, adj_O)

            hidden_emb_SS = mu_SS
            if args.arga == 1:
                modeldis_S.train()
                for j in range(10):
                    z_real_dist = np.random.randn(adj.shape[0], args.hidden2)
                    z_real_dist = torch.FloatTensor(z_real_dist)
                    if use_gpu == 1:
                        z_real_dist = z_real_dist.cuda()
                    d_real = modeldis_S(z_real_dist)
                    d_fake = modeldis_S(hidden_emb_SS)
                    optimizer_dis_S.zero_grad()
                    dis_loss_ = dis_loss(d_real, d_fake)
                    dis_loss_.backward(retain_graph=True)
                    optimizer_dis_S.step()


            if args.arga == 1:
                modeldis_S.train()
                for j in range(10):
                    z_real_dist = np.random.randn(adj.shape[0], args.hidden2)
                    z_real_dist = torch.FloatTensor(z_real_dist)
                    if use_gpu == 1:
                        z_real_dist = z_real_dist.cuda()
                    d_real = modeldis_S(z_real_dist)
                    embedding = embedding.to(device)
                    d_fake = modeldis_S(embedding )
                    optimizer_dis_S.zero_grad()
                    dis_loss_ = dis_loss(d_real, d_fake)
                    dis_loss_.backward(retain_graph=True)
                    optimizer_dis_S.step()

            optimizer_S.zero_grad()
            loss_re = loss_function(preds=model_S.dc(z), labels=adj_label, n_nodes=n_nodes, norm=norm,
                                    pos_weight=pos_weight, mu=mu, logvar=logvar)

            losspq, p, q = loss_func(mu, cluster_centers)
            cluster_pred_score, cluster_pred = dist_2_label(q)
            losspq_SS, p_SS, q_SS = loss_func(mu_SS, cluster_centers)
            cluster_pred_score_SS, cluster_pred_SS = dist_2_label(q_SS)


            if isinstance(cluster_pred, torch.Tensor):
                cluster_pred = cluster_pred.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            pseudo_acc = (cluster_pred == labels).sum() / len(cluster_pred)
            saccs.append(pseudo_acc.item())  # append pseudo-label accuracy
            nums.append(len(cluster_pred))  # append number of pseudo-labels

            acc, nmi, f1, ari = cluster_accuracy(cluster_pred, labels_tensor, cluster_num)
            print('Trained model result: {:.2f},{:.2f},{:.2f},{:.2f}'.format(acc * 100, nmi * 100, f1 * 100, ari * 100))


            if epoch == args.e1 + 1:
                cluster_pred = torch.tensor(cluster_pred).cuda()
                idx_sta = []
                for i in range(n_nodes):
                    if cluster_pred_score[i] > args.sta_high:
                        idx_sta.append(i)
                        pseudo_labels[i] = cluster_pred[i]
                pseudo_selected = pseudo_labels[idx_sta]
                label_selected = labels[idx_sta]

                if torch.is_tensor(pseudo_selected):
                    pseudo_selected = pseudo_selected.cpu().numpy()
                if torch.is_tensor(label_selected):
                    label_selected = label_selected.cpu().numpy()

                sacc_, _, _, _ = cluster_accuracy(pseudo_selected, label_selected, cluster_num)
                idx_con_orig = idx_sta


                thresh = dynamic_threshold(epoch, args.epochs, init_threshold=args.ini_dyn, final_threshold=args.st)



            if epoch > args.e1:
                idx_pos = idx_con_orig + idx_con
                if args.w_pos != 0 and epoch % 10 == 0:
                    if args.replace == 1:
                        idx_con = []
                    for i in range(n_nodes):
                        if i not in idx_con_orig and i not in idx_con:
                            if args.encoder == 's':
                                if cluster_pred_score_SS[i] > thresh:
                                    idx_con.append(i)
                                    pseudo_labels[i] = cluster_pred[i]

                nums.append(len(idx_pos))  # Track the number of selected samples


                with torch.no_grad():
                    loss_pos_monitor, loss_nega_monitor = torch.tensor(0.0).to(device), torch.tensor(0.0).to(device)

                    if len(idx_pos) > 0:

                        loss_pos_monitor = F.nll_loss(torch.log(q[idx_pos]), pseudo_labels[idx_pos])


                    idx_nega = []
                    for i in range(n_nodes):
                        if i not in idx_pos and cluster_pred_score[i] < args.sta_low:
                            idx_nega.append(i)
                    if len(idx_nega) > 0:

                        loss_nega_monitor = torch.mean(
                            -torch.sum(torch.mul(torch.log(1 - q[idx_nega] + 1e-8),
                                                 n_pseudo_labels[idx_nega]), dim=1)
                        )

                print(
                    f"[Epoch {epoch}] loss_pos_monitor = {loss_pos_monitor.item():.4f}, loss_nega_monitor = {loss_nega_monitor.item():.4f}")


                loss_instance = instance_contrastive_loss(mu, mu_SS)
                loss_cluster = cluster_contrastive_loss(cluster_centers)
                # print(
                #     f"[Epoch {epoch}] loss_instance = {loss_instance.item():.4f}, loss_cluster = {loss_cluster.item():.4f}")
                # # 将所有损失合并
            loss += args.w_re * loss_re + args.w_pq * losspq +args.w_inst * loss_instance + args.w_clu * loss_cluster
                # loss += args.w_clu * loss_cluster
            loss.backward()
            optimizer_S.step()

            # 测试
            model_S.eval()
            recovered, mu, logvar, z = model_S(features, adj_O)
            loss, p, q = loss_func(mu, cluster_centers)
            cluster_pred_score, cluster_pred = dist_2_label(q)

            if isinstance(cluster_pred, torch.Tensor):
                cluster_pred = cluster_pred.detach().cpu().numpy()

            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            acc, nmi, f1, ari = cluster_accuracy(cluster_pred, labels_tensor, cluster_num)
            accs.append(float('{:.4f}'.format(acc)))
            print(
                'Eval model result: {:.2f},{:.2f},{:.2f},{:.2f}'.format(acc * 100, nmi * 100, f1 * 100, ari * 100))
            cluster_predict = cluster_pred

    print(args)
    print('Cluster accuracy:', accs)
    print('Pseudo-label accuracy:', saccs)  # Output pseudo-label accuracy
    print('Number of pseudo-labels:', nums)  # Output number of pseudo-labels




if __name__ == '__main__':
    init()
    main()


