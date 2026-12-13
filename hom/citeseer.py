from types import SimpleNamespace

args = SimpleNamespace(
    dataset = 'citeseer',
    add_self_loops = False,
    random_splits = (10, 0.6, 0.2),
    edge_weights = (1., 0.01, 0.3, 0.3),
    attn_temp = 1.,
    explicit_features = True,
    model = 'FAGCN',
    act = 'gelu',
    conv_layers = 2,
    hidden_dim = 32,
    hidden_dim_multiplier = 1,
    num_heads = 8,
    normalization = 'None',
    dropout = 0.5,
    lr = 0.01,
    weight_decay = 5e-5,
    num_steps = 500,
    num_warmup_steps = None,
    warmup_proportion = .0,
    num_runs = 10,
    amp = False,
    device = 'cuda:0',
    seed = 0,
    verbose = False,
    save_dir = '.',
)

args.name = f'{args.model}~{args.dataset}'

import argparse
from tqdm import tqdm

import torch
from torch.cuda.amp import autocast, GradScaler

from model import MODULES, Model
from datasets import Dataset
from utils import Logger, get_parameter_groups, get_lr_scheduler_with_warmup

## BEGIN: datasets.py
import os
import numpy as np
import torch
from torch.nn import functional as F
import dgl
from dgl import ops
from sklearn.metrics import roc_auc_score


class Dataset:
    def __init__(self, name, add_self_loops=False, random_splits = False, device='cpu', use_sgc_features=False, use_identity_features=False,
                 use_adjacency_features=False, do_not_use_original_features=False):

        if do_not_use_original_features and not any([use_sgc_features, use_identity_features, use_adjacency_features]):
            raise ValueError('If original node features are not used, at least one of the arguments '
                             'use_sgc_features, use_identity_features, use_adjacency_features should be used.')

        print('Preparing data...')
        fname = f'{name.replace("-", "_")}.npz'
        if os.path.exists(os.path.join('data', fname)):
            data = np.load(os.path.join('data', fname))
            node_features = torch.tensor(data['node_features'])
            labels = torch.tensor(data['node_labels'])
            edges = torch.tensor(data['edges'])
            graph = dgl.graph((edges[:, 0], edges[:, 1]), num_nodes=node_features.shape[0], idtype=torch.int)
        else:
            graph = {
                'cora': dgl.data.CoraGraphDataset,
                'citeseer': dgl.data.CiteseerGraphDataset,
            }[name](reverse_edge = False)[0]
            num_nodes = graph.num_nodes()
            data = graph.ndata
            with torch.no_grad():
                node_features = graph.ndata['feat'].float()
                node_feature_sums = node_features.sum(dim = 1, keepdim = True)
                node_feature_sums[node_feature_sums == 0.] = 1.
                node_features /= node_feature_sums
                labels = graph.ndata['label']

        if 'directed' not in name:
            graph = dgl.to_bidirected(graph)

        if add_self_loops:
            graph = dgl.add_self_loop(graph)

        num_classes = len(labels.unique())
        num_targets = 1 if num_classes == 2 else num_classes
        if num_targets == 1:
            labels = labels.float()

        if random_splits is None:
            train_masks = torch.tensor(data['train_masks'])
            val_masks = torch.tensor(data['val_masks'])
            test_masks = torch.tensor(data['test_masks'])
            train_idx_list = [torch.where(train_mask)[0] for train_mask in train_masks]
            val_idx_list = [torch.where(val_mask)[0] for val_mask in val_masks]
            test_idx_list = [torch.where(test_mask)[0] for test_mask in test_masks]
        else:
            train_idx_list = []
            val_idx_list = []
            test_idx_list = []
            self.random_splits, self.train_ratio, self.val_ratio = random_splits
            for i in range(self.random_splits):
                idx_perm = torch.randperm(num_nodes)
                n_train = int(num_nodes * self.train_ratio)
                n_val = int(num_nodes * self.val_ratio)
                train_idx_list.append(idx_perm[: n_train].detach())
                val_idx_list.append(idx_perm[n_train : n_train + n_val].detach())
                test_idx_list.append(idx_perm[n_train + n_val :].detach())

        node_features = self.augment_node_features(graph=graph,
                                                   node_features=node_features,
                                                   use_sgc_features=use_sgc_features,
                                                   use_identity_features=use_identity_features,
                                                   use_adjacency_features=use_adjacency_features,
                                                   do_not_use_original_features=do_not_use_original_features)

        self.name = name
        self.device = device

        self.graph = graph.to(device)
        self.node_features = node_features.to(device)
        self.labels = labels.to(device)

        self.train_idx_list = [train_idx.to(device) for train_idx in train_idx_list]
        self.val_idx_list = [val_idx.to(device) for val_idx in val_idx_list]
        self.test_idx_list = [test_idx.to(device) for test_idx in test_idx_list]
        self.num_data_splits = len(train_idx_list)
        self.cur_data_split = 0

        self.num_node_features = node_features.shape[1]
        self.num_targets = num_targets

        self.loss_fn = F.binary_cross_entropy_with_logits if num_targets == 1 else F.cross_entropy
        self.metric = 'ROC AUC' if num_targets == 1 else 'accuracy'

    @property
    def train_idx(self):
        return self.train_idx_list[self.cur_data_split]

    @property
    def val_idx(self):
        return self.val_idx_list[self.cur_data_split]

    @property
    def test_idx(self):
        return self.test_idx_list[self.cur_data_split]

    def next_data_split(self):
        self.cur_data_split = (self.cur_data_split + 1) % self.num_data_splits

    def compute_metrics(self, logits, balance_val = True):
        assert self.num_targets != 1
        preds = logits.argmax(axis=1)
        train_metric = (preds[self.train_idx] == self.labels[self.train_idx]).float().mean().item()
        if balance_val:
            val_metric = torch.zeros(self.num_targets, dtype = torch.float, device = self.device).scatter_reduce_(
                dim = 0, index = self.labels[self.val_idx],
                src = (preds[self.val_idx] == self.labels[self.val_idx]).float(),
                reduce = 'mean', include_self = False,
            ).mean().item()
        else:
            val_metric = (preds[self.val_idx] == self.labels[self.val_idx]).float().mean().item()
        test_metric = (preds[self.test_idx] == self.labels[self.test_idx]).float().mean().item()

        metrics = {
            f'train {self.metric}': train_metric,
            f'val {self.metric}': val_metric,
            f'test {self.metric}': test_metric
        }

        return metrics

    @staticmethod
    def augment_node_features(graph, node_features, use_sgc_features, use_identity_features, use_adjacency_features,
                              do_not_use_original_features):

        n = graph.num_nodes()
        original_node_features = node_features

        if do_not_use_original_features:
            node_features = torch.tensor([[] for _ in range(n)])

        if use_sgc_features:
            sgc_features = Dataset.compute_sgc_features(graph, original_node_features)
            node_features = torch.cat([node_features, sgc_features], axis=1)

        if use_identity_features:
            node_features = torch.cat([node_features, torch.eye(n)], axis=1)

        if use_adjacency_features:
            graph_without_self_loops = dgl.remove_self_loop(graph)
            adj_matrix = graph_without_self_loops.adjacency_matrix().to_dense()
            node_features = torch.cat([node_features, adj_matrix], axis=1)

        return node_features

    @staticmethod
    def compute_sgc_features(graph, node_features, num_props=5):
        graph = dgl.remove_self_loop(graph)
        graph = dgl.add_self_loop(graph)

        degrees = graph.out_degrees().float()
        degree_edge_products = ops.u_mul_v(graph, degrees, degrees)
        norm_coefs = 1 / degree_edge_products ** 0.5

        for _ in range(num_props):
            node_features = ops.u_mul_e_sum(graph, node_features, norm_coefs)

        return node_features
## END: datasets.py

## BEGIN: model.py
from torch import nn
import torch.nn.functional as F
from modules import (ResidualModuleWrapper, FeedForwardModule, GCNModule, SAGEModule, GATModule, GATSepModule,
                     TransformerAttentionModule, TransformerAttentionSepModule)


MODULES = {
    'ResNet': [FeedForwardModule],
    'GCN': [GCNModule],
    'SAGE': [SAGEModule],
    'GAT': [GATModule],
    'GAT-sep': [GATSepModule],
    'GT': [TransformerAttentionModule, FeedForwardModule],
    'GT-sep': [TransformerAttentionSepModule, FeedForwardModule]
}


NORMALIZATION = {
    'None': nn.Identity,
    'LayerNorm': nn.LayerNorm,
    'BatchNorm': nn.BatchNorm1d
}
## END: model.py

## BEGIN: modules.py
import torch
from torch import nn
from dgl import ops
from dgl.nn.functional import edge_softmax

class FeedForwardModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, layers, input_dim_multiplier=1, act=F.gelu, **kwargs):
        super().__init__()
        input_dim = int(dim * input_dim_multiplier)
        hidden_dim = int(dim * hidden_dim_multiplier)
        self.layers = layers
        self.act = act
        self.linears = nn.ModuleList([nn.Linear(in_features=input_dim if i == 0 else hidden_dim, out_features=hidden_dim if i < layers - 1 else dim) for i in range(layers)])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, graph, x):
        for i in range(self.layers):
            x = self.linears[i](x)
            x = self.dropout(x)
            if i < self.layers - 1:
                x = self.act(x)
        return x
## END: modules.py

def train_step(model, dataset, optimizer, scheduler, scaler, amp=False):
    model.train()

    with autocast(enabled=amp):
        logits = model(graph=dataset.graph, x=dataset.node_features)
        loss = dataset.loss_fn(input=logits[dataset.train_idx], target=dataset.labels[dataset.train_idx])

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    scheduler.step()


@torch.no_grad()
def evaluate(model, dataset, amp=False):
    model.eval()

    with autocast(enabled=amp):
        logits = model(graph=dataset.graph, x=dataset.node_features)

    metrics = dataset.compute_metrics(logits)

    return metrics

import os, os.path as osp
from torch import nn
import dgl
from dgl import ops
from modules import FeedForwardModule

class FeatNodesDataset(Dataset):
    @torch.no_grad()
    def __init__(self, name, random_splits, device, num_node_features, edge_weights, add_self_loops):
        super().__init__(
            name=name,
            add_self_loops=False,
            random_splits=random_splits,
            device=device,
        )
        self.device = torch.device(self.device)
        self.dtype = self.node_features.dtype
        print(*self.node_features.shape, self.graph.num_edges())
        print('feat max:', self.node_features.max().item())
        print(self.node_features)
        print('feat sums:', self.node_features.sum(dim = 0))
        print(self.num_targets, self.labels.min().item(), self.labels.max().item(), self.labels)
        num_nodes, num_features = self.node_features.size()
        self.num_graph_nodes = num_nodes
        if num_node_features is None:
            self.num_node_features = num_features
        else:
            self.num_node_features = min(num_node_features, num_nodes, num_features)
        num_graph_edges = self.graph.num_edges()
        node_node_u, node_node_v = self.graph.edges(form = 'uv')
        node_feat_0, node_feat_1 = torch.where(self.node_features != 0)
        num_feat_edges = node_feat_0.size(0) * 2
        num_total_nodes = num_nodes + num_features
        self_loops = torch.arange(num_total_nodes, dtype = torch.long, device = self.device)
        edges = (
            torch.cat([node_node_u, node_feat_0, node_feat_1] + ([self_loops] if add_self_loops else []), dim = 0),
            torch.cat([node_node_v, node_feat_1, node_feat_0] + ([self_loops] if add_self_loops else []), dim = 0),
        )
        self.graph = dgl.graph(edges, num_nodes = num_total_nodes, idtype = torch.int)
        edge_weights = [
            torch.full((num_graph_edges,), edge_weights[0], dtype = self.dtype, device = self.device),
            torch.full((num_feat_edges,), edge_weights[1], dtype = self.dtype, device = self.device),
        ]
        if add_self_loops:
            edge_weights += [
                torch.full((num_nodes,), edge_weights[2], dtype = self.dtype, device = self.device),
                torch.full((num_features,), edge_weights[3], dtype = self.dtype, device = self.device),
            ]
        self.graph.edata['w'] = torch.cat(edge_weights, dim = 0)
        print('Computing PCA ...', flush = True)
        if num_features <= self.num_node_features:
            eigvecs = torch.eye(num_features, self.num_node_features, dtype = self.dtype, device = self.device)
            eigvals = torch.ones(1, dtype = self.dtype, device = self.device).expand(self.num_node_features)
        elif num_nodes >= num_features:
            eigvals, eigvecs = torch.linalg.eigh(self.node_features.T @ self.node_features)
        else:
            eigvals, eigvecs = torch.linalg.eigh(self.node_features @ self.node_features.T)
            eigvecs = (self.node_features.T @ eigvecs)[:, -self.num_node_features :] @ torch.diag(1. / eigvals[-self.num_node_features :].sqrt())
        print('Computing PCA ... Done', flush = True)
        print(num_features, self.num_node_features)
        self.node_features = torch.cat([
            torch.zeros(num_nodes, self.num_node_features, dtype = self.dtype, device = self.device) if num_features > self.num_node_features else self.node_features,
            (eigvecs[:, -self.num_node_features :] @ torch.diag(eigvals[-self.num_node_features :].sqrt())),
        ], dim = 0)
        print(self.node_features)

class FAGCN(nn.Module):
    def __init__(self, in_dim, out_dim, dim, dropout, conv_layers, act, n_graph_nodes, self_weights, **kwargs):
        super().__init__()
        self.in_linear = nn.Linear(in_features=in_dim, out_features=dim)
        self.attn_linears_u = nn.ModuleList([nn.Linear(in_features=dim, out_features=1) for i in range(conv_layers)])
        self.attn_linears_v = nn.ModuleList([nn.Linear(in_features=dim, out_features=1, bias=False) for i in range(conv_layers)])
        self.attn_act = nn.Tanh()
        self.out_linear = nn.Linear(in_features=dim, out_features=out_dim)
        self.dropout = nn.Dropout(p = dropout)
        self.act = getattr(F, act)
        self.n_graph_nodes = n_graph_nodes
        self.self_weights = self_weights
    def forward(self, graph, x):
        edge_weights = graph.edata['w'][:, None].detach()
        degrees = ops.copy_e_sum(graph, edge_weights)
        edge_denoms = ops.u_mul_v(graph, degrees, degrees).sqrt().detach().clamp(min = 1e-6, max = None)
        x = self.dropout(x)
        x = self.act(self.in_linear(x))
        x = self.dropout(x)
        raw = torch.cat([self.self_weights[0] * x[: self.n_graph_nodes], self.self_weights[1] * x[self.n_graph_nodes :]], dim = 0)
        for attn_linear_u, attn_linear_v in zip(self.attn_linears_u, self.attn_linears_v):
            edge_scores_u = attn_linear_u(x)
            edge_scores_v = attn_linear_v(x)
            edge_scores = ops.u_add_v(graph, edge_scores_u, edge_scores_v)
            edge_scores = self.attn_act(edge_scores / args.attn_temp)
            edge_scores = edge_scores * edge_weights / edge_denoms
            edge_scores = self.dropout(edge_scores)
            x = raw + ops.u_mul_e_sum(graph, x, edge_scores)
        x = self.out_linear(x)
        return x
    def reset_parameters(self):
        import itertools
        for lin in itertools.chain([self.in_linear, self.out_linear], self.attn_linears_u, self.attn_linears_v):
            nn.init.xavier_normal_(lin.weight, gain=1.414)

torch.manual_seed(args.seed)

dataset = FeatNodesDataset(
    name=args.dataset,
    random_splits = args.random_splits,
    device=args.device,
    num_node_features = None if args.explicit_features else args.hidden_dim,
    edge_weights = args.edge_weights,
    add_self_loops = args.add_self_loops,
)

logger = Logger(args, metric=dataset.metric, num_data_splits=dataset.num_data_splits)

import warnings
warnings.filterwarnings('ignore')

for run in range(1, args.num_runs + 1):
    model = FAGCN(
        in_dim = dataset.num_node_features,
        out_dim = dataset.num_targets,
        dim = args.hidden_dim,
        dropout = args.dropout,
        conv_layers = args.conv_layers,
        act = args.act,
        n_graph_nodes = dataset.num_graph_nodes,
        self_weights = args.edge_weights[2 : 4],
    ).to(args.device)
    model.reset_parameters()

    parameter_groups = get_parameter_groups(model)
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp)
    scheduler = get_lr_scheduler_with_warmup(optimizer=optimizer, num_warmup_steps=args.num_warmup_steps,
                                             num_steps=args.num_steps, warmup_proportion=args.warmup_proportion)

    logger.start_run(run=run, data_split=dataset.cur_data_split + 1)
    with tqdm(total=args.num_steps, desc=f'Run {run}', disable=args.verbose) as progress_bar:
        for step in range(1, args.num_steps + 1):
            train_step(model=model, dataset=dataset, optimizer=optimizer, scheduler=scheduler,
                       scaler=scaler, amp=args.amp)
            metrics = evaluate(model=model, dataset=dataset, amp=args.amp)
            logger.update_metrics(metrics=metrics, step=step)

            progress_bar.update()
            progress_bar.set_postfix({metric: f'{value:.2f}' for metric, value in metrics.items()})

    logger.finish_run()
    model.cpu()
    dataset.next_data_split()
