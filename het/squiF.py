from types import SimpleNamespace

args = SimpleNamespace(
    dataset = 'squirrel-filtered',
    feature_edge_weight = 0.1,
    graph_self_weight = 1.0,
    feature_self_weight = 1.0,
    attn_temp = 0.01,
    act = 'gelu',
    conv_layers = 8,
    mlp_layers = 2,
    hidden_dim = 512,
    dropout = 0.2,
    lr = 3e-5,
    weight_decay = 0.,
    num_steps = 1000,
    explicit_features = False,
    vanilla_fagcn = False,
    device = 'cuda:0',
    seed = 42,
    verbose = False,
    save_dir = 'results',
)

args.name = f'{args.dataset}'

import argparse
from tqdm import tqdm

import torch

## BEGIN: datasets.py
import os
import numpy as np
import torch
from torch.nn import functional as F
import dgl
from dgl import ops
from sklearn.metrics import roc_auc_score


class Dataset:
    def __init__(self, name, add_self_loops: bool, device = 'cpu'):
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

        self.name = name
        self.device = device

        self.graph = graph.to(device)
        self.node_features = node_features.to(device)
        self.labels = labels.to(device)

        self.tr_idx_list = torch.load(f'data/splits/{name}_tr.pt', map_location = self.device, weights_only = True)
        self.va_idx_list = torch.load(f'data/splits/{name}_va.pt', map_location = self.device, weights_only = True)
        self.te_idx_list = torch.load(f'data/splits/{name}_te.pt', map_location = self.device, weights_only = True)
        self.num_data_splits = len(self.tr_idx_list)
        self.cur_data_split = 0

        self.num_node_features = node_features.shape[1]
        self.num_targets = num_targets

        self.loss_fn = F.binary_cross_entropy_with_logits if num_targets == 1 else F.cross_entropy
        self.metric = 'ROC AUC' if num_targets == 1 else 'accuracy'

    @property
    def tr_idx(self):
        return self.tr_idx_list[self.cur_data_split]

    @property
    def va_idx(self):
        return self.va_idx_list[self.cur_data_split]

    @property
    def te_idx(self):
        return self.te_idx_list[self.cur_data_split]

    def next_data_split(self):
        self.cur_data_split = (self.cur_data_split + 1) % self.num_data_splits

    def compute_metrics(self, logits):
        if self.num_targets == 1:
            tr_metric = roc_auc_score(y_true=self.labels[self.tr_idx].cpu().numpy(), y_score=logits[self.tr_idx].cpu().numpy()).item()
            va_metric = roc_auc_score(y_true=self.labels[self.va_idx].cpu().numpy(), y_score=logits[self.va_idx].cpu().numpy()).item()
            te_metric = roc_auc_score(y_true=self.labels[self.te_idx].cpu().numpy(), y_score=logits[self.te_idx].cpu().numpy()).item()
        else:
            preds = logits.argmax(axis = 1)
            tr_metric = (preds[self.tr_idx] == self.labels[self.tr_idx]).float().mean().item()
            va_metric = (preds[self.va_idx] == self.labels[self.va_idx]).float().mean().item()
            te_metric = (preds[self.te_idx] == self.labels[self.te_idx]).float().mean().item()
        return {
            f'tr {self.metric}': tr_metric,
            f'va {self.metric}': va_metric,
            f'te {self.metric}': te_metric,
        }
## END: datasets.py

## BEGIN: modules.py
import torch
from torch import nn
from dgl import ops
from dgl.nn.functional import edge_softmax

class ResidualModuleWrapper(nn.Module):
    def __init__(self, module, dim, **kwargs):
        super().__init__()
        self.module = module(dim=dim, **kwargs)
    def forward(self, graph, x):
        return x + self.module(graph, x)

class FeedForwardModule(nn.Module):
    def __init__(self, dim, dropout, layers, act=F.gelu, **kwargs):
        super().__init__()
        input_dim = int(dim)
        hidden_dim = int(dim)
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

class FAGCNModule(nn.Module):
    def __init__(self, dim, dropout, mlp_layers, **kwargs):
        super().__init__()
        self.dim = dim
        self.input_linear = nn.Linear(in_features=dim, out_features=dim)
        self.attn_linear_u = nn.Linear(in_features=dim, out_features=1)
        self.attn_linear_v = nn.Linear(in_features=dim, out_features=1, bias=False)
        self.attn_act = nn.Tanh()
        self.feed_forward_module = FeedForwardModule(dim=dim, dropout=dropout, layers=mlp_layers)
    def forward(self, graph, x):
        edge_weights = graph.edata['w'][:, None].detach()
        degrees = ops.copy_e_sum(graph, edge_weights)
        edge_denoms = ops.u_mul_v(graph, degrees, degrees).sqrt().detach()
        edge_scores_u = self.attn_linear_u(x)
        edge_scores_v = self.attn_linear_v(x)
        edge_scores = ops.u_add_v(graph, edge_scores_u, edge_scores_v)
        edge_scores = self.attn_act(edge_scores / args.attn_temp)
        edge_scores = edge_scores * edge_weights / edge_denoms
        x = ops.u_mul_e_sum(graph, self.input_linear(x), edge_scores)
        x = self.feed_forward_module(graph, x)
        return x
## END: modules.py

## BEGIN: model.py
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, conv_layers, input_dim, hidden_dim, output_dim, dropout, act, **kwargs):
        super().__init__()
        self.input_linear = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.act = getattr(F, act)
        self.residual_modules = nn.ModuleList()
        for _ in range(conv_layers):
            residual_module = ResidualModuleWrapper(module=FAGCNModule,
                                                    dim=hidden_dim,
                                                    dropout=dropout,
                                                    act=self.act, **kwargs)
            self.residual_modules.append(residual_module)
        self.output_linear = nn.Linear(in_features=hidden_dim, out_features=output_dim)
    def forward(self, graph, x):
        x = self.input_linear(x)
        x = self.dropout(x)
        x = self.act(x)
        for residual_module in self.residual_modules:
            x = residual_module(graph, x)
        x = self.output_linear(x).squeeze(1)
        return x
## END: model.py

def train_step(model, dataset, optimizer, scheduler):
    model.train()
    logits = model(graph=dataset.graph, x=dataset.node_features)
    loss = dataset.loss_fn(input=logits[dataset.tr_idx], target=dataset.labels[dataset.tr_idx])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

@torch.no_grad()
def evaluate(model, dataset):
    model.eval()
    logits = model(graph=dataset.graph, x=dataset.node_features)
    metrics = dataset.compute_metrics(logits)
    return metrics

import os, os.path as osp
from torch import nn
import dgl
from dgl import ops

class FeatNodesDataset(Dataset):
    @torch.no_grad()
    def __init__(self, name, device, feature_edge_weight: float, graph_self_weight: float, feature_self_weight: float, add_self_loops: bool, explicit_features: bool):
        super().__init__(
            name=name,
            add_self_loops=False,
            device=device,
        )
        self.device = torch.device(self.device)
        self.dtype = self.node_features.dtype
        num_nodes, num_features = self.node_features.size()
        self.num_graph_nodes = num_nodes
        self.num_node_features = num_features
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
            torch.ones((num_graph_edges,), dtype = self.dtype, device = self.device),
            torch.full((num_feat_edges,), feature_edge_weight, dtype = self.dtype, device = self.device),
        ]
        if add_self_loops:
            edge_weights += [
                torch.full((num_nodes,), graph_self_weight, dtype = self.dtype, device = self.device),
                torch.full((num_features,), feature_self_weight, dtype = self.dtype, device = self.device),
            ]
        self.graph.edata['w'] = torch.cat(edge_weights, dim = 0)
        features_u, features_j = torch.where(self.node_features != 0.)
        feature_node_features = torch.zeros(num_features, num_features, dtype = self.dtype, device = self.device).scatter_reduce_(
            dim = 0, index = features_j[:, None].expand(-1, num_features), src = self.node_features[features_u],
            reduce = 'mean', include_self = False,
        )
        self.node_features = torch.cat([
            self.node_features if explicit_features else torch.zeros(num_nodes, self.num_node_features, dtype = self.dtype, device = self.device),
            feature_node_features,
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

### BEGIN: utils.py
import torch
import yaml

class Logger:
    def __init__(self, args, metric, num_data_splits):
        self.save_dir = self.get_save_dir(base_dir=args.save_dir, dataset=args.dataset, name=args.name)
        self.verbose = args.verbose
        self.metric = metric
        self.va_metrics = []
        self.te_metrics = []
        self.best_steps = []
        self.num_runs = num_data_splits
        self.num_data_splits = num_data_splits
        self.cur_run = None
        self.cur_data_split = None

        print(f'Results will be saved to {self.save_dir}.')
        with open(os.path.join(self.save_dir, 'args.yaml'), 'w') as file:
            yaml.safe_dump(vars(args), file, sort_keys=False)

    def start_run(self, run, data_split):
        self.cur_run = run
        self.cur_data_split = data_split
        self.va_metrics.append(0)
        self.te_metrics.append(0)
        self.best_steps.append(None)

        if self.num_data_splits == 1:
            print(f'Starting run {run}/{self.num_runs}...')
        else:
            print(f'Starting run {run}/{self.num_runs} (using data split {data_split}/{self.num_data_splits})...')

    def update_metrics(self, metrics, step):
        if metrics[f'va {self.metric}'] > self.va_metrics[-1]:
            self.va_metrics[-1] = metrics[f'va {self.metric}']
            self.te_metrics[-1] = metrics[f'te {self.metric}']
            self.best_steps[-1] = step

        if self.verbose:
            print(f'run: {self.cur_run:02d}, step: {step:03d}, '
                  f'tr {self.metric}: {metrics[f"tr {self.metric}"]:.4f}, '
                  f'va {self.metric}: {metrics[f"va {self.metric}"]:.4f}, '
                  f'te {self.metric}: {metrics[f"te {self.metric}"]:.4f}')

    def finish_run(self):
        self.save_metrics()
        print(f'Finished run {self.cur_run}. '
              f'Best va {self.metric}: {self.va_metrics[-1]:.4f}, '
              f'corresponding te {self.metric}: {self.te_metrics[-1]:.4f} '
              f'(step {self.best_steps[-1]}).\n')

    def save_metrics(self):
        num_runs = len(self.va_metrics)
        va_metric_mean = np.mean(self.va_metrics).item()
        va_metric_std = np.std(self.va_metrics, ddof=1).item() if len(self.va_metrics) > 1 else np.nan
        te_metric_mean = np.mean(self.te_metrics).item()
        te_metric_std = np.std(self.te_metrics, ddof=1).item() if len(self.te_metrics) > 1 else np.nan

        metrics = {
            'num runs': num_runs,
            f'va {self.metric} mean': va_metric_mean,
            f'va {self.metric} std': va_metric_std,
            f'te {self.metric} mean': te_metric_mean,
            f'te {self.metric} std': te_metric_std,
            f'va {self.metric} values': self.va_metrics,
            f'te {self.metric} values': self.te_metrics,
            'best steps': self.best_steps
        }

        with open(os.path.join(self.save_dir, 'metrics.yaml'), 'w') as file:
            yaml.safe_dump(metrics, file, sort_keys=False)

    def print_metrics_summary(self):
        with open(os.path.join(self.save_dir, 'metrics.yaml'), 'r') as file:
            metrics = yaml.safe_load(file)

        print(f'Finished {metrics["num runs"]} runs.')
        print(f'Va {self.metric} mean: {metrics[f"va {self.metric} mean"]:.4f}')
        print(f'Va {self.metric} std: {metrics[f"va {self.metric} std"]:.4f}')
        print(f'Te {self.metric} mean: {metrics[f"te {self.metric} mean"]:.4f}')
        print(f'Te {self.metric} std: {metrics[f"te {self.metric} std"]:.4f}')

    @staticmethod
    def get_save_dir(base_dir, dataset, name):
        idx = 1
        save_dir = os.path.join(base_dir, dataset, f'{name}_{idx:02d}')
        while os.path.exists(save_dir):
            idx += 1
            save_dir = os.path.join(base_dir, dataset, f'{name}_{idx:02d}')

        os.makedirs(save_dir)

        return save_dir


def get_parameter_groups(model):
    no_weight_decay_names = ['bias', 'normalization', 'label_embeddings']

    parameter_groups = [
        {
            'params': [param for name, param in model.named_parameters()
                       if not any(no_weight_decay_name in name for no_weight_decay_name in no_weight_decay_names)]
        },
        {
            'params': [param for name, param in model.named_parameters()
                       if any(no_weight_decay_name in name for no_weight_decay_name in no_weight_decay_names)],
            'weight_decay': 0
        },
    ]

    return parameter_groups


def get_lr_scheduler_with_warmup(optimizer, num_warmup_steps=None, num_steps=None, warmup_proportion=None,
                                 last_step=-1):

    if num_warmup_steps is None and (num_steps is None or warmup_proportion is None):
        raise ValueError('Either num_warmup_steps or num_steps and warmup_proportion should be provided.')

    if num_warmup_steps is None:
        num_warmup_steps = int(num_steps * warmup_proportion)

    def get_lr_multiplier(step):
        if step < num_warmup_steps:
            return (step + 1) / (num_warmup_steps + 1)
        else:
            return 1

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_multiplier, last_epoch=last_step)

    return lr_scheduler
### END: utils.py

torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed + 1)

dataset = FeatNodesDataset(
    name=args.dataset,
    device=args.device,
    feature_edge_weight = args.feature_edge_weight,
    graph_self_weight = args.graph_self_weight,
    feature_self_weight = args.feature_self_weight,
    add_self_loops = not args.vanilla_fagcn,
    explicit_features = args.explicit_features,
)

logger = Logger(args, metric=dataset.metric, num_data_splits=dataset.num_data_splits)

import warnings
warnings.filterwarnings('ignore')

for run in range(1, dataset.num_data_splits + 1):
    if args.vanilla_fagcn:
        model = FAGCN(
            in_dim = dataset.num_node_features,
            out_dim = dataset.num_targets,
            dim = args.hidden_dim,
            dropout = args.dropout,
            conv_layers = args.conv_layers,
            act = args.act,
            n_graph_nodes = dataset.num_graph_nodes,
            self_weights = (args.graph_self_weight, args.feature_self_weight),
        ).to(args.device)
        model.reset_parameters()
    else:
        model = Model(
            conv_layers=args.conv_layers,
            input_dim=dataset.num_node_features,
            hidden_dim=args.hidden_dim,
            output_dim=dataset.num_targets,
            dropout=args.dropout,
            mlp_layers=args.mlp_layers,
            act=args.act,
        ).to(args.device)
    parameter_groups = get_parameter_groups(model)
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_lr_scheduler_with_warmup(optimizer=optimizer, num_warmup_steps=None, num_steps=args.num_steps, warmup_proportion=0.)
    logger.start_run(run=run, data_split=dataset.cur_data_split + 1)
    with tqdm(total=args.num_steps, desc=f'Run {run}', disable=args.verbose) as progress_bar:
        for step in range(1, args.num_steps + 1):
            train_step(model=model, dataset=dataset, optimizer=optimizer, scheduler=scheduler)
            metrics = evaluate(model=model, dataset=dataset)
            logger.update_metrics(metrics=metrics, step=step)
            progress_bar.update()
            progress_bar.set_postfix({metric: f'{value:.2f}' for metric, value in metrics.items()})

    logger.finish_run()
    model.cpu()
    dataset.next_data_split()
