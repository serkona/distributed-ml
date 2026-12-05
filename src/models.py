import torch
from torch import nn


class LinearText(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.coefficients = nn.EmbeddingBag(features, 1, mode='sum', sparse=False)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.coefficients.weight)

    def forward(self, batch):
        return self.coefficients(batch['indices'], batch['offsets'],
                                 per_sample_weights=batch['values']).squeeze(1) + self.bias


class MeanMLP(nn.Module):
    def __init__(self, vocabulary, embedding_dim=64, hidden_dim=64):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocabulary, embedding_dim, mode='mean', padding_idx=0)
        self.head = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, batch):
        return self.head(self.embedding(batch['tokens'])).squeeze(1)


class TextCNN(nn.Module):
    def __init__(self, vocabulary, embedding_dim=64, channels=32, kernel_sizes=(3, 4, 5)):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, channels, k) for k in kernel_sizes)
        self.head = nn.Linear(channels * len(kernel_sizes), 1)
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, batch):
        encoded = self.embedding(batch['tokens']).transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            activations = torch.relu(convolution(encoded))
            valid = torch.clamp(batch['lengths'] - convolution.kernel_size[0] + 1, min=1)
            mask = torch.arange(activations.shape[-1])[None, :] < valid[:, None]
            activations = activations.masked_fill(~mask[:, None, :], float('-inf'))
            pooled.append(activations.amax(dim=-1))
        return self.head(torch.cat(pooled, dim=1)).squeeze(1)


def make_model(name, metadata, settings):
    architecture = {k: v for k, v in settings.items() if k != 'learning_rate'}
    if name == 'linear':
        return LinearText(metadata['linear_features'])
    if name == 'mean_mlp':
        return MeanMLP(metadata['vocab_size'], **architecture)
    if name == 'text_cnn':
        return TextCNN(metadata['vocab_size'], **architecture)
    raise ValueError(name)
