"""
SALAD (Sinkhorn Algorithm for Locally Aggregated Descriptors)
adattato per feature map CNN (es. ResNet18 / ResNet50 tagliata a layer3).

Riferimenti da citare nel report:
- Izquierdo & Civera, CVPR 2024 - https://github.com/serizba/salad
- Optimal Transport adattato da OpenGlue (licenza MIT) / MegaLoc (gberton/MegaLoc)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def log_otp_solver(log_a, log_b, M, num_iters=3, reg=1.0):
    """
    Algoritmo di Sinkhorn in forma logaritmica.
    Ribilancia righe (cluster + cestino) e colonne (quadretti dell'immagine)
    per evitare che tutto finisca in un solo cluster.
    """
    M = M / reg
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(num_iters):
        # Nota: niente .squeeze() finale, altrimenti se batch_size == 1 va in crash
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1)
    return M + u.unsqueeze(2) + v.unsqueeze(1)


def get_matching_probs(S, dustbin_score, num_iters=3, reg=1.0):
    """
    Aggiunge il 'cestino' (dustbin) come ultima riga dei punteggi S
    di forma [batch, num_clusters, num_quadretti] e lancia Sinkhorn.
    """
    batch_size, m, n = S.size()
    if n <= m:
        raise ValueError(
            f"SALAD richiede più quadretti spaziali ({n}) che cluster ({m})."
        )

    # Aggiunge 1 riga extra (+1) per il dustbin
    S_aug = torch.empty(batch_size, m + 1, n, dtype=S.dtype, device=S.device)
    S_aug[:, :m, :n] = S
    S_aug[:, m, :] = dustbin_score

    # Quote di riferimento per righe (log_a) e colonne (log_b)
    norm = -torch.tensor(math.log(n + m), dtype=S.dtype, device=S.device)
    log_a = norm.expand(m + 1).clone()
    log_b = norm.expand(n).clone()
    # Il cestino può assorbire la differenza (n - m) tra quadretti e cluster
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_a = log_a.expand(batch_size, -1)
    log_b = log_b.expand(batch_size, -1)

    log_P = log_otp_solver(log_a, log_b, S_aug, num_iters=num_iters, reg=reg)
    return log_P - norm


class SALAD(nn.Module):
    def __init__(
        self,
        num_channels=256,   # 256 per ResNet18, 1024 per ResNet50 (a layer3)
        num_clusters=64,    # m: quanti cluster locali usare (deve essere < 196)
        cluster_dim=32,     # l: quanti numeri descrivono ogni cluster
        token_dim=64,       # g: quanti numeri descrivono il riassunto globale
        mlp_dim=512,        # dimensione nascosta delle piccole reti interne
        dropout=0.3,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        # Lunghezza totale finale: 64*32 + 64 = 2112 numeri
        self.output_dim = num_clusters * cluster_dim + token_dim

        drop_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Ramo 1: elabora il riassunto globale 't' (Opzione A)
        self.token_features = nn.Sequential(
            nn.Linear(num_channels, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, token_dim),
        )

        # Ramo 2: trasforma i 256 canali di ogni quadretto in cluster_dim (32) numeri
        self.cluster_features = nn.Sequential(
            nn.Conv2d(num_channels, mlp_dim, kernel_size=1),
            drop_layer,
            nn.ReLU(),
            nn.Conv2d(mlp_dim, cluster_dim, kernel_size=1),
        )

        # Ramo 3: calcola il punteggio di assegnazione di ogni quadretto ai 64 cluster
        self.score = nn.Sequential(
            nn.Conv2d(num_channels, mlp_dim, kernel_size=1),
            drop_layer,
            nn.ReLU(),
            nn.Conv2d(mlp_dim, num_clusters, kernel_size=1),
        )

        # Valore-soglia del cestino: la rete lo impara da sola durante il training
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # x arriva da ResNet con forma [batch, num_channels, 14, 14]

        # 1. Riassunto globale (GAP -> Linear -> ReLU -> Linear)
        t = F.adaptive_avg_pool2d(x, 1).flatten(1)
        t = self.token_features(t)                       # [batch, token_dim]

        # 2. Appiattisce la griglia 14x14 in una lista di 196 quadretti
        f = self.cluster_features(x).flatten(2)          # [batch, cluster_dim, 196]
        p = self.score(x).flatten(2)                     # [batch, num_clusters, 196]

        # 3. Calcola Sinkhorn in float32 per evitare errori NaN se Colab usa fp16
        with torch.autocast(device_type=p.device.type, enabled=False):
            p = get_matching_probs(p.float(), self.dust_bin.float(), num_iters=3)
            p = torch.exp(p)

        # 4. Scarta l'ultima riga (il cestino) e riporta allo stesso tipo numerico di f
        p = p[:, :-1, :].to(f.dtype)                     # [batch, num_clusters, 196]

        # 5. Somma pesata: ogni cluster raccoglie i quadretti col suo peso
        clusters = (f.unsqueeze(2) * p.unsqueeze(1)).sum(dim=-1)  # [batch, cluster_dim, num_clusters]

        # 6. Normalizza i due pezzi separatamente, poi li incolla e rinormalizza il totale
        t = F.normalize(t, p=2, dim=-1)
        clusters = F.normalize(clusters, p=2, dim=1).flatten(1)
        descriptor = torch.cat([t, clusters], dim=-1)
        return F.normalize(descriptor, p=2, dim=-1)
