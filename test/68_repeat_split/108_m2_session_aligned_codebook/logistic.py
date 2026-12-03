"""实验108 第三级码本：判别式线性 softmax（单一固定 W,b，推理仍是一次点积）。

样本内诊断：16 块全部参与训练与评估。目标是检验「判别式拟合的线性码本」
能否把 m2 剩下的单个跨会话错分试次收回来——它与 LDA 同属线性码本，
只是拟合目标从类内协方差白化改为逐 trial 交叉熵。
"""

import numpy as np


def fit(features, epochs=200, lr=3e-3, batch=1024, seed=0, device="cuda", verbose=True):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    x = np.concatenate(features, axis=0).astype(np.float32)
    n, d = x.shape
    k = features[0].shape[0]
    y = np.tile(np.arange(k, dtype=np.int64), n // k)
    if n % k:
        raise ValueError("features must contain whole blocks")
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    model = nn.Linear(d, k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = (n + batch - 1) // batch
    best = 0.0
    for epoch in range(epochs):
        permutation = torch.randperm(n, device=device)
        for start in range(0, n, batch):
            index = permutation[start:start + batch]
            loss = F.cross_entropy(model(xt[index]), yt[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            accuracy = float((model(xt).argmax(dim=1) == yt).float().mean())
        best = max(best, accuracy)
        if verbose:
            print(f"logistic epoch {epoch + 1}/{epochs} train_acc={accuracy:.6f}", flush=True)
        if accuracy == 1.0:
            break
    with torch.no_grad():
        # nn.Linear 权重为 (n_classes, d)；统一存成 (d, n_classes) 与 LDA/ridge 一致。
        w = model.weight.detach().cpu().numpy().astype(np.float32).T
        b = model.bias.detach().cpu().numpy().astype(np.float32)
    return {"kind": "logistic", "W": w, "bias": b, "train_accuracy": best,
            "epochs_run": epoch + 1, "steps_per_epoch": steps_per_epoch}
