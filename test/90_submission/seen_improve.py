"""已见字：按时间模式收缩经验模板并对残差协方差正则化。"""
import torch


@torch.inference_mode()
def responses(k, fit, query, repeats=None, shrink=.004, adapt=0., session_weight=0.):
    sessions, n, width = fit.shape
    mu = fit.mean(1, keepdim=True)
    y = (fit - mu) / (mu + .03).sqrt()
    z = y.reshape(sessions, n, -1, 10).permute(2, 0, 1, 3)
    a = z.mean(1)
    cov = (a.mT @ a - (z.mT @ z).mean(1) / sessions) / ((1 - 1/sessions) * n)
    eig, v = torch.linalg.eigh(cov)
    target = (a @ v).transpose(0, 1).reshape(n, width)
    noise = ((z @ v[:, None]).var(1).mean(1) / sessions).flatten()
    risk = torch.full_like(noise, torch.inf)
    loo = torch.zeros_like(target)
    eye = torch.eye(n, device=k.device)
    for lam in (.1, .5, 2., 8., 32., 128.):
        inv = torch.linalg.inv(k + lam * eye)
        residual = (inv @ target) / inv.diag()[:, None]
        loss = residual.square().mean(0)
        loo = torch.where(loss < risk, target - residual, loo)
        risk = torch.minimum(loss, risk)

    signal = eig.flatten().clamp_min(0)
    gain = signal / (signal + shrink)
    weight = (1 - noise / risk.clamp_min(1e-8)).clamp(0, 1)

    def restore(t):
        return torch.einsum('ndt,dtu->ndu', t.reshape(n, -1, 10), v.mT).flatten(1)

    pred = restore(gain * (loo + weight * (target - loo)))
    if session_weight:
        # 同场偏差只保留在训练中可重复的时间方向，并按字形相似度平滑。
        diff = ((z - a[:, None]) @ v[:, None]).permute(1, 2, 0, 3).reshape(sessions, n, width)
        smooth = torch.linalg.solve(k + 8 * eye, k)
        pred = pred + session_weight * torch.stack([restore(gain * (smooth @ d)) for d in diff])
    r = (y - restore(gain * loo)).flatten(0, 1)
    cov = r.T @ r / len(r)
    # Task2 是单个新会话的重复均值，对训练残差的相关性做更强收缩。
    if repeats is not None:
        # 在同会话、同字内做差，消去可重复的视觉响应。
        r = ((repeats - fit[:, :, None]) / (mu[:, :, None] + .03).sqrt()).flatten(0, 2)
        cov = r.T @ r / (len(r) - sessions*n)
        cov.diagonal().add_(.3)
    else:
        cov.diagonal().add_(.5 if len(query) == 1 else .08)
    mu = query.mean(1, keepdim=True)
    q = (query - mu) / (mu + .03).sqrt()
    if adapt:
        # 只用每场无标签记录的二阶统计量，按训练和查询的试次数差异匹配尺度。
        local = q.mT @ q / q.size(1)
        scale = cov.diag().mean() / local.diagonal(dim1=-2, dim2=-1).mean(-1)
        cov = cov + adapt * scale[:, None, None] * local
    white = q @ torch.linalg.solve(cov, pred.mT)
    if adapt:
        white *= 1 + adapt
    if len(query) == 1:
        return white.cpu().numpy()
    ratio = (pred / (mu + .03).sqrt()).clip(-.8, 2)
    rate = mu * (1 + ratio)
    profile = query @ torch.log1p(ratio).mT - query.sum(2, keepdim=True) * (rate.sum(2) / mu.sum(2)).log()[:, None]
    return (white + profile).cpu().numpy()
