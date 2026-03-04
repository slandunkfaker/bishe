import json
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn


def _parse_bit_candidates(bit_candidates: str) -> List[int]:
    bits = [int(x.strip()) for x in bit_candidates.split(',') if x.strip()]
    bits = sorted(set(bits))
    if not bits:
        raise ValueError("bit candidates is empty")
    for b in bits:
        if b < 2 or b > 8:
            raise ValueError(f"bit {b} is out of supported range [2, 8]")
    return bits


def _iter_quant_modules(model: nn.Module):
    for name, m in model.named_modules():
        if hasattr(m, 'nbits') and hasattr(m, 'alpha') and m.alpha is not None:
            yield name, m


def _collect_act_samples(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    iters: int = 2,
    max_images: int = 0,
):
    act_cache: Dict[str, List[torch.Tensor]] = {}
    hooks = []

    def _hook_fn(name):
        def fn(_m, _inputs, output):
            if isinstance(output, torch.Tensor):
                act_cache.setdefault(name, []).append(output.detach().cpu())
        return fn

    for name, m in _iter_quant_modules(model):
        if not hasattr(m, 'weight'):
            hooks.append(m.register_forward_hook(_hook_fn(name)))

    model.eval()
    n = 0
    seen_images = 0
    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device, non_blocking=True)
            out = model(images)
            if isinstance(out, tuple):
                out = out[0]
            n += 1
            seen_images += int(images.shape[0])
            if max_images > 0:
                if seen_images >= max_images:
                    break
            elif n >= iters:
                break

    for h in hooks:
        h.remove()

    merged = {}
    for name, lst in act_cache.items():
        if lst:
            merged[name] = torch.cat([t.reshape(-1) for t in lst], dim=0)
    return merged


@torch.no_grad()
def _collect_layernorm_stats(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    min_bit: int,
    iters: int = 2,
    max_images: int = 0,
):
    stats: Dict[str, Dict[str, float]] = {}
    hooks = []

    def _hook_fn(name):
        def fn(_m, _inputs, output):
            if not isinstance(output, torch.Tensor):
                return
            x = output.detach().float().reshape(-1)
            if x.numel() == 0:
                return
            st = stats.setdefault(name, {
                'sum': 0.0,
                'sq_sum': 0.0,
                'numel': 0.0,
                'absmax': 0.0,
                'sensitivity_min_bit': 0.0,
                'batches': 0.0,
            })
            st['sum'] += float(x.sum().item())
            st['sq_sum'] += float((x * x).sum().item())
            st['numel'] += float(x.numel())
            st['absmax'] = max(st['absmax'], float(x.abs().max().item()))
            st['sensitivity_min_bit'] += float(_quantize_mse(x, min_bit, signed=True))
            st['batches'] += 1.0
        return fn

    for name, m in model.named_modules():
        if isinstance(m, nn.LayerNorm):
            hooks.append(m.register_forward_hook(_hook_fn(name)))

    model.eval()
    n = 0
    seen_images = 0
    for images, _ in data_loader:
        images = images.to(device, non_blocking=True)
        _ = model(images)
        n += 1
        seen_images += int(images.shape[0])
        if max_images > 0:
            if seen_images >= max_images:
                break
        elif n >= iters:
            break

    for h in hooks:
        h.remove()

    out = {}
    for name, st in stats.items():
        numel = max(st['numel'], 1.0)
        mean = st['sum'] / numel
        var = max(st['sq_sum'] / numel - mean * mean, 0.0)
        batches = max(st['batches'], 1.0)
        out[name] = {
            'mean': float(mean),
            'std': float(var ** 0.5),
            'absmax': float(st['absmax']),
            'sensitivity_min_bit': float(st['sensitivity_min_bit'] / batches),
            'batches': int(st['batches']),
        }
    return out


def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
    if len(scores) == 0:
        return {}
    vals = torch.tensor(list(scores.values()), dtype=torch.float32)
    min_v, max_v = vals.min().item(), vals.max().item()
    if abs(max_v - min_v) < 1e-12:
        return {k: 0.5 for k in scores.keys()}
    return {k: (v - min_v) / (max_v - min_v + 1e-12) for k, v in scores.items()}


def _quantize_mse(x: torch.Tensor, bit: int, signed: bool = True) -> float:
    x = x.detach()
    if x.numel() == 0:
        return 0.0
    if signed:
        qn = -(2 ** (bit - 1))
        qp = 2 ** (bit - 1) - 1
        scale = x.abs().max() / max(qp, 1)
        if scale <= 1e-12:
            return 0.0
        q = torch.clamp((x / scale).round(), qn, qp)
        x_hat = q * scale
    else:
        qn = 0
        qp = 2 ** bit - 1
        x_min = x.min()
        x_shift = x - x_min
        scale = x_shift.max() / max(qp, 1)
        if scale <= 1e-12:
            return 0.0
        q = torch.clamp((x_shift / scale).round(), qn, qp)
        x_hat = q * scale + x_min
    return (x - x_hat).pow(2).mean().item()


@torch.no_grad()
def _weight_sensitivity(model: nn.Module, min_bit: int) -> Dict[str, float]:
    sens = {}
    for name, m in _iter_quant_modules(model):
        if hasattr(m, 'weight') and isinstance(m.weight, torch.Tensor):
            sens[name] = _quantize_mse(m.weight, min_bit, signed=True)
    return sens


def _activation_sensitivity(model: nn.Module, act_cache: Dict[str, torch.Tensor], min_bit: int):
    sens = {}
    for name, x in act_cache.items():
        signed = True
        try:
            m = dict(model.named_modules())[name]
            if hasattr(m, 'signed'):
                signed = bool(m.signed)
        except Exception:
            pass
        sens[name] = _quantize_mse(x, min_bit, signed=signed)
    return sens


def _sensitivity_table_mse(model: nn.Module, bits: List[int], act_cache: Dict[str, torch.Tensor]):
    table: Dict[str, Dict[int, float]] = {}
    name2module = dict(model.named_modules())
    for name, m in _iter_quant_modules(model):
        table[name] = {}
        if hasattr(m, 'weight') and isinstance(m.weight, torch.Tensor):
            x = m.weight.detach()
            for b in bits:
                table[name][b] = _quantize_mse(x, b, signed=True)
        else:
            x = act_cache.get(name, None)
            signed = True
            if hasattr(m, 'signed'):
                signed = bool(m.signed)
            if x is None:
                for b in bits:
                    table[name][b] = 0.0
            else:
                for b in bits:
                    table[name][b] = _quantize_mse(x, b, signed=signed)

    # normalize each module's sensitivity curve to [0, 1]
    norm_table: Dict[str, Dict[int, float]] = {}
    for name, tb in table.items():
        vals = torch.tensor([tb[b] for b in bits], dtype=torch.float32)
        lo, hi = vals.min().item(), vals.max().item()
        if abs(hi - lo) < 1e-12:
            norm_table[name] = {b: 0.0 for b in bits}
        else:
            norm_table[name] = {b: (tb[b] - lo) / (hi - lo + 1e-12) for b in bits}
    return norm_table


def _collect_eval_batches(
    data_loader: Iterable,
    device: torch.device,
    iters: int = 1,
    max_images: int = 0,
):
    batches = []
    n = 0
    seen_images = 0
    for images, _ in data_loader:
        batches.append(images.to(device, non_blocking=True))
        n += 1
        seen_images += int(images.shape[0])
        if max_images > 0:
            if seen_images >= max_images:
                break
        elif n >= iters:
            break
    return batches


@torch.no_grad()
def _sensitivity_table_loss(
    model: nn.Module,
    bits: List[int],
    data_loader: Iterable,
    device: torch.device,
    calib_iters: int,
    calib_images: int,
):
    modules = list(_iter_quant_modules(model))
    if not modules:
        return {}

    max_b = max(bits)
    saved_bits = {name: m.nbits.detach().clone() for name, m in modules}

    for _, m in modules:
        _set_module_bit(m, max_b)

    eval_batches = _collect_eval_batches(
        data_loader=data_loader,
        device=device,
        iters=max(1, min(2, calib_iters)),
        max_images=max(0, min(calib_images, 256)) if calib_images > 0 else 0,
    )
    if len(eval_batches) == 0:
        for name, m in modules:
            m.nbits.data.copy_(saved_bits[name])
        return {name: {b: 0.0 for b in bits} for name, _ in modules}

    model.eval()
    ref_logits = []
    for images in eval_batches:
        out = model(images)
        if isinstance(out, tuple):
            out = out[0]
        ref_logits.append(out.detach())

    table: Dict[str, Dict[int, float]] = {}
    for name, m in modules:
        table[name] = {}
        for b in bits:
            _set_module_bit(m, b)
            drift = 0.0
            for images, ref in zip(eval_batches, ref_logits):
                out = model(images)
                if isinstance(out, tuple):
                    out = out[0]
                drift += float((out - ref).pow(2).mean().item())
            table[name][b] = drift / max(len(eval_batches), 1)
        _set_module_bit(m, max_b)

    for name, m in modules:
        m.nbits.data.copy_(saved_bits[name])

    norm_table: Dict[str, Dict[int, float]] = {}
    for name, tb in table.items():
        vals = torch.tensor([tb[b] for b in bits], dtype=torch.float32)
        lo, hi = vals.min().item(), vals.max().item()
        if abs(hi - lo) < 1e-12:
            norm_table[name] = {b: 0.0 for b in bits}
        else:
            norm_table[name] = {b: (tb[b] - lo) / (hi - lo + 1e-12) for b in bits}
    return norm_table


def _sensitivity_table(
    model: nn.Module,
    bits: List[int],
    act_cache: Dict[str, torch.Tensor],
    data_loader: Iterable,
    device: torch.device,
    calib_iters: int,
    calib_images: int,
    method: str,
):
    if method == 'loss':
        return _sensitivity_table_loss(
            model=model,
            bits=bits,
            data_loader=data_loader,
            device=device,
            calib_iters=calib_iters,
            calib_images=calib_images,
        )
    return _sensitivity_table_mse(model, bits, act_cache)


@torch.no_grad()
def _measure_bitops_one_batch(model: nn.Module, data_loader: Iterable, device: torch.device) -> float:
    model.eval()
    for images, _ in data_loader:
        images = images.to(device, non_blocking=True)
        out = model(images)
        if isinstance(out, tuple) and len(out) == 2:
            return float(out[1].item() / 1e9)
        break
    return 0.0


def _module_cost_proxy(model: nn.Module) -> Dict[str, float]:
    cost = {}
    for name, m in _iter_quant_modules(model):
        if hasattr(m, 'weight') and isinstance(m.weight, torch.Tensor):
            base = float(m.weight.numel())
        else:
            base = 0.25
        if m.nbits.numel() > 1:
            base = base / float(m.nbits.numel())
        cost[name] = max(base, 1e-8)
    return cost


@torch.no_grad()
def _collect_layernorm_channel_scales(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    act_bit: int,
    clip_sigma: float,
    iters: int,
    max_images: int,
):
    qp = max(2 ** (int(act_bit) - 1) - 1, 1)
    raw_absmax: Dict[str, torch.Tensor] = {}
    hooks = []

    def _hook_fn(name):
        def fn(_m, _inputs, output):
            if not isinstance(output, torch.Tensor) or output.ndim < 2:
                return
            x = output.detach().float().reshape(-1, output.shape[-1]).abs().amax(dim=0).cpu()
            if name in raw_absmax:
                raw_absmax[name] = torch.maximum(raw_absmax[name], x)
            else:
                raw_absmax[name] = x
        return fn

    for name, m in model.named_modules():
        if isinstance(m, nn.LayerNorm):
            hooks.append(m.register_forward_hook(_hook_fn(name)))

    model.eval()
    n = 0
    seen_images = 0
    for images, _ in data_loader:
        images = images.to(device, non_blocking=True)
        _ = model(images)
        n += 1
        seen_images += int(images.shape[0])
        if max_images > 0:
            if seen_images >= max_images:
                break
        elif n >= iters:
            break

    for h in hooks:
        h.remove()

    scale_info = {}
    for name, absmax in raw_absmax.items():
        s = torch.clamp(absmax / float(qp), min=1e-8)
        mu = s.mean()
        std = s.std(unbiased=False)
        lo = torch.clamp(mu - clip_sigma * std, min=1e-8)
        hi = torch.clamp(mu + clip_sigma * std, min=1e-8)
        s_clip = torch.clamp(s, min=lo, max=hi)
        v1 = torch.clamp(s / s_clip, min=1e-6)
        scale_info[name] = {
            's': s,
            's_clip': s_clip,
            'v1': v1,
            'mean_s': float(mu.item()),
            'std_s': float(std.item()),
        }
    return scale_info


def _apply_input_channel_scale(linear_module: nn.Module, v1: torch.Tensor) -> bool:
    if linear_module is None or (not hasattr(linear_module, 'weight')):
        return False
    w = getattr(linear_module, 'weight', None)
    if not isinstance(w, torch.Tensor):
        return False
    if w.ndim < 2 or w.shape[-1] != v1.numel():
        return False
    scale = v1.to(device=w.device, dtype=w.dtype).view(*([1] * (w.ndim - 1)), -1)
    linear_module.weight.data.mul_(scale)
    return True


@torch.no_grad()
def _apply_crl_reparameterization(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    act_bit: int,
    clip_sigma: float,
    iters: int,
    max_images: int,
):
    named_modules = dict(model.named_modules())
    scale_info = _collect_layernorm_channel_scales(
        model=model,
        data_loader=data_loader,
        device=device,
        act_bit=act_bit,
        clip_sigma=clip_sigma,
        iters=iters,
        max_images=max_images,
    )

    adjusted = 0
    crl_stats = {}
    for i, blk in enumerate(getattr(model, 'blocks', [])):
        pairs = [
            (f'blocks.{i}.norm1', [f'blocks.{i}.attn.proj_q', f'blocks.{i}.attn.proj_k', f'blocks.{i}.attn.proj_v']),
            (f'blocks.{i}.norm2', [f'blocks.{i}.mlp.fc1']),
        ]
        for ln_name, targets in pairs:
            info = scale_info.get(ln_name, None)
            ln = named_modules.get(ln_name, None)
            if info is None or ln is None or (not isinstance(ln, nn.LayerNorm)):
                continue
            v1 = info['v1']
            if ln.weight is not None and ln.weight.numel() == v1.numel():
                ln.weight.data.div_(v1.to(device=ln.weight.device, dtype=ln.weight.dtype))
            local_hit = 0
            for tgt_name in targets:
                tgt = named_modules.get(tgt_name, None)
                local_hit += int(_apply_input_channel_scale(tgt, v1))
            if local_hit > 0:
                adjusted += 1
                crl_stats[ln_name] = {
                    'mean_s': info['mean_s'],
                    'std_s': info['std_s'],
                    'mean_v1': float(info['v1'].mean().item()),
                    'max_v1': float(info['v1'].max().item()),
                    'targets_scaled': local_hit,
                }
    return {
        'enabled': True,
        'clip_sigma': float(clip_sigma),
        'act_bit': int(act_bit),
        'layernorm_adjusted': int(adjusted),
        'layernorm_detail': crl_stats,
    }


def _set_module_bit(m: nn.Module, bit: float):
    if m.nbits.numel() == 1:
        m.nbits.data.fill_(float(bit))
    else:
        m.nbits.data.fill_(float(bit))


def _set_head_bit(m: nn.Module, head_idx: int, bit: float):
    m.nbits.data[head_idx] = float(bit)


def _relevance_scores(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    iters: int = 2,
    max_images: int = 0,
    method: str = 'gradxact',
    epsilon: float = 1e-6,
):
    fwd_cache: Dict[str, torch.Tensor] = {}
    scores: Dict[str, float] = {}
    head_scores: Dict[str, torch.Tensor] = {}
    hooks = []

    def _fwd_hook(name):
        def fn(_m, _inputs, output):
            if isinstance(output, torch.Tensor) and output.requires_grad:
                output.retain_grad()
                fwd_cache[name] = output
        return fn

    for name, m in _iter_quant_modules(model):
        hooks.append(m.register_forward_hook(_fwd_hook(name)))

    model.eval()
    n = 0
    seen_images = 0
    for images, _ in data_loader:
        images = images.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        out = model(images)
        if isinstance(out, tuple):
            out = out[0]
        target = out.max(dim=1).values.sum()
        target.backward()

        for name, feat in fwd_cache.items():
            if feat.grad is None:
                continue
            if method == 'lrp_epsilon':
                rel = ((feat.detach() * feat.grad.detach()) / (feat.detach().abs() + epsilon)).abs()
            else:
                rel = (feat.detach() * feat.grad.detach()).abs()
            if rel.ndim == 4:
                cur = rel.mean(dim=(0, 2, 3)).cpu()
                if name not in head_scores:
                    head_scores[name] = cur
                else:
                    head_scores[name] += cur
                scalar = cur.mean().item()
            else:
                scalar = rel.mean().item()
            scores[name] = scores.get(name, 0.0) + scalar

        fwd_cache.clear()
        n += 1
        seen_images += int(images.shape[0])
        if max_images > 0:
            if seen_images >= max_images:
                break
        elif n >= iters:
            break

    for h in hooks:
        h.remove()

    for k in list(scores.keys()):
        scores[k] /= max(n, 1)
    for k in list(head_scores.keys()):
        head_scores[k] /= max(n, 1)
    return scores, head_scores


def _rank_to_bit(score: float, bit_candidates: List[int]) -> int:
    if len(bit_candidates) == 1:
        return bit_candidates[0]
    idx = int(round(score * (len(bit_candidates) - 1)))
    idx = max(0, min(idx, len(bit_candidates) - 1))
    return bit_candidates[idx]


def ptq_lrp_mixed_precision_init(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    output_dir,
    bit_candidates: str = "2,3,4,6,8",
    lrp_weight: float = 0.6,
    calib_iters: int = 2,
    calib_images: int = 0,
    relevance_method: str = 'gradxact',
    relevance_epsilon: float = 1e-6,
    budget_g: float = 0.0,
    sensitivity_weight: float = 0.5,
    min_init_bit: int = 2,
    sensitivity_method: str = 'loss',
    crl_enable: bool = True,
    crl_clip_sigma: float = 2.0,
):
    bits = _parse_bit_candidates(bit_candidates)
    min_bit = max(bits[0], min_init_bit)
    bits = [b for b in bits if b >= min_init_bit]
    if not bits:
        bits = [min_init_bit]

    crl_report = {'enabled': False, 'layernorm_adjusted': 0}
    if crl_enable:
        crl_report = _apply_crl_reparameterization(
            model=model,
            data_loader=data_loader,
            device=device,
            act_bit=min_bit,
            clip_sigma=crl_clip_sigma,
            iters=calib_iters,
            max_images=calib_images,
        )

    w_sens = _weight_sensitivity(model, min_bit)
    act_cache = _collect_act_samples(
        model,
        data_loader,
        device,
        iters=calib_iters,
        max_images=calib_images,
    )
    a_sens = _activation_sensitivity(model, act_cache, min_bit=min_bit)
    sens = {**w_sens}
    for k, v in a_sens.items():
        sens[k] = sens.get(k, 0.0) + v

    rel_scores, rel_head_scores = _relevance_scores(
        model,
        data_loader,
        device,
        iters=calib_iters,
        max_images=calib_images,
        method=relevance_method,
        epsilon=relevance_epsilon,
    )

    layernorm_stats = _collect_layernorm_stats(
        model,
        data_loader,
        device,
        min_bit=min_bit,
        iters=calib_iters,
        max_images=calib_images,
    )

    sens_n = _normalize_scores(sens)
    rel_n = _normalize_scores(rel_scores)

    merged_scores = {}
    all_names = set(sens_n.keys()) | set(rel_n.keys())
    for name in all_names:
        s = sens_n.get(name, 0.5)
        r = rel_n.get(name, 0.5)
        merged_scores[name] = lrp_weight * r + (1.0 - lrp_weight) * s

    sens_table = _sensitivity_table(
        model=model,
        bits=bits,
        act_cache=act_cache,
        data_loader=data_loader,
        device=device,
        calib_iters=calib_iters,
        calib_images=calib_images,
        method=sensitivity_method,
    )
    cost_proxy = _module_cost_proxy(model)

    head_bit_cfg = {}
    module_bit_cfg = {}

    # Step A: initialize with max bits
    max_b, min_b = max(bits), min(bits)
    modules = list(_iter_quant_modules(model))
    decision_items = []

    for name, m in modules:
        if m.nbits.numel() == 1:
            _set_module_bit(m, max_b)
            decision_items.append((name, None))
        else:
            hs = rel_head_scores.get(name, None)
            if hs is not None and hs.numel() == m.nbits.numel():
                hs_n = (hs - hs.min()) / (hs.max() - hs.min() + 1e-12)
            else:
                hs_n = torch.ones(m.nbits.numel()) * merged_scores.get(name, 0.5)
            for i in range(m.nbits.numel()):
                _set_head_bit(m, i, max_b)
                decision_items.append((name, i))

    # Step B: budget-constrained greedy downgrade (approximate IQP)
    measured_max_g = _measure_bitops_one_batch(model, data_loader, device)
    measured_min_g = measured_max_g
    for name, head_idx in decision_items:
        m = dict(modules).get(name)
        if m is None:
            continue
        if head_idx is None:
            _set_module_bit(m, min_b)
        else:
            _set_head_bit(m, head_idx, min_b)
    measured_min_g = _measure_bitops_one_batch(model, data_loader, device)
    for name, head_idx in decision_items:
        m = dict(modules).get(name)
        if m is None:
            continue
        if head_idx is None:
            _set_module_bit(m, max_b)
        else:
            _set_head_bit(m, head_idx, max_b)

    proxy_max = 0.0
    for name, head_idx in decision_items:
        c = cost_proxy[name]
        proxy_max += c * (max_b ** 2)

    target_budget_g = budget_g if budget_g is not None and budget_g > 0 else measured_max_g
    target_budget_g = max(target_budget_g, measured_min_g)
    scale = measured_max_g / max(proxy_max, 1e-8)
    target_proxy = target_budget_g / max(scale, 1e-12)

    current_bits = {(n, h): float(max_b) for (n, h) in decision_items}

    def _importance_for_item(name: str, head_idx):
        if head_idx is None:
            return merged_scores.get(name, 0.5)
        hs = rel_head_scores.get(name, None)
        if hs is None or head_idx >= hs.numel():
            return merged_scores.get(name, 0.5)
        hs_n = (hs - hs.min()) / (hs.max() - hs.min() + 1e-12)
        return float(hs_n[head_idx].item())

    def _item_score(name: str, bit: int, head_idx=None):
        imp = _importance_for_item(name, head_idx)
        sens_pen = sens_table.get(name, {}).get(bit, 0.0)
        return (1.0 - sensitivity_weight) * imp - sensitivity_weight * sens_pen

    def _total_proxy_cost():
        c = 0.0
        for (n, h), b in current_bits.items():
            c += cost_proxy[n] * (int(round(b)) ** 2)
        return c

    # Greedy reduce until hit budget
    for _ in range(100000):
        if _total_proxy_cost() <= target_proxy + 1e-9:
            break
        best_item = None
        best_ratio = None
        for (name, head_idx), b in current_bits.items():
            b_int = int(round(b))
            if b_int <= min_b:
                continue
            lower_candidates = [x for x in bits if x < b_int]
            if not lower_candidates:
                continue
            b2 = max(lower_candidates)
            s1 = _item_score(name, b_int, head_idx)
            s2 = _item_score(name, b2, head_idx)
            d_obj = s1 - s2
            d_cost = cost_proxy[name] * (b_int ** 2 - b2 ** 2)
            ratio = d_obj / max(d_cost, 1e-12)
            if (best_ratio is None) or (ratio < best_ratio):
                best_ratio = ratio
                best_item = (name, head_idx, b2)
        if best_item is None:
            break
        name, head_idx, b2 = best_item
        m = dict(modules)[name] if isinstance(modules, dict) else dict(modules).get(name)
        if m is None:
            m = dict(model.named_modules())[name]
        if head_idx is None:
            _set_module_bit(m, b2)
        else:
            _set_head_bit(m, head_idx, b2)
        current_bits[(name, head_idx)] = float(b2)

    # collect config
    for name, m in modules:
        if m.nbits.numel() == 1:
            b = int(round(float(m.nbits.item())))
            module_bit_cfg[name] = b
        else:
            hb = [int(round(float(x))) for x in m.nbits.detach().cpu().tolist()]
            head_bit_cfg[name] = hb
            module_bit_cfg[name] = float(sum(hb) / len(hb))

    measured_final_g = _measure_bitops_one_batch(model, data_loader, device)

    # Step C: fallback correction with real measured bitops
    if (target_budget_g > 0) and (measured_final_g > target_budget_g + 1e-6):
        item_order = []
        for (name, head_idx), b in current_bits.items():
            imp = _importance_for_item(name, head_idx)
            item_order.append((imp, name, head_idx))
        item_order.sort(key=lambda x: x[0])

        name_to_module = dict(modules)
        for _imp, name, head_idx in item_order:
            if measured_final_g <= target_budget_g + 1e-6:
                break
            cur = int(round(current_bits[(name, head_idx)]))
            if cur <= min_b:
                continue
            lower_candidates = [x for x in bits if x < cur]
            if not lower_candidates:
                continue
            b2 = max(lower_candidates)
            m = name_to_module.get(name, None)
            if m is None:
                continue
            if head_idx is None:
                _set_module_bit(m, b2)
            else:
                _set_head_bit(m, head_idx, b2)
            current_bits[(name, head_idx)] = float(b2)
            measured_final_g = _measure_bitops_one_batch(model, data_loader, device)

    result = {
        'bit_candidates': bits,
        'lrp_weight': lrp_weight,
        'relevance_method': relevance_method,
        'relevance_epsilon': float(relevance_epsilon),
        'sensitivity_method': sensitivity_method,
        'sensitivity_weight': sensitivity_weight,
        'calib_iters': calib_iters,
        'calib_images': int(calib_images),
        'target_budget_g': float(target_budget_g),
        'measured_bitops_g_before': float(measured_max_g),
        'measured_bitops_g_min': float(measured_min_g),
        'measured_bitops_g_after': float(measured_final_g),
        'module_score': merged_scores,
        'module_bit': module_bit_cfg,
        'head_bit': head_bit_cfg,
        'layernorm_stats': layernorm_stats,
        'crl_reparameterization': crl_report,
    }

    if output_dir is not None:
        with (output_dir / 'ptq_lrp_init.json').open('w') as f:
            json.dump(result, f, indent=2)

    return result
