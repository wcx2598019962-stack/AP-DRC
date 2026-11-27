"""CRC 训练显存补丁：只调整官方 `encode_with_encoder` 的分块常量。

背景（实测）：`models/CRC.py::encode_with_encoder` 用 `split(512)` 分块编码。
`TorchCausalStateEncoder.forward` 把窗口×节点、窗口×边分别展平成批维，
中间张量形状为 (chunk*E, d, P)。Electricity（V=321, E≈963）在 chunk=512 时
单个隐藏张量即 11.3 GiB，导致 Stage B 峰值超过单卡 23.5 GiB。

本补丁只把分块从 512 降到 128（可用 V6X_CRC_CHUNK 覆盖），逐样本计算完全不变。

实测（Electricity, V=321, topk=5, d_model=512, 512 窗口）：
  官方 chunk=512 → 峰值 19.59 GiB（实跑另有约 4 GiB 常驻 → 23.5 GiB 卡必 OOM）
  chunk=128     → 峰值 4.91 GiB，与官方输出 max|Δ| = 7.45e-09（< 1e-6）
  chunk=64      → 峰值 2.46 GiB，max|Δ| = 3.39e-05（超过判据，故不采用）
因此固定 128，并在 crc.json 里记录该常量与实测偏差。
"""

import os

CHUNK = int(os.environ.get('V6X_CRC_CHUNK', '128'))


def patch(core=None):
    """把 `models.CRC.encode_with_encoder` 换成低显存分块版本（幂等）。"""
    import importlib

    import numpy as np
    import torch

    if core is None:
        core = importlib.import_module('models.CRC')
    if getattr(core, '_v6x_chunk_patch', False):
        return core

    original = core.encode_with_encoder

    def encode_with_encoder(encoder, W, device):
        encoder.eval()
        out = []
        with torch.no_grad():
            for b in torch.from_numpy(np.ascontiguousarray(W)).split(CHUNK):
                out.append(encoder(b.to(device)).cpu().numpy())
                del b
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return np.concatenate(out, axis=0)

    core.encode_with_encoder = encode_with_encoder
    core._v6x_original_encode = original
    core._v6x_chunk_patch = True
    return core
