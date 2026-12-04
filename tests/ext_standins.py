"""
Python stand-ins for the compiled extension's functions that the generator calls on the host, for the
fork's no-GPU tests (test_stagger_decode.py, test_page_revert.py and the files built on them), which load
the library's sources with the rest of the package stubbed. Each follows its C++ source; it is not
imported when the extension is installed.
"""

import torch


def count_match_tensor(a, b, n):
    """exllamav3_ext.count_match_tensor: how many leading tokens of b match the first n of a"""
    m = min(n, b.shape[-1])
    eq = (a[0, :m] == b[0, :m]).tolist()
    return eq.index(False) if False in eq else m


def generator_stage_decode(arena, width, seq_block_index, kv_position, rope_offset, batch_ids, seq_ids,
                           page_seq, page_offset):
    """exllamav3_ext.generator_stage_decode (exllamav3_ext/generator/staging.cpp): one step's pinned int32
    arena holds the block index rows [B, width] (zero padded), cache_seqlens [B] and, with rope_offset given,
    positions [B]; with seq_ids given (single-token decode rows) each row's next input token is gathered into
    batch_ids [B, 1] and recorded in the row's current cache page at page_offset"""
    B = len(seq_block_index)
    with_pos = len(rope_offset) > 0
    assert arena.dtype == torch.int32 and arena.is_contiguous(), "staging arena must be contiguous int32"
    assert arena.numel() >= B * width + B * (2 if with_pos else 1), "staging arena too small"
    assert len(kv_position) == B, "kv_position length mismatch"
    assert not with_pos or len(rope_offset) == B, "rope_offset length mismatch"
    bi = arena[:B * width].view(B, width)
    cs = arena[B * width:B * width + B]
    ps = arena[B * width + B:B * width + 2 * B] if with_pos else None
    for b in range(B):
        sbi = seq_block_index[b]
        assert sbi.dtype == torch.int32 and sbi.is_contiguous(), "block index must be contiguous int32"
        n = min(sbi.numel(), width)
        bi[b, :n] = sbi.view(-1)[:n]
        bi[b, n:] = 0
        cs[b] = int(kv_position[b])
        if ps is not None:
            ps[b] = int(kv_position[b]) + int(rope_offset[b])
    if not seq_ids:
        return
    assert batch_ids is not None, "batch_ids required with seq_ids"
    assert len(seq_ids) == B and len(page_seq) == B and len(page_offset) == B, "decode row list length mismatch"
    assert batch_ids.dtype == torch.long and batch_ids.shape[0] >= B, "batch_ids must be int64 with a row per sequence"
    for b in range(B):
        s = seq_ids[b]
        p = page_seq[b]
        assert s.dtype == torch.long and p.dtype == torch.long, "token tensors must be int64"
        assert kv_position[b] < s.shape[-1] and page_offset[b] < p.shape[-1], "token index out of range"
        # (the C++ indexes the first row of each through its data pointer)
        tok = int(s[(0,) * (s.dim() - 1) + (kv_position[b],)])
        batch_ids[(b,) + (0,) * (batch_ids.dim() - 1)] = tok
        p[(0,) * (p.dim() - 1) + (page_offset[b],)] = tok


def cuda_memcpy_async(dst_ptr, src_ptr, nbytes, kind):
    """exllamav3_ext.cuda_memcpy_async: the toy worlds have no device copies of the staging arena"""
    pass
