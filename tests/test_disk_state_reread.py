"""
A checkpoint read back from the disk tier while its write is still queued (DiskPageCache.read_state).

The disk tier writes a checkpoint from the stash the recurrent cache holds. When LRU pressure takes that
stash out of RAM before the write is done, its release waits for the write (release_after_write: the
writer thread still reads the buffers). If the conversation comes back first, read_state hands the stash
itself back from the pending write, and the recurrent cache stores it again; upstream (since 1.6.2) left
the deferred release registered, so once the write finished the buffers of a checkpoint held in RAM went
back to the pool, for the next stash to overwrite: a later resume from it read another conversation's
state. The fork withdraws the deferred release when read_state returns the stash; the next eviction
defers it again while the write is still queued, or releases it at once.

No GPU or model is required: upstream's DiskPageCache, writer thread and index included, and the real
RecurrentCache, over the stand-ins of test_tail_checkpoint.
"""

import threading
import types

import pytest
import torch

import test_tail_checkpoint as TC

pytestmark = pytest.mark.nogpu

REC = TC.REC
key = TC.key


class Ckpt:
    """A recurrent state as the cache sees it: a size, and a stash whose tensor comes from the stash
    pool (so a release can be seen), filled with its position"""
    checkpoint_size = TC.CKPT

    def __init__(self, position):
        self.position = position

    def stash(self):
        t = REC.host_pool.take((4,), torch.float32)
        t.fill_(self.position)
        return {"position": self.position, "checkpoint_size": TC.CKPT, "target": {"layer.0": t}}


def _held_write(disk, phash):
    """Make the writer thread stop half way through the checkpoint write of phash, until `go` is set"""
    started, go = threading.Event(), threading.Event()
    write = disk._do_write_state

    def slow(conn, h, *a):
        if h == phash:
            started.set()
            assert go.wait(10)
        return write(conn, h, *a)

    disk._do_write_state = slow
    return started, go


def _evicted_while_written(tmp_path):
    """A cache with room for one checkpoint; a:0 stashed (its page is on disk, so its write is queued at
    once and held there), then pushed out of RAM by b:0 while the writer holds it"""
    disk = TC.open_disk(tmp_path)
    cache = REC.RecurrentCache(types.SimpleNamespace(loaded_tp = False), max_size = TC.CKPT)
    cache.disk_tier = disk
    TC.land(disk, "a", [0])
    started, go = _held_write(disk, key("a", 0))
    cache.put(key("a", 0), Ckpt(256))
    assert started.wait(10)
    stash = cache[key("a", 0)]
    cache.put(key("b", 0), Ckpt(512))                   # b:0's page is not on disk: a candidate only
    assert key("a", 0) not in cache and id(stash) in disk._deferred_release
    assert not TC.pooled(stash["target"]["layer.0"]), "buffers back in the pool while the writer reads them"
    return disk, cache, stash, go


def test_a_checkpoint_read_back_while_its_write_is_queued_keeps_its_buffers(tmp_path):
    disk, cache, stash, go = _evicted_while_written(tmp_path)
    try:
        t = stash["target"]["layer.0"]
        back = cache.get_stashed(key("a", 0))           # the conversation comes back before the write is done
        assert back is stash and cache[key("a", 0)] is stash
        go.set()
        disk.flush()
        disk.drain_deferred_releases()
        assert not TC.pooled(t), "the buffers of a checkpoint held in RAM went back to the pool"
        assert not disk._deferred_release and not disk._deferred_ready
        assert cache[key("a", 0)] is stash and torch.equal(t, torch.full((4,), 256.0))
        # what was written is what the stash held
        on_disk = disk.read_state(key("a", 0))
        assert on_disk is not stash and torch.equal(on_disk["target"]["layer.0"], torch.full((4,), 256.0))
        REC.host_pool.give(on_disk)
        # the write is done: the next eviction releases it at once (and the incoming stash may reuse the
        # buffers right away, so the release is seen where it happens)
        released, release = [], cache._release_now
        cache._release_now = lambda s: (released.append(s), release(s))
        cache.put(key("c", 0), Ckpt(768))
        assert key("a", 0) not in cache and [s is stash for s in released] == [True]
        assert not disk._deferred_release
    finally:
        go.set()
        disk.close()


def test_evicted_again_before_the_write_is_done_the_release_waits_for_it_again(tmp_path):
    disk, cache, stash, go = _evicted_while_written(tmp_path)
    try:
        t = stash["target"]["layer.0"]
        assert cache.get_stashed(key("a", 0)) is stash
        cache.put(key("c", 0), Ckpt(768))               # out of RAM again, the write still held
        assert key("a", 0) not in cache and id(stash) in disk._deferred_release
        assert not TC.pooled(t)
        go.set()
        disk.flush()
        disk.drain_deferred_releases()
        assert TC.pooled(t) and not disk._deferred_release
    finally:
        go.set()
        disk.close()
