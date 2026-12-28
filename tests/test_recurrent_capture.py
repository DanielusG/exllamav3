"""
The prompt's last-page recurrent checkpoint taken inside the chunk that goes past it
(Generator.recurrent_checkpoint_in_pass, cache/recurrent_capture.py).

No GPU or model is required. Two parts.

The GDN scan's stop (_chunked_scan with split_at): over upstream's reference recurrence in torch,
the state handed over at the split is the final state a pass that ends there returns, its
sub-ranges are that pass's sub-ranges, and the scan goes on to the same output and final state.
The fla kernels and the module's conv window are checked on the cards (tests/modules/recurrent/).

The job and the generator: the real Job, PageTable, RecurrentCache, Generator prompt rounds
(inline, on the prefill thread, in the pipeline) over test_page_revert's stand-in model, two of
whose modules keep a recurrent state per slot (a scan over the token ids and a window of the
last ids, stashed as GDNLayerState stashes) and copy it at a capture's boundary the way the GDN
and PLE layers do. With the switch off the chunk ends at the last page boundary and a pass of
its own reads the tokens after it; with it on the chunk runs whole, and the checkpoint the
record takes is the one the shorter pass leaves: same key, same position, same values, the
format of a regular stash. The conversation's next turn resumes from it.
"""

import importlib.util
import os
import sys
import threading
import time
import types

import pytest
import torch

import test_page_revert as PR
from test_page_revert import _fake_lane   # noqa: F401 (autouse fixture: lanes without CUDA)

pytestmark = pytest.mark.nogpu

GEN, JOB, PT = PR.GEN, PR.JOB, PR.PT
PAGE = PR.PAGE
PKG = JOB.__name__.rsplit(".generator", 1)[0]
REPO = PR.REPO


def _module(name: str):
    """A module of the package under test: imported, or (stubbed package) loaded from its source"""
    full = f"{PKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    if PKG == "exllamav3":
        return importlib.import_module(full)
    for i in range(1, len(name.split("."))):
        parent = f"{PKG}." + ".".join(name.split(".")[:i])
        if parent not in sys.modules:
            m = types.ModuleType(parent)
            m.__path__ = []
            sys.modules[parent] = m
    path = os.path.join(REPO, "exllamav3", *name.split(".")) + ".py"
    spec = importlib.util.spec_from_file_location(full, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[full] = m
    spec.loader.exec_module(m)
    return m


REC = _module("cache.recurrent")
CAP = _module("cache.recurrent_capture")
RUTIL = _module("cache.recurrent_util")
GDR = _module("modules.gated_delta_net_fn.gated_delta_rule")


# --------------------------------------------------------------------------------------------
#   The GDN scan's stop
# --------------------------------------------------------------------------------------------

def reference_fn(q, k, v, g, beta, initial_state = None, output_final_state = False, use_qk_l2norm_in_kernel = True):
    """chunk_gated_delta_rule's signature over upstream's reference recurrence (fp32 inputs, so the
    state stays fp32 between sub-ranges, as the chunk kernels keep it)"""
    o, s = GDR.torch_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state, True, use_qk_l2norm_in_kernel)
    return o, (s if output_final_state else None)


def scan_inputs(T, heads = 2, dk = 8, dv = 8, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((1, T, heads, dk), generator = gen)
    k = torch.randn((1, T, heads, dk), generator = gen)
    v = torch.randn((1, T, heads, dv), generator = gen)
    g = -torch.rand((1, T, heads), generator = gen)
    beta = torch.rand((1, T, heads), generator = gen)
    state = torch.randn((1, heads, dk, dv), generator = gen)
    return q, k, v, g, beta, state


def sliced(inputs, t0, t1):
    q, k, v, g, beta, _ = inputs
    return q[:, t0:t1], k[:, t0:t1], v[:, t0:t1], g[:, t0:t1], beta[:, t0:t1]


@pytest.mark.parametrize("T, sub, split", [(256, 64, 128), (300, 64, 256), (300, 100, 64), (300, 0, 192), (520, 128, 512)])
def test_the_scan_hands_over_the_state_a_pass_ending_there_returns(monkeypatch, T, sub, split):
    monkeypatch.setattr(GDR, "_scan_sub_range", sub)
    inputs = scan_inputs(T)
    state = inputs[-1]

    calls = []
    def fn(q, *a, **k):
        calls.append(q.shape[1])
        return reference_fn(q, *a, **k)

    # A pass of `split` tokens, and one over the rest from its state: today's two passes
    a_out, a_state = GDR._chunked_scan(fn, *sliced(inputs, 0, split), state.clone(), True)
    a_calls = list(calls)
    b_out, b_state = GDR._chunked_scan(fn, *sliced(inputs, split, T), a_state.clone(), True)
    calls.clear()

    handed = []
    out, final = GDR._chunked_scan(fn, *sliced(inputs, 0, T), state.clone(), True,
                                   split_at = split, on_split = lambda s: handed.append(s.clone()))
    assert len(handed) == 1
    assert torch.equal(handed[0], a_state), "the state at the split is not the final state of a pass ending there"
    assert calls[:len(a_calls)] == a_calls, "the sub-ranges before the split are not those of a pass ending there"
    assert torch.equal(out, torch.cat((a_out, b_out), dim = 1))
    assert torch.equal(final, b_state)


@pytest.mark.parametrize("split", [None, 0, 300, 400])
def test_a_split_outside_the_pass_changes_nothing(monkeypatch, split):
    monkeypatch.setattr(GDR, "_scan_sub_range", 128)
    inputs = scan_inputs(300)
    out0, s0 = GDR._chunked_scan(reference_fn, *sliced(inputs, 0, 300), inputs[-1].clone(), True)
    handed = []
    out1, s1 = GDR._chunked_scan(reference_fn, *sliced(inputs, 0, 300), inputs[-1].clone(), True,
                                 split_at = split, on_split = handed.append)
    assert not handed
    assert torch.equal(out0, out1) and torch.equal(s0, s1)


def test_the_scan_ranges_up_to_the_split_are_a_shorter_pass_s():
    assert GDR._scan_ranges(5000, 2048, None) == [(0, 2048), (2048, 4096), (4096, 5000)]
    assert GDR._scan_ranges(5000, 2048, 3840) == [(0, 2048), (2048, 3840), (3840, 5000)]
    assert GDR._scan_ranges(5000, 2048, 4096) == [(0, 2048), (2048, 4096), (4096, 5000)]
    assert GDR._scan_ranges(5000, 2048, 256) == [(0, 256), (256, 2304), (2304, 4352), (4352, 5000)]


# --------------------------------------------------------------------------------------------
#   Stand-in recurrent layers
# --------------------------------------------------------------------------------------------

WIN = 4


def step(scan: torch.Tensor, win: torch.Tensor, t: int):
    """One token through the stand-in layer: a decaying scan over the ids and a window of the last ids"""
    return scan * 0.75 + t, torch.cat((win[1:], torch.tensor([float(t)], dtype = win.dtype)))


def reference_state(ids: list) -> tuple:
    scan, win = torch.zeros(1, dtype = torch.float64), torch.zeros(WIN, dtype = torch.float64)
    for t in ids:
        scan, win = step(scan, win, t)
    return scan, win


class RecLayer:
    """A layer's state per slot, stashed as GDNLayerState stashes (a tuple of host copies)"""

    def __init__(self, slots):
        self.scan = torch.zeros((slots, 1), dtype = torch.float64)
        self.win = torch.zeros((slots, WIN), dtype = torch.float64)

    def clear(self, slot):
        self.scan[slot].zero_()
        self.win[slot].zero_()

    def get_checkpoint_size(self):
        return 8 * (1 + WIN)

    def stash(self, slot, position = 0, parity = 0):
        return (REC.host_copy(self.scan[slot]), REC.host_copy(self.win[slot]))

    def unstash(self, slot, stashed, position = 0, parity = 0):
        self.scan[slot].copy_(stashed[0])
        self.win[slot].copy_(stashed[1])


class RecState:
    """One sequence's state across the cache's layers (GDNState's interface, what the generator uses)"""

    pass_reads_position = False

    def __init__(self, cache, slot, position, stashed = None):
        self.cache = cache
        self.slot = slot
        self.position = position
        self.last_history = 0
        if stashed is None:
            for l in cache.recurrent_layers.values():
                l.clear(slot)
        else:
            assert stashed["position"] == position
            for k, l in cache.recurrent_layers.items():
                l.unstash(slot, stashed[k])
        self.checkpoint_size = sum(l.get_checkpoint_size() for l in cache.recurrent_layers.values())

    def stash(self):
        stashed = {"position": self.position, "checkpoint_size": self.checkpoint_size}
        for k, l in self.cache.recurrent_layers.items():
            stashed[k] = l.stash(self.slot, self.position)
        return stashed

    def free(self):
        self.cache.release_state(self)

    def rewind(self, num_tokens):
        self.position -= num_tokens

    def rollback_capacity(self):
        return 0

    def reset(self):
        self.position = 0

    def post_advance(self):
        pass


REC_MODULES = (1, 3)   # one on each pretend card


class RecKV(PR.KV):
    """test_page_revert's K/V stand-in with the recurrent layers of the stand-in modules"""

    def __init__(self, n_pages, slots = 4):
        super().__init__(n_pages)
        self.recurrent_layers = {(i, 0): RecLayer(slots) for i in REC_MODULES}
        self.free_slots = list(range(slots))

    def get_all_recurrent_layers(self):
        return self.recurrent_layers

    def get_new_state(self):
        return RecState(self, self.free_slots.pop(0), 0)

    def new_from_stashed(self, stashed, position):
        return RecState(self, self.free_slots.pop(0), position, stashed)

    def release_state(self, state):
        self.free_slots.append(state.slot)


class RecModule(PR.Module):
    """Writes its K/V like the other stand-in modules and advances its recurrent state token by token,
    copying it at a capture's boundary the way GatedDeltaNet and PLELayer do"""

    captures_recurrent_state = True

    def __init__(self, model, idx, device, captures = True):
        super().__init__(model, idx, device)
        self.captures = captures

    def forward(self, x, params):
        x = super().forward(x, params)
        rs = params.get("recurrent_states")
        if rs:
            st = rs[0]
            layer = params["cache"].recurrent_layers[(self.idx, 0)]
            ids = params["input_ids"][0].tolist()
            cap = params.get("recurrent_capture") if self.captures else None
            cap_end = None
            if cap is not None and cap.wants_end(1, len(ids)):
                cap, cap_end = None, cap
            elif cap is not None and not cap.wants(1, len(ids)):
                cap = None
            scan, win = layer.scan[st.slot].clone(), layer.win[st.slot].clone()
            for i, t in enumerate(ids):
                if cap is not None and i == cap.offset:
                    cap.take(layer, (scan.clone(), win.clone()))
                scan, win = step(scan, win, t)
            layer.scan[st.slot] = scan
            layer.win[st.slot] = win
            if cap_end is not None:
                cap_end.take(layer, (layer.scan[st.slot].clone(), layer.win[st.slot].clone()))
        return x


class RecModel(PR.Model):

    def __init__(self, captures = True):
        super().__init__()
        self.caps = {"recurrent_states": True}
        for i in REC_MODULES:
            self.modules[i] = RecModule(self, i, f"cuda:{i // 2}", captures = captures or i == REC_MODULES[0])
        self.fwd_modules = [(m, 0, i) for i, m in enumerate(self.modules)]
        self.passes = []

    def get_recurrent_layers(self):
        return [self.modules[i] for i in REC_MODULES]

    def prepare_inputs(self, input_ids, params):
        self.passes.append(input_ids.shape[-1])
        return super().prepare_inputs(input_ids, params)

    def forward(self, input_ids, params):
        x = super().forward(input_ids, params)
        RUTIL.advance_recurrent_states(input_ids, params, self)
        return x

    prefill = forward


def make_generator(capture: bool, n_pages = 12, max_chunk_size = 2048, all_layers_capture = True):
    g = PR.make_generator(n_pages, max_chunk_size)
    g.model = RecModel(captures = all_layers_capture)
    g.cache = RecKV(n_pages)
    g.draft_cache = PR.KV(n_pages)
    g.pagetable = PT.PageTable(g, g.cache)
    g.max_total_tokens = g.cache.max_num_tokens
    g.recurrent_cache = REC.RecurrentCache(g.model, 1 << 30)
    g.recurrent_cache.pagetable = g.pagetable
    g.target_recurrent = True
    g.draft_recurrent = False
    g.recurrent_checkpoint_interval = 4096
    g.recurrent_checkpoint_interval_pp = 32768
    g.tail_checkpoint_interval = 0
    g.tail_stats = {"stashes": 0, "replaced": 0, "t_stash": 0.0,
                    "disk_withdrawn": 0, "disk_dropped": 0, "disk_left": 0}
    g.recurrent_checkpoint_in_pass = capture
    g.recurrent_capture_stats = {"captured": 0, "incomplete": 0, "at_end": 0}
    g._capture_warned = False
    return g


@pytest.fixture
def generators():
    made = []

    def make(*a, **k):
        g = make_generator(*a, **k)
        made.append(g)
        return g

    yield make
    for g in made:
        g.close()


# --------------------------------------------------------------------------------------------
#   Conversations
# --------------------------------------------------------------------------------------------

PROMPT = [100 + (i * 7) % 900 for i in range(3 * PAGE + 100)]   # three complete pages and a tail of 100
WHERE = ["inline", "thread", "pipeline"]


def ingest(g, ids) -> object:
    job = PR.make_job(g, ids)
    PR.ingest(g, job)
    return job


def checkpoint(g, job, pos):
    """The checkpoint stashed for the page that ends at pos, and its key"""
    seq = job.sequences[0]
    key = seq.allocated_pages[pos // PAGE - 1].phash
    return key, g.recurrent_cache.get(key)


def assert_holds(stashed, ids):
    """A stash (PairedState format) holds, for every stand-in layer, the state after these ids"""
    scan, win = reference_state(ids)
    target = stashed["target"]
    for k in ((i, 0) for i in REC_MODULES):
        s, w = target[k]
        assert torch.equal(s, scan) and torch.equal(w, win), f"layer {k}: not the state after {len(ids)} tokens"


def structure(obj):
    if isinstance(obj, torch.Tensor):
        return ("tensor", tuple(obj.shape), obj.dtype)
    if isinstance(obj, tuple):
        return ("tuple", tuple(structure(o) for o in obj))
    if isinstance(obj, dict):
        return ("dict", tuple((k, structure(v)) for k, v in obj.items()))
    return obj


def test_switched_off_the_chunk_ends_at_the_last_page_boundary(generators):
    g = generators(capture = False)
    job = ingest(g, PROMPT)
    lpb = (len(PROMPT) - 1) // PAGE * PAGE
    assert g.model.passes == [lpb, len(PROMPT) - 1 - lpb]
    key, stashed = checkpoint(g, job, lpb)
    assert stashed["position"] == lpb
    assert_holds(stashed, PROMPT[:lpb])
    assert g.recurrent_capture_stats == {"captured": 0, "incomplete": 0, "at_end": 0}


@pytest.mark.parametrize("where", WHERE)
def test_switched_on_one_pass_and_the_checkpoint_of_the_shorter_pass(generators, where):
    ref = generators(capture = False)
    PR.switch(ref, where)
    ref_job = ingest(ref, PROMPT)
    lpb = (len(PROMPT) - 1) // PAGE * PAGE
    ref_key, ref_stash = checkpoint(ref, ref_job, lpb)

    g = generators(capture = True)
    PR.switch(g, where)
    job = ingest(g, PROMPT)
    assert g.model.passes == [len(PROMPT) - 1], "the chunk was cut at the last page boundary"
    key, stashed = checkpoint(g, job, lpb)
    assert key == ref_key and stashed is not None
    assert stashed["position"] == lpb and stashed["checkpoint_size"] == ref_stash["checkpoint_size"]
    assert structure(stashed) == structure(ref_stash), "not the format of a regular stash"
    assert_holds(stashed, PROMPT[:lpb])
    for k in ref_stash["target"]:
        if k in ("position", "checkpoint_size"):
            assert stashed["target"][k] == ref_stash["target"][k]
            continue
        assert all(torch.equal(a, b) for a, b in zip(stashed["target"][k], ref_stash["target"][k]))
    assert g.recurrent_capture_stats == {"captured": 1, "incomplete": 0, "at_end": 0}
    assert job.last_recurrent_checkpoint_pos == lpb
    # The live state goes on past the boundary: after the whole prompt but its last token
    layer = g.cache.recurrent_layers[(REC_MODULES[0], 0)]
    scan, win = reference_state(PROMPT[:-1])
    assert torch.equal(layer.scan[job.recurrent_state.target.slot], scan)
    assert job.recurrent_state.position == len(PROMPT) - 1


@pytest.mark.parametrize("capture", [False, True])
def test_the_next_turn_resumes_from_the_last_page_checkpoint(generators, capture):
    g = generators(capture = capture)
    job = ingest(g, PROMPT)
    g.cancel(job)
    lpb = (len(PROMPT) - 1) // PAGE * PAGE
    g.model.passes.clear()
    nxt = PROMPT + [7] * 300
    job2 = ingest(g, nxt)
    assert job2.cached_pages == lpb // PAGE
    # The ingestion starts at the checkpoint, from its state
    assert sum(g.model.passes) == len(nxt) - 1 - lpb
    layer = g.cache.recurrent_layers[(REC_MODULES[1], 0)]
    scan, win = reference_state(nxt[:-1])
    assert torch.equal(layer.scan[job2.recurrent_state.target.slot], scan)
    assert torch.equal(layer.win[job2.recurrent_state.target.slot], win)


def test_a_chunk_that_ends_at_the_boundary_needs_no_capture(generators):
    g = generators(capture = True)
    ids = PROMPT[:3 * PAGE + 1]      # the last page boundary is where the chunk ends
    job = ingest(g, ids)
    assert g.model.passes == [3 * PAGE]
    _, stashed = checkpoint(g, job, 3 * PAGE)
    assert_holds(stashed, ids[:3 * PAGE])
    assert g.recurrent_capture_stats == {"captured": 0, "incomplete": 0, "at_end": 0}


def test_the_boundary_in_a_later_chunk(generators):
    g = generators(capture = True, max_chunk_size = 2 * PAGE)
    job = ingest(g, PROMPT)
    lpb = (len(PROMPT) - 1) // PAGE * PAGE
    assert g.model.passes == [2 * PAGE, len(PROMPT) - 1 - 2 * PAGE]
    _, stashed = checkpoint(g, job, lpb)
    assert_holds(stashed, PROMPT[:lpb])
    assert g.recurrent_capture_stats["captured"] == 1


def test_a_capture_a_layer_is_missing_from_takes_no_checkpoint(generators, capsys):
    g = generators(capture = True, all_layers_capture = False)
    job = ingest(g, PROMPT)
    lpb = (len(PROMPT) - 1) // PAGE * PAGE
    assert g.model.passes == [len(PROMPT) - 1]
    _, stashed = checkpoint(g, job, lpb)
    assert stashed is None
    assert g.recurrent_capture_stats == {"captured": 0, "incomplete": 1, "at_end": 0}
    assert "lacks a recurrent layer" in capsys.readouterr().out
    # The next turn finds no checkpoint there and ingests from the start
    g.cancel(job)
    job2 = ingest(g, PROMPT + [7] * 10)
    assert job2.cached_pages == 0


# A prompt of five chunks of two pages: interval checkpoints where the second and the fourth chunk end
# (the prompt-prefill interval at 1024, the regular one at 2048 in the last two chunks), and the last page
# boundary inside the last chunk
LONG = [100 + (i * 13) % 900 for i in range(9 * PAGE + 96)]
LONG_CHECKPOINTS = (4 * PAGE, 8 * PAGE)


def interval_generator(generators, capture, where):
    g = generators(capture = capture, n_pages = 16, max_chunk_size = 2 * PAGE)
    g.recurrent_checkpoint_interval = 4 * PAGE
    g.recurrent_checkpoint_interval_pp = 4 * PAGE
    PR.switch(g, where)
    return g


def test_in_the_pipeline_the_next_chunk_is_planned_across_an_interval_checkpoint(generators):
    ref = interval_generator(generators, False, "pipeline")
    ref_job = ingest(ref, LONG)
    g = interval_generator(generators, True, "pipeline")
    job = ingest(g, LONG)

    # The same chunks but the last one, which the capture of the last page leaves whole
    lpb = (len(LONG) - 1) // PAGE * PAGE
    assert ref.model.passes == [2 * PAGE] * 4 + [lpb - 8 * PAGE, len(LONG) - 1 - lpb]
    assert g.model.passes == [2 * PAGE] * 4 + [len(LONG) - 1 - 8 * PAGE]
    # Without the copies the chunks after a checkpoint wait for its record; with them every chunk but the
    # first is planned while the one before it is under way
    assert ref.side_stats["ahead"] == 2
    assert g.side_stats["ahead"] == 4
    assert g.recurrent_capture_stats == {"captured": 3, "incomplete": 0, "at_end": 2}

    # The interval checkpoints are the regular ones, bit for bit, though the next chunk's passes were
    # issued before they were recorded
    for pos in LONG_CHECKPOINTS + (lpb,):
        ref_key, ref_stash = checkpoint(ref, ref_job, pos)
        key, stashed = checkpoint(g, job, pos)
        assert key == ref_key and stashed is not None, pos
        assert stashed["position"] == pos and structure(stashed) == structure(ref_stash)
        assert_holds(stashed, LONG[:pos])
        for k in ((i, 0) for i in REC_MODULES):
            assert all(torch.equal(a, b) for a, b in zip(stashed["target"][k], ref_stash["target"][k])), (pos, k)
    assert job.last_recurrent_checkpoint_pos == lpb


@pytest.mark.parametrize("where", ["inline", "thread"])
def test_without_the_pipeline_a_checkpoint_at_a_chunk_s_end_is_the_regular_one(generators, where):
    g = interval_generator(generators, True, where)
    job = ingest(g, LONG)
    assert g.recurrent_capture_stats == {"captured": 1, "incomplete": 0, "at_end": 0}
    for pos in LONG_CHECKPOINTS:
        _, stashed = checkpoint(g, job, pos)
        assert_holds(stashed, LONG[:pos])


def test_an_end_capture_a_layer_is_missing_from_holds_the_next_chunk_back_and_takes_no_checkpoint(generators, capsys):
    g = interval_generator(generators, True, "pipeline")
    g.model.modules[REC_MODULES[1]].captures = False
    job = ingest(g, LONG)
    assert g.recurrent_capture_stats["incomplete"] == 3 and g.recurrent_capture_stats["captured"] == 0
    assert "lacks a recurrent layer" in capsys.readouterr().out
    for pos in LONG_CHECKPOINTS:
        _, stashed = checkpoint(g, job, pos)
        assert stashed is None, pos


def test_only_a_plain_job_takes_its_checkpoint_in_the_pass():
    gen = types.SimpleNamespace(recurrent_checkpoint_in_pass = True)
    side = object()
    pair = types.SimpleNamespace(target = side, draft = None)

    def job(**k):
        j = types.SimpleNamespace(generator = gen, sequences = [object()], embeddings = [], recurrent_state = pair)
        j.__dict__.update(k)
        return j

    assert JOB.Job.can_capture_recurrent(job())
    assert not JOB.Job.can_capture_recurrent(job(embeddings = [object()]))
    assert not JOB.Job.can_capture_recurrent(job(sequences = [object(), object()]))
    assert not JOB.Job.can_capture_recurrent(job(recurrent_state = types.SimpleNamespace(target = side, draft = side)))
    assert not JOB.Job.can_capture_recurrent(job(recurrent_state = None))
    assert not JOB.Job.can_capture_recurrent(job(generator = types.SimpleNamespace()))
    # (1.6.9: nor with upstream's prefill pipeline, which records a chunk before its later cards ran it)
    assert not JOB.Job.can_capture_recurrent(job(generator = types.SimpleNamespace(recurrent_checkpoint_in_pass = True,
                                                                                    pipeline = object())))


def test_the_generator_says_why_it_is_off():
    g = GEN.Generator.__new__(GEN.Generator)
    g.model = RecModel()
    g.recurrent_cache = None
    g.draft_recurrent = False
    assert "no recurrent state" in g._capture_unavailable()
    g.recurrent_cache = object()
    g.model.loaded_tp = True
    assert "tensor parallelism" in g._capture_unavailable()
    g.model.loaded_tp = False
    g.draft_recurrent = True
    assert "draft model" in g._capture_unavailable()
    g.draft_recurrent = False
    assert g._capture_unavailable() is None
    g.pipeline = object()
    assert "upstream's prefill pipeline" in g._capture_unavailable()
    g.pipeline = None

    class Mamba(PR.Module):
        pass
    g.model.modules[3] = Mamba(g.model, 3, "cuda:1")
    assert "Mamba" in g._capture_unavailable()


def test_every_recurrent_module_of_the_production_models_copies_its_state():
    """The modules Qwen3.8-Flash-Next keeps recurrent state in (GDN layers, PLE layers) say they copy
    it; Mamba2 does not, and the switch stays off for a model with it"""
    src = {}
    for name in ("gated_delta_net", "ple", "mamba2"):
        with open(os.path.join(REPO, "exllamav3", "modules", f"{name}.py")) as f:
            src[name] = f.read()
    assert "class GatedDeltaNet(Module):\n\n    # Fork: copies its state" in src["gated_delta_net"]
    assert "class PLELayer(Module):\n\n    # Fork: copies its state" in src["ple"]
    assert "captures_recurrent_state" not in src["mamba2"]


@pytest.mark.parametrize("rolling", [True, False])
def test_a_job_cancelled_with_a_chunk_half_way_through_the_two_cards_leaves_no_checkpoint_of_it(
        generators, monkeypatch, rolling):
    """A cancel stops a chunk in flight on two cards after the half it is in (_pipe_drop): stopped after
    the first card's half, the first card's recurrent layers are a chunk ahead of the state's position.
    Upstream 1.6.9's cancel commits the job's rolling checkpoint (Job.commit_recurrent_checkpoint, its
    rolling_checkpoint on when the tail checkpoint is off): that state must not become one"""
    monkeypatch.setenv("EXL3_PREFILL_PIPELINE_HEAD", "second")
    g = generators(capture = False, n_pages = 16, max_chunk_size = 2 * PAGE)
    g.recurrent_checkpoint_interval = 32768
    g.recurrent_checkpoint_interval_pp = 32768
    g.rolling_checkpoint = rolling
    PR.switch(g, "pipeline")
    # Somebody generating beside the prompt, so its chunks go through the pipeline
    gen_job = PR.Generating()
    gen_job.maybe_stash_recurrent = lambda *a, **k: None
    gen_job.update_rolling_checkpoint = lambda: None
    g.active_jobs.append(gen_job)
    job = PR.make_job(g, LONG)
    go, reached = threading.Event(), threading.Event()

    def hook(idx, x):
        # The third chunk's first half waits on the first card
        if idx == 0 and int(x[0, 0]) == LONG[2 * PAGE]:
            reached.set()
            assert go.wait(10)

    g.model.hook = hook
    deadline = time.time() + 10
    while not (reached.is_set() and job.sequences[0].kv_position == 2 * PAGE):
        assert time.time() < deadline, "the third chunk never reached the first card"
        for r in g.iterate():
            assert r["stage"] != "error", r["error"]
        time.sleep(0.001)
    assert job.recurrent_state.position == 2 * PAGE
    assert any(p.job is job for p in g._pipe), "the chunk is not under way in the pipeline"
    release = threading.Timer(0.05, go.set)
    release.start()
    g.cancel(job)
    release.join()
    g.model.hook = None
    assert g._pipe == [] and job not in g.active_jobs
    g.active_jobs.remove(gen_job)
    # Nothing at the page boundary the job had reached: no checkpoint of a state a chunk ahead on one card
    stashed = g.recurrent_cache.get(job.sequences[0].page_hashes[1])
    if stashed is not None:
        assert_holds(stashed, LONG[:2 * PAGE])


# --------------------------------------------------------------------------------------------
#   A short chunk across the boundary (the next turn after an exact resume)
# --------------------------------------------------------------------------------------------

def test_a_short_chunk_after_an_exact_resume_checkpoints_the_last_page(monkeypatch):
    """The exact resume starts the next turn's prefill inside a page, so the chunk that crosses the prompt's
    last page boundary can be a few tokens long. The job asks its modules for a copy at the boundary whatever
    the chunk's length; the stand-in modules take it (GatedDeltaNet does since its short-pass route, the
    next test). The checkpoint at that boundary is then the state after the tokens before it, and the capture
    is complete (before, GatedDeltaNet left a pass shorter than num_v_heads, or a boundary less than
    conv_kernel_size into the pass, out of it: no checkpoint there, `incomplete` counted)"""
    import test_exact_resume as XR
    seen = []
    orig = RecModule.forward

    def forward(self, x, params):
        cap = params.get("recurrent_capture")
        if cap is not None and cap.wants(1, x.shape[-1]):
            seen.append((x.shape[-1], cap.offset))
        return orig(self, x, params)

    monkeypatch.setattr(RecModule, "forward", forward)
    g = XR.make_generator(capture = True)
    try:
        first = [100 + (i * 7) % 900 for i in range(2 * PAGE + 251)]     # ends 6 tokens before 768
        kept = XR.end_turn(g, XR.turn(g, first))
        assert kept is not None and kept.position == 2 * PAGE + 250
        seen.clear()
        stats = dict(g.recurrent_capture_stats)
        nxt = first + [3 + i % 50 for i in range(20)]
        job = XR.turn(g, nxt)
        assert job.sequences[0].exact_resumed is kept
        lpb = (len(nxt) - 1) // PAGE * PAGE
        n = len(nxt) - 1 - kept.position
        assert g.model.passes == [n] and n < 48, "not one short chunk from the exact end"
        assert seen and set(seen) == {(n, lpb - kept.position)}
        key, stashed = checkpoint(g, job, lpb)
        assert stashed is not None, "no checkpoint at the last page boundary"
        assert stashed["position"] == lpb
        assert_holds(stashed, nxt[:lpb])
        assert {k: v - stats[k] for k, v in g.recurrent_capture_stats.items()} == \
            {"captured": 1, "incomplete": 0, "at_end": 0}
    finally:
        g.close()


def _source_of(path: str, name: str, cls: str | None = None) -> str:
    """A function's (or a class's method's) source, dedented to module level"""
    import ast
    import textwrap
    with open(path) as f:
        src = f.read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and cls is not None and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return textwrap.dedent(ast.get_source_segment(src, item, padded = True))
        if cls is None and isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{cls}.{name} not found in {path}")


def _conv_update(mixed_qkv, conv_state, recurrent_slots, conv1d_weight, conv1d_bias, history = False, params = None,
                 token_major = False, incremental = False):
    """causal_conv1d_update's contract (its torch reference, conv1d.causal_conv1d_update_function_torch, and the
    CUDA and Triton kernels): a pass's inputs follow the slot's window of the conv_kernel_size inputs before
    them, the window is left holding the last conv_kernel_size of the two together (some of the old window when
    the pass is shorter), and the output is (bsz, seqlen, dim) bf16. Elementwise, so a row's value does not
    depend on the pass's length"""
    assert not history and not incremental
    x = (mixed_qkv.transpose(1, 2) if token_major else mixed_qkv).to(torch.bfloat16)
    bsz, dim, seqlen = x.shape
    k = conv1d_weight.shape[-1]
    out = torch.empty((bsz, seqlen, dim), dtype = torch.bfloat16)
    for b in range(bsz):
        slot = int(recurrent_slots[b])
        y = torch.cat((conv_state[slot, :, :k], x[b]), dim = -1).float()
        conv_state[slot, :, :k].copy_(y[:, -k:])
        acc = sum(conv1d_weight[:, j : j + 1].float() * y[:, 1 + j : 1 + j + seqlen] for j in range(k))
        out[b] = torch.nn.functional.silu(acc).transpose(0, 1)
    return out


def _recurrent_kernel(mixed_qkv, g, beta, pool, out, nk, nv, dk, dv, rows, history, rows_in):
    """ext.cuda_recurrent_gated_delta_rule (the pass shorter than num_v_heads) on upstream's reference recurrence:
    each row's state read from its pool row, the final state written back there as the pool stores it"""
    assert not history
    bsz, seqlen, _ = mixed_qkv.shape
    q, k, v = torch.split(mixed_qkv.float(), [nk * dk, nk * dk, nv * dv], dim = -1)
    for b in range(bsz):
        r = int(rows[b])
        o, s = GDR.torch_recurrent_gated_delta_rule(
            q[b : b + 1].view(1, seqlen, nk, dk), k[b : b + 1].view(1, seqlen, nk, dk),
            v[b : b + 1].view(1, seqlen, nv, dv), g[b : b + 1].float(), beta[b : b + 1].float(),
            pool[r, 0].float().unsqueeze(0), True, True)
        out[b].copy_(o[0])
        pool[r, 0].copy_(s[0])


class _Proj:
    def __init__(self, w):
        self.w = w

    def forward(self, x, params, out_dtype = None):
        y = x.float() @ self.w
        return y.to(out_dtype) if out_dtype is not None else y


class _GatedNorm:
    def forward(self, x, params, gate = None):
        return x.float() * torch.sigmoid(gate.float())


def _trunc_bf16(x: torch.Tensor) -> torch.Tensor:
    # (the extension's trunc_bf16, despite its name __float2bfloat16_rn: round to nearest even, as torch's
    # conversion)
    return x.float().to(torch.bfloat16)


def _gdp_ba_gate_op(b, a, dt_bias, a_log, beta, g, P, beta_scale, has_lower_bound, lower_bound):
    """ext.gdp_ba_gate_op (gdn.cu, gdp_ba_gate_op_kernel): scan step r*P + p of token r, its beta the sigmoid of
    b[r, h*P + p] times beta_scale, rounded to bf16; its g the token's decay at p = 0, zero at the other steps.
    The layout is the kernel's; the arithmetic is torch's (the kernel's exp is __expf), which the capture's
    property does not depend on: both sides of every comparison use these stand-ins"""
    bsz, seqlen, _ = b.shape
    H = a.shape[-1]
    bb = b.float().view(bsz, seqlen, H, P).transpose(2, 3)
    beta.view(bsz, seqlen, P, H).copy_(_trunc_bf16(torch.sigmoid(bb) * beta_scale))
    gv = -torch.nn.functional.softplus(a.float() + dt_bias.float()) * torch.exp(a_log.float())
    if has_lower_bound:
        gv = gv.clamp(min = lower_bound)
    gg = torch.zeros((bsz, seqlen, P, H), dtype = torch.float)
    gg[:, :, 0] = gv
    g.view(bsz, seqlen, P, H).copy_(gg)


def _gdp_steps(conv_raw, Nk, Nv, Hk, Hv, P):
    """The scan's rows of a Gated DeltaProduct pass (gdn.cu, gdp_expand_qkv_kernel and gdp_expand_conv_kernel):
    step r*P + p of token r holds the token's q at p = P - 1 (zeros before), key p of each k head
    (conv_raw[k_dim + (kh*P + p)*Hk + d]) and value p of each v head (conv_raw[k_dim*(1 + P) + (vh*P + p)*Hv + d])"""
    bsz, seqlen, _ = conv_raw.shape
    k_dim, v_dim = Nk * Hk, Nv * Hv
    q = torch.zeros((bsz, seqlen, P, k_dim), dtype = conv_raw.dtype)
    q[:, :, P - 1] = conv_raw[..., :k_dim]
    k = conv_raw[..., k_dim : k_dim * (1 + P)].reshape(bsz, seqlen, Nk, P, Hk).transpose(2, 3)
    v = conv_raw[..., k_dim * (1 + P) :].reshape(bsz, seqlen, Nv, P, Hv).transpose(2, 3)
    return (q.reshape(bsz, seqlen * P, Nk, Hk), k.reshape(bsz, seqlen * P, Nk, Hk),
            v.reshape(bsz, seqlen * P, Nv, Hv))


def _gdp_expand_qkv(conv_raw, q_exp, k_exp, v_exp, Nk, Nv, Hk, Hv, P):
    for dst, src in zip((q_exp, k_exp, v_exp), _gdp_steps(conv_raw, Nk, Nv, Hk, Hv, P)):
        dst.copy_(src)


def _gdp_expand_conv(conv_raw, conv_out, Nk, Nv, Hk, Hv, P):
    q, k, v = _gdp_steps(conv_raw, Nk, Nv, Hk, Hv, P)
    bsz, T = q.shape[:2]
    conv_out.copy_(torch.cat((q.reshape(bsz, T, -1), k.reshape(bsz, T, -1), v.reshape(bsz, T, -1)), dim = -1))


def _gdn_layer(nv = 48, dk = 4, dv = 4, kc = 4, hidden = 16, seed = 0, P = 1):
    """GatedDeltaNet.forward and _forward_chunk, the library's own source, on a stand-in layer of split
    projections (Qwen3.8's layout; with P > 1 a Gated DeltaProduct layer's, NemoChonk's: q, k and v projections
    of their own, P keys, values and betas per token) with the extension's kernels in torch: values on a grid of
    eighths, so every projection is exact whatever the number of rows"""
    tensor_mod = sys.modules[f"{PKG}.util.tensor"]
    gdn_src = os.path.join(REPO, "exllamav3", "modules", "gated_delta_net.py")
    conv_src = os.path.join(REPO, "exllamav3", "modules", "gated_delta_net_fn", "conv1d.py")

    def fused_op_2(b, a, dt_bias, a_log, beta, g, beta_scale):
        beta.copy_(torch.sigmoid(b.float()) * beta_scale)
        g.copy_(-torch.exp(a_log.float()) * torch.nn.functional.softplus(a.float() + dt_bias.float()))

    ns = {
        "torch": torch, "F": torch.nn.functional, "os": os,
        "ext": types.SimpleNamespace(gated_delta_net_fused_op_2 = fused_op_2, gdp_ba_gate_op = _gdp_ba_gate_op,
                                     gdp_expand_qkv = _gdp_expand_qkv, gdp_expand_conv = _gdp_expand_conv),
        "to2": tensor_mod.to2, "get_for_device": tensor_mod.get_for_device,
        "_bc_slot_ok": lambda bsz, seqlen: False, "_host_fastpath": False, "_gdn_sub_chunk": 4096,
        "_proj_dtype": torch.float, "_gate_dtype": torch.float, "_conv_token_major": True,
        "GDNLayerState": object, "causal_conv1d_update": _conv_update,
        "gated_delta_rule_fn": GDR.gated_delta_rule_fn,
        # (1.7.5: runtime LoRA, which these layers never have)
        "lora_epoch": types.SimpleNamespace(value = 0),
    }
    exec(_source_of(conv_src, "conv_window"), ns)
    for name in ("forward", "_forward_chunk"):
        exec(_source_of(gdn_src, name, "GatedDeltaNet"), ns)
    cls = type("GDN", (), {"forward": ns["forward"], "_forward_chunk": ns["_forward_chunk"]})
    gen = torch.Generator().manual_seed(seed)
    grid = lambda *s: torch.randint(-2, 3, s, generator = gen).float() / 8
    nk = nv
    step = 2 * nk * dk + nv * dv
    fdim = (1 + P) * nk * dk + P * nv * dv
    m = cls()
    m.__dict__.update(
        num_k_heads = nk, num_v_heads = nv, k_head_dim = dk, v_head_dim = dv, k_dim = nk * dk, v_dim = nv * dv,
        fdim_qkv = fdim, conv_kernel_size = kc, out_dtype = None, tp_reduce = False, device = torch.device("cpu"),
        layer_idx = 0, kda = False, bc_split = False, dt_bias_bc = None, qkvz_proj = None, ba_proj = None,
        multi_qkvz = None, conv1d_weight = grid(fdim, 1, kc), conv1d_bias = None, beta_scale = 1.0,
        qkv_proj = _Proj(grid(hidden, fdim)), z_proj = _Proj(grid(hidden, nv * dv)),
        b_proj = _Proj(grid(hidden, nv * P)), a_proj = _Proj(grid(hidden, nv)), dt_bias = grid(nv),
        a_log = grid(nv), norm = _GatedNorm(), o_proj = _Proj(grid(nv * dv, hidden)),
        # (1.7.5: no runtime LoRA; Gated DeltaProduct's updates per token, 1 for Qwen's GDN; split projections
        # of their own, q_proj, only in a Gated DeltaProduct layer)
        _lora_epoch = 0, _lora_bc = True, _lora_qkvz = False, num_householder = P, step_qkv_dim = step, q_proj = None,
        gate_lower_bound = None,
    )
    if P > 1:
        m.__dict__.update(qkv_proj = None, q_proj = _Proj(grid(hidden, nk * dk)),
                          k_proj = _Proj(grid(hidden, nk * dk * P)), v_proj = _Proj(grid(hidden, nv * dv * P)))
    m.conv1d_weight_flat = m.conv1d_weight.squeeze(1).contiguous()
    return m, grid


class _GDNState:
    """The layer state forward reads its rows from (GDNLayerState: a conv window per slot, two pool rows per
    slot), and the job's recurrent state naming them"""

    def __init__(self, m, grid, slot = 1, parity = 1, pool_dtype = torch.float):
        self.conv_state = grid(3, m.fdim_qkv, m.conv_kernel_size).to(torch.bfloat16)
        self.recurrent_state = (grid(6, 1, m.num_v_heads, m.k_head_dim, m.v_head_dim) / 4).to(pool_dtype)
        self.slot, self.parity = slot, parity

    def get_state_tensors(self):
        return self.conv_state, self.recurrent_state

    def clone(self):
        c = object.__new__(_GDNState)
        c.__dict__.update(self.__dict__, conv_state = self.conv_state.clone(),
                          recurrent_state = self.recurrent_state.clone())
        return c

    def params(self, capture = None):
        rs = types.SimpleNamespace(exported = False, slot = self.slot, parity = self.parity,
                                   cache = types.SimpleNamespace(get_recurrent_layer = lambda key: self))
        row = 2 * self.slot + self.parity
        p = {"recurrent_states": [rs], "recurrent_slots": torch.tensor([self.slot], dtype = torch.int),
             "recurrent_slots_scan": torch.tensor([row], dtype = torch.int)}
        if capture is not None:
            p["recurrent_capture"] = capture
        return p


@pytest.fixture
def gdn_kernels(monkeypatch):
    """The scans gated_delta_rule_fn calls, on upstream's reference recurrence: the vendored fla chunk kernel
    (passes of num_v_heads tokens or more) and the extension's recurrent kernel (shorter ones)"""
    def chunk(q, k, v, **kw):
        # (the output in the inputs' dtype, bf16, as the kernel returns it; the state fp32)
        o, s = reference_fn(q.float(), k.float(), v.float(), kw.pop("g").float(), kw.pop("beta").float(), **kw)
        return o.to(q.dtype), s

    fla = types.ModuleType(f"{PKG}.vendor.fla")
    fla.chunk_gated_delta_rule = chunk
    monkeypatch.setitem(sys.modules, f"{PKG}.vendor", types.ModuleType(f"{PKG}.vendor"))
    monkeypatch.setitem(sys.modules, f"{PKG}.vendor.fla", fla)
    monkeypatch.setattr(GDR, "ext", types.SimpleNamespace(cuda_recurrent_gated_delta_rule = _recurrent_kernel))


@pytest.mark.parametrize("seqlen, offset", [
    (21, 6),      # shorter than num_v_heads (48 on Flash-Next): the next turn after an exact resume
    (21, 2),      # and the boundary less than conv_kernel_size into it
    (60, 2),      # the chunked scan's length, the boundary inside the conv window's reach
    (200, 128),   # neither: the copy inside the one call, as before
])
@pytest.mark.parametrize("pool_dtype", [torch.half, torch.float], ids = ["fp16_pool", "fp32_pool"])
def test_gated_delta_net_takes_a_capture_in_a_short_pass_as_a_pass_ending_there_leaves(
        gdn_kernels, monkeypatch, seqlen, offset, pool_dtype):
    """GatedDeltaNet.forward (its source, CPU stand-ins for the kernels): a capture at a boundary inside the pass
    is taken whatever the pass's length and the boundary's place. A pass shorter than num_v_heads (whose scan
    has no stop at the boundary) or a boundary less than conv_kernel_size into it (whose window starts in the
    slot's conv window, before the pass) goes through the sub-chunk loop with one cut, at the boundary: the
    copy is the pool row and window the first part leaves, i.e. those a pass of `offset` tokens from the same
    state leaves, bit for bit; the window then holds the slot's earlier inputs when offset < conv_kernel_size.
    The pass's output and final state are those without the capture"""
    m, grid = _gdn_layer()
    st = _GDNState(m, grid, pool_dtype = pool_dtype)
    x = grid(1, seqlen, 16) * 8
    calls = []
    orig = m._forward_chunk
    m._forward_chunk = lambda xs, *a, **k: calls.append((xs.shape[1], k.get("cap") is not None)) or orig(xs, *a, **k)
    row, slot = 2 * st.slot + st.parity, st.slot

    # A pass that ends at the boundary
    short = st.clone()
    m.forward(x[:, :offset].contiguous(), short.params())
    # A pass without a capture
    plain = st.clone()
    y_plain = m.forward(x, plain.params())
    calls.clear()

    # The pass with the capture
    capture = CAP.RecurrentCapture(offset, 256)
    got = st.clone()
    y = m.forward(x, got.params(capture))
    assert list(capture.layers) == [id(got)], "the layer took no copy"
    scan, win = capture.layers[id(got)][1]
    if seqlen < m.num_v_heads or offset < m.conv_kernel_size:
        assert calls == [(offset, False), (seqlen - offset, False)], "not cut at the boundary"
    else:
        assert calls == [(seqlen, True)]
    assert scan.dtype == pool_dtype and win.dtype == torch.bfloat16
    assert torch.equal(scan, short.recurrent_state[row : row + 1]), "not the state a pass ending there stores"
    assert torch.equal(win, short.conv_state[slot, :, :m.conv_kernel_size]), "not the window a pass ending there leaves"
    if offset < m.conv_kernel_size:
        # (the window reaches into the slot's earlier inputs)
        assert torch.equal(win[:, :m.conv_kernel_size - offset], st.conv_state[slot, :, offset:m.conv_kernel_size])
    # The rest of the pass: the output and final state without the capture (an fp16 pool rounds the state
    # where the pass is cut)
    if pool_dtype == torch.float or not calls[0][0] < seqlen:
        assert torch.equal(y, y_plain)
        assert torch.equal(got.recurrent_state, plain.recurrent_state)
    else:
        assert torch.allclose(y, y_plain, atol = 2e-2, rtol = 2e-2)
    assert torch.equal(got.conv_state, plain.conv_state)


@pytest.mark.parametrize("seqlen, offset, sub", [
    (21, 6, None),     # shorter than num_v_heads, both parts on the recurrent kernel (18 and 45 steps)
    (21, 2, None),     # and the boundary less than conv_kernel_size into it
    (30, 10, None),    # cut: the first part on the recurrent kernel (30 steps), the rest chunked (60)
    (60, 2, None),     # the boundary inside the conv window's reach
    (60, 20, None),    # one call: the chunked scan on the expanded rows, stopped at step 60 of 180
    (200, 128, None),  # one call, step 384 of 600
    (200, 128, 100),   # and scan sub-ranges that do not divide the boundary's steps
])
@pytest.mark.parametrize("pool_dtype", [torch.half, torch.float], ids = ["fp16_pool", "fp32_pool"])
def test_a_gated_delta_product_layer_takes_the_state_after_all_of_the_boundary_s_updates(
        gdn_kernels, monkeypatch, seqlen, offset, sub, pool_dtype):
    """NemoChonk's Gated DeltaProduct layers (num_householder 3): the scan runs three steps per token, so the
    state at a token boundary is the state after three times as many steps. GatedDeltaNet.forward (its source,
    CPU stand-ins for the gdp kernels written from gdn.cu) takes a capture that is the pool row and window a pass
    ending at the boundary leaves, bit for bit, on either expansion (q/k/v for the chunked scan, packed rows for
    the recurrent kernel) and whether or not the pass is cut; the pass's own results are those without it"""
    P = 3
    if sub is not None:
        monkeypatch.setattr(GDR, "_scan_sub_range", sub)
    m, grid = _gdn_layer(P = P)
    st = _GDNState(m, grid, pool_dtype = pool_dtype)
    x = grid(1, seqlen, 16) * 8
    calls = []
    orig = m._forward_chunk
    m._forward_chunk = lambda xs, *a, **k: calls.append((xs.shape[1], k.get("cap") is not None)) or orig(xs, *a, **k)
    row, slot = 2 * st.slot + st.parity, st.slot

    short = st.clone()
    m.forward(x[:, :offset].contiguous(), short.params())
    plain = st.clone()
    y_plain = m.forward(x, plain.params())
    calls.clear()

    capture = CAP.RecurrentCapture(offset, 256)
    got = st.clone()
    y = m.forward(x, got.params(capture))
    assert list(capture.layers) == [id(got)], "the layer took no copy"
    scan, win = capture.layers[id(got)][1]
    cut = seqlen < m.num_v_heads or offset < m.conv_kernel_size
    if cut:
        assert calls == [(offset, False), (seqlen - offset, False)], "not cut at the boundary"
    else:
        assert calls == [(seqlen, True)]
    assert scan.dtype == pool_dtype and win.dtype == torch.bfloat16
    assert win.shape == (m.fdim_qkv, m.conv_kernel_size)
    assert torch.equal(scan, short.recurrent_state[row : row + 1]), "not the state a pass ending there stores"
    assert torch.equal(win, short.conv_state[slot, :, :m.conv_kernel_size]), "not the window a pass ending there leaves"
    # (the state after the boundary's tokens is not the state after as many steps: the factor is in force)
    assert not torch.equal(scan, st.recurrent_state[row : row + 1])
    if offset < m.conv_kernel_size:
        # (the window reaches into the slot's earlier inputs)
        assert torch.equal(win[:, :m.conv_kernel_size - offset], st.conv_state[slot, :, offset:m.conv_kernel_size])
    # The rest of the pass: the output and final state without the capture. Not cut, one call: both exact,
    # either pool. Cut: the state exact with an fp32 pool (the output projection then runs on two row
    # counts, whose BLAS rounding can differ in the last bit on some machines), an fp16 pool rounding the
    # state where the pass is cut
    if not cut:
        assert torch.equal(y, y_plain)
        assert torch.equal(got.recurrent_state, plain.recurrent_state)
    elif pool_dtype == torch.float:
        assert torch.allclose(y, y_plain, atol = 1e-5, rtol = 1e-5)
        assert torch.equal(got.recurrent_state, plain.recurrent_state)
    else:
        assert torch.allclose(y, y_plain, atol = 2e-2, rtol = 2e-2)
    assert torch.equal(got.conv_state, plain.conv_state)


def test_the_gated_delta_product_stand_ins_are_the_kernels_layout():
    """The expansion stand-ins against the kernels' index formulas, element by element (gdn.cu)"""
    Nk, Nv, Hk, Hv, P, seqlen = 2, 3, 2, 2, 3, 2
    k_dim, v_dim = Nk * Hk, Nv * Hv
    fdim = k_dim * (1 + P) + v_dim * P
    raw = torch.arange(seqlen * fdim, dtype = torch.float).view(1, seqlen, fdim).to(torch.bfloat16)
    out = torch.empty((1, seqlen * P, 2 * k_dim + v_dim), dtype = torch.bfloat16)
    _gdp_expand_conv(raw, out, Nk, Nv, Hk, Hv, P)
    for row_p in range(seqlen * P):
        r, p = divmod(row_p, P)
        src = raw[0, r]
        for j in range(2 * k_dim + v_dim):
            if j < k_dim:
                want = src[j] if p == P - 1 else 0
            elif j < 2 * k_dim:
                kh, d = divmod(j - k_dim, Hk)
                want = src[k_dim + (kh * P + p) * Hk + d]
            else:
                vh, d = divmod(j - 2 * k_dim, Hv)
                want = src[k_dim * (1 + P) + (vh * P + p) * Hv + d]
            assert out[0, row_p, j] == want, (row_p, j)
    q, k, v = (torch.empty((1, seqlen * P, n, h), dtype = torch.bfloat16) for n, h in ((Nk, Hk), (Nk, Hk), (Nv, Hv)))
    _gdp_expand_qkv(raw, q, k, v, Nk, Nv, Hk, Hv, P)
    assert torch.equal(torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim = -1), out)

    H, rows = 2, 2
    b = torch.randn((1, rows, H * P))
    a = torch.randn((1, rows, H))
    dt_bias, a_log = torch.randn(H), torch.randn(H)
    beta = torch.empty((1, rows * P, H), dtype = torch.bfloat16)
    g = torch.empty((1, rows * P, H), dtype = torch.float)
    _gdp_ba_gate_op(b, a, dt_bias, a_log, beta, g, P, 2.0, False, 0.0)
    for idx in range(rows * P * H):
        h, rp = idx % H, idx // H
        p, r = rp % P, rp // P
        assert beta.flatten()[idx] == _trunc_bf16(torch.sigmoid(b[0, r, h * P + p]) * 2.0)
        want = -torch.nn.functional.softplus(a[0, r, h] + dt_bias[h]) * torch.exp(a_log[h]) if p == 0 else 0.0
        assert torch.isclose(g.flatten()[idx], torch.as_tensor(want, dtype = torch.float))
