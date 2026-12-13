"""
A conversation's next turn resumed at the exact end of the previous one (Generator.recurrent_exact_resume,
generator/exact_resume.py).

No GPU or model is required. Two parts.

The job and the page table: the real Job, PageTable, RecurrentCache and Generator prompt rounds (inline,
on the prefill thread, in the pipeline) over test_recurrent_capture's stand-in model, two of whose modules
keep a recurrent state per slot (a scan over the token ids and a window of the last ids), and whose K/V
stand-in records the token each pass wrote at (page, slot), the MTP head's cache too. A first turn's job
ends with its last page partial: its end state is kept as the decode step keeps it (before its pages go),
then its pages are released. The next turn, whose prompt is that sequence and a few tokens more, resumes
at its end: prefill reads only what follows, the state after it is the one of the whole prompt read from
the start, the partial page's K/V is in the new job's page in both caches, and the checkpoints after it
are those of the regular resume. The partial page is a copy in a page the page table gave up for it (the
bank), so the page table taking or moving the job's own page in between changes nothing. A prompt that
differs, the pages before the end gone, an end on a page boundary, a prompt with nothing after the end, the
switch off: the regular resume.

The decode step: the generator's real draft and decode steps over the staggered tests' toy, whose
recurrent layers fold each token, its position and the job's first page into a value, and whose rewind
replays the accepted prefix. A job that ends inside a speculative window leaves its state at its last
accepted token with the switch on (the fold of exactly its tokens) and past it without; the tokens and
the draft counts are the same either way.

When the compiled extension is not installed the source files under test are loaded on their own, with
the rest of the package stubbed.
"""

import pytest
import torch

import test_page_revert as PR
import test_recurrent_capture as RCAP
import test_stagger_decode as TOY
from test_page_revert import _fake_lane   # noqa: F401 (autouse fixture: lanes without CUDA)
from test_stagger_decode import _host_torch   # noqa: F401 (autouse fixture: the toy's host tensors)

pytestmark = pytest.mark.nogpu

GEN, JOB, PT = PR.GEN, PR.JOB, PR.PT
PAGE = PR.PAGE
ER = RCAP._module("generator.exact_resume")
REC = RCAP.REC
LAYERS = [(i, 0) for i in RCAP.REC_MODULES]
WHERE = RCAP.WHERE


def make_generator(exact = True, capture = False, n_pages = 12, max_chunk_size = 2048, max_states = 4):
    g = RCAP.make_generator(capture, n_pages, max_chunk_size)
    if exact:
        g.recurrent_exact_resume = True
        g.exact_resume = g._exact_resume_setup(max_states)
        g.exact_resume_stats = g.exact_resume.stats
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

# The first turn's sequence: two complete pages and 101 tokens, the last of them the one the decode
# would take next (the job ends with K/V for 100 tokens of its third page)
FIRST = [100 + (i * 7) % 900 for i in range(2 * PAGE + 101)]
NEW = [3 + i % 50 for i in range(40)]


def end_turn(g, job):
    """A job's end as the decode step makes it: its end state kept while its pages and state are its own,
    then its pages released"""
    kept = g._exact_keep(job)
    g.cancel(job)
    return kept


def turn(g, ids):
    g.model.passes.clear()
    return RCAP.ingest(g, ids)


def assert_state(g, job, ids):
    """The job's live recurrent state is the one after these ids, read from the start"""
    scan, win = RCAP.reference_state(ids)
    slot = job.recurrent_state.target.slot
    for k in LAYERS:
        layer = g.cache.recurrent_layers[k]
        assert torch.equal(layer.scan[slot], scan) and torch.equal(layer.win[slot], win), \
            f"layer {k}: not the state after {len(ids)} tokens"
    assert job.recurrent_state.position == len(ids)


def assert_kv(g, job, ids):
    """Every page of the job holds the K/V of its own tokens, in the target's cache and the head's"""
    seq = job.sequences[0]
    for i, page in enumerate(seq.allocated_pages):
        want = ids[i * PAGE:(i + 1) * PAGE]
        if not want:
            break
        for c in (g.cache, g.draft_cache):
            assert c.page(page)[:len(want)] == want, f"page {i}: other K/V"


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("where", WHERE)
def test_the_next_turn_reads_only_what_follows_the_end(generators, where, capture):
    g = generators(capture = capture)
    PR.switch(g, where)
    kept = end_turn(g, turn(g, FIRST))
    assert kept is not None and (kept.p, kept.n, kept.position) == (2, 100, len(FIRST) - 1)
    assert g.exact_resume.stats["kept"] == 1 and kept.slot in g.exact_resume.bank

    nxt = FIRST + NEW
    job = turn(g, nxt)
    seq = job.sequences[0]
    assert seq.exact_resumed is kept
    # Only the tokens after the end: the last one the decode would have taken, and the new ones
    assert sum(g.model.passes) == len(nxt) - len(FIRST)
    assert job.cached_pages == 2 and job.cached_tokens == 100
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])
    st = g.exact_resume.stats
    assert st["resumed"] == 1 and st["tokens"] == 100 and st["missed"] == {}
    # The client sent the answer back as it was
    assert job.resumed_from_tail


def test_switched_off_the_next_turn_resumes_at_the_page(generators):
    g = generators(exact = False)
    job = turn(g, FIRST)
    assert g._exact_keep(job) is None
    g.cancel(job)
    nxt = FIRST + NEW
    job = turn(g, nxt)
    assert job.sequences[0].exact_resumed is None
    assert sum(g.model.passes) == len(nxt) - 1 - 2 * PAGE
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])


@pytest.mark.parametrize("capture", [False, True])
def test_a_longer_turn_after_the_end_checkpoints_as_the_regular_resume(generators, capture):
    """New tokens past the next page boundaries: the partial page completes under its content hash, the
    checkpoints at the boundaries after the end are the regular resume's, and a third turn resumes from
    the last of them"""
    more = [5 + i % 60 for i in range(2 * PAGE + 30)]
    nxt = FIRST + more
    ref = generators(exact = False, capture = capture)
    ref_job = turn(ref, FIRST)
    ref.cancel(ref_job)
    ref_job = turn(ref, nxt)

    g = generators(capture = capture)
    end_turn(g, turn(g, FIRST))
    job = turn(g, nxt)
    seq = job.sequences[0]
    assert seq.exact_resumed is not None
    assert sum(g.model.passes) == len(nxt) - len(FIRST)
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])
    lpb = (len(nxt) - 1) // PAGE * PAGE
    assert [p.phash for p in seq.allocated_pages[:lpb // PAGE]] == seq.page_hashes[:lpb // PAGE]
    key, stashed = RCAP.checkpoint(g, job, lpb)
    ref_key, ref_stash = RCAP.checkpoint(ref, ref_job, lpb)
    assert key == ref_key and stashed is not None and stashed["position"] == lpb
    RCAP.assert_holds(stashed, nxt[:lpb])

    g.cancel(job)
    third = nxt + [9] * 20
    job = turn(g, third)
    assert job.cached_pages == lpb // PAGE and sum(g.model.passes) == len(third) - 1 - lpb
    assert_state(g, job, third[:-1])


def test_a_prompt_that_differs_in_the_partial_page_resumes_at_the_page(generators):
    g = generators()
    end_turn(g, turn(g, FIRST))
    other = FIRST[:2 * PAGE + 60] + [1] * 80
    job = turn(g, other)
    assert job.sequences[0].exact_resumed is None
    assert sum(g.model.passes) == len(other) - 1 - 2 * PAGE
    assert_state(g, job, other[:-1])
    assert g.exact_resume.stats["resumed"] == 0


def test_a_prompt_that_differs_before_the_page_resumes_where_it_can(generators):
    g = generators()
    end_turn(g, turn(g, FIRST))
    other = [1] + FIRST[1:] + NEW
    job = turn(g, other)
    assert job.sequences[0].exact_resumed is None and job.cached_pages == 0
    assert_state(g, job, other[:-1])


def test_the_bank_is_taken_out_of_the_page_table(generators):
    """One page per state, the highest physical pages: the page table, its eviction and its defragmentation
    see the others only, and the jobs' bound is the pool that is left"""
    g = generators(n_pages = 12, max_states = 3)
    er = g.exact_resume
    assert sorted(er.bank) == [9, 10, 11] and er.stats["bank_pages"] == 3
    pt = g.pagetable
    assert pt.max_pages == 9 and len(pt.all_pages) == 9 and len(pt.unreferenced_pages) == 9
    assert all(p.page_index < 9 for p in pt.all_pages)
    assert g.max_total_tokens == 9 * PAGE
    pt.reset_page_table()
    assert len(pt.all_pages) == 9 and all(p.page_index < 9 for p in pt.all_pages)


@pytest.mark.parametrize("how", ["cleared", "moved"])
def test_a_page_the_page_table_took_or_moved_meanwhile(generators, how):
    """The job's own partial page taken (its K/V overwritten) or moved by a defragmentation after its end:
    the next turn resumes at the end all the same, from the bank's copy"""
    g = generators()
    job = turn(g, FIRST)
    page = job.sequences[0].allocated_pages[2]
    kept = end_turn(g, job)
    if how == "cleared":
        # (what the page table does to a page it takes, or the server's branch pruner, and another job's
        # K/V written there)
        idx = page.page_index
        page.clear()
        for c in (g.cache, g.draft_cache):
            for slot in range(PAGE):
                c.kv[(idx, slot)] = -1
    else:
        # (a defragmentation: the K/V moves with the page, a QSA layer's raw-key ring does not)
        page.page_index = (page.page_index + 1) % g.pagetable.max_pages
    nxt = FIRST + NEW
    job = turn(g, nxt)
    assert job.sequences[0].exact_resumed is kept
    assert sum(g.model.passes) == len(nxt) - len(FIRST)
    assert g.exact_resume.stats["missed"] == {}
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])


def test_the_partial_page_taken_by_another_conversation(generators):
    """Another conversation needs one page more than the free ones: the page table takes the oldest leaf,
    the first conversation's partial page, and leaves the pages before it; the next turn still resumes at
    the end, from the bank"""
    g = generators()
    job = turn(g, FIRST)
    pages = list(job.sequences[0].allocated_pages[:3])
    end_turn(g, job)
    pt = g.pagetable
    left = (pages[2].phash, pages[2].prev_hash)
    free = sum(1 for p in pt.unreferenced_pages.values() if p.kv_position == 0)
    other = [7000 + i for i in range(free * PAGE + 10)]   # free + 1 pages
    g.cancel(turn(g, other))
    assert (pages[2].phash, pages[2].prev_hash) != left, "the partial page was not taken"
    assert all(pt.unreferenced_pages.get(p.phash) is p for p in pages[:2]), "the complete pages went too"
    nxt = FIRST + NEW
    job = turn(g, nxt)
    assert job.sequences[0].exact_resumed is not None
    assert sum(g.model.passes) == len(nxt) - len(FIRST)
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])


def test_no_exact_resume_into_a_page_another_live_job_holds_complete(generators):
    """The first turn ends 100 tokens into page 2 (a state kept). The second turn, its sequence and 600 tokens
    more, resumes from that state, completes page 2 and stays active. A third prompt, the first turn's
    sequence, 300 of those tokens and other ones, shares pages 0..2 with the second and differs inside page 3;
    no checkpoint covers page 2, so the page table caps it there, where the state is. Page 2 of the third job is
    the second job's (found by its hash, complete, two references): the exact resume would copy the bank's
    partial page into it and move its position back to 100 under the second job. It takes the regular resume
    instead (missed "shared"), and the second job's page stays as it was"""
    g = generators(n_pages = 14)
    kept = end_turn(g, turn(g, FIRST))
    assert kept is not None and (kept.p, kept.n) == (2, 100)
    x = [3000 + i for i in range(600)]
    second = turn(g, FIRST + x)
    assert second.sequences[0].exact_resumed is kept
    page2 = second.sequences[0].allocated_pages[2]
    assert page2.kv_position == PAGE and page2.ref_count == 1

    g.model.passes.clear()
    third_ids = FIRST + x[:300] + [5000 + i for i in range(200)]
    third = PR.make_job(g, third_ids)
    for _ in range(3):
        g.iterate()
        if third in g.active_jobs:
            break
    seq = third.sequences[0]
    assert seq.allocated_pages[2] is page2 and page2.ref_count == 2, "the scenario: page 2 shared by hash"
    assert seq.exact_resumed is None and seq.exact_missed == "shared"
    assert g.exact_resume.stats["missed"] == {"shared": 1} and g.exact_resume.stats["resumed"] == 1
    assert page2.kv_position == PAGE
    # The second job's page holds its own K/V still, in both caches; the third job is read up to its end
    assert_kv(g, second, (FIRST + x)[:-1])
    PR.ingest(g, third)
    assert page2.kv_position == PAGE
    assert_kv(g, second, (FIRST + x)[:-1])
    assert_state(g, third, third_ids[:-1])
    assert_kv(g, third, third_ids[:-1])
    g.pagetable.validate_pagetable(g.active_jobs)


def test_the_pages_before_the_end_taken_by_another_conversation(generators):
    """Another conversation needs every page of the pool: the pages before the end go too, and the next
    turn is the regular resume from what is left (the state stays kept, unused)"""
    g = generators(n_pages = 7, max_states = 1)
    end_turn(g, turn(g, FIRST))
    other = [7000 + i for i in range(5 * PAGE + 10)]
    g.cancel(turn(g, other))
    nxt = FIRST + NEW
    job = turn(g, nxt)
    assert job.sequences[0].exact_resumed is None
    assert g.exact_resume.stats["missed"] == {"kv": 1}
    assert_state(g, job, nxt[:-1])


def test_a_small_pool_the_next_turn_s_own_misses_take_the_page(generators):
    """A small pool whose free pages run out while the next turn allocates: its misses may take the ended
    job's own partial page, the turn resumes from the bank's copy"""
    g = generators(n_pages = 6, max_states = 1)
    end_turn(g, turn(g, FIRST))
    nxt = FIRST + NEW
    job = turn(g, nxt)
    assert job.sequences[0].exact_resumed is not None
    assert_state(g, job, nxt[:-1])
    assert_kv(g, job, nxt[:-1])


def test_an_end_on_a_page_boundary_leaves_none(generators):
    g = generators()
    ids = FIRST[:2 * PAGE + 1]
    assert end_turn(g, turn(g, ids)) is None
    assert g.exact_resume.stats["not_kept"] == {"page_boundary": 1} and not g.exact_resume.states


def test_a_prompt_with_nothing_after_the_end(generators):
    """The same sequence again has nothing for prefill to read past the end (the MTP head needs a real
    token there, and the last one is the decode's): the regular resume. One token more is enough"""
    g = generators()
    end_turn(g, turn(g, FIRST))
    job = turn(g, FIRST)
    assert job.sequences[0].exact_resumed is None
    g.cancel(job)
    job = turn(g, FIRST + [5])
    assert job.sequences[0].exact_resumed is not None and sum(g.model.passes) == 1
    assert_state(g, job, FIRST)


def test_the_states_kept_are_bounded(generators):
    g = generators(max_states = 2)
    convs = [[200 * (c + 1) + (i * 3) % 150 for i in range(PAGE + 50 + c)] for c in range(3)]
    kept = [end_turn(g, turn(g, ids)) for ids in convs]
    assert all(k is not None for k in kept)
    er = g.exact_resume
    assert len(er.states) == 2 and er.stats["dropped"] == 1 and er.stats["evicted"] == 1 and kept[0].stashed is None
    # The bank page of the state let go holds the newest one
    assert kept[2].slot == kept[0].slot and len({k.slot for k in kept[1:]}) == 2
    # The first conversation resumes at its page, the others at their end
    for c, ids in enumerate(convs):
        job = turn(g, ids + NEW)
        assert (job.sequences[0].exact_resumed is not None) == (c > 0)
        assert_state(g, job, (ids + NEW)[:-1])
        g.cancel(job)
    assert er.size() == sum(st.stashed["checkpoint_size"] for st in er.states.values())


def test_the_same_end_twice_keeps_one_state(generators):
    g = generators()
    end_turn(g, turn(g, FIRST))
    end_turn(g, turn(g, FIRST))
    er = g.exact_resume
    assert len(er.states) == 1 and er.stats["kept"] == 2 and er.stats["dropped"] == 1 and er.stats["replaced"] == 1
    assert sorted(er.free_slots + [next(iter(er.states.values())).slot]) == sorted(er.bank)


def test_a_conversation_keeps_one_state(generators):
    """The end of a turn that resumed from a state replaces that state: a conversation of several turns
    holds one, its last"""
    g = generators()
    ids = list(FIRST)
    end_turn(g, turn(g, ids))
    for k in range(4):
        ids = ids + [11 + k] * (37 + k)
        job = turn(g, ids)
        assert job.sequences[0].exact_resumed is not None
        end_turn(g, job)
    er = g.exact_resume
    assert len(er.states) == 1 and er.stats["kept"] == 5 and er.stats["dropped"] == 4 and er.stats["replaced"] == 4
    assert er.stats["evicted"] == 0
    assert next(iter(er.states.values())).position == len(ids) - 1


def test_close_releases_the_states(generators):
    g = generators()
    end_turn(g, turn(g, FIRST))
    st = next(iter(g.exact_resume.states.values()))
    g.close()
    assert not g.exact_resume.states and st.stashed is None
    assert sorted(g.exact_resume.free_slots) == sorted(g.exact_resume.bank)


def test_a_failure_to_keep_leaves_none(generators, monkeypatch, capsys):
    g = generators()
    job = turn(g, FIRST)

    def boom():
        raise RuntimeError("no host memory")

    monkeypatch.setattr(job.recurrent_state, "stash", boom)
    assert end_turn(g, job) is None
    assert g.exact_resume.stats["errors"] == 1 and not g.exact_resume.states
    assert sorted(g.exact_resume.free_slots) == sorted(g.exact_resume.bank)
    assert "keeping a job's end state failed" in capsys.readouterr().out


def test_a_failure_to_copy_the_page_leaves_none(generators, monkeypatch, capsys):
    g = generators()
    job = turn(g, FIRST)

    def boom(*a, **k):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(g.draft_cache, "copy_page", boom)
    assert end_turn(g, job) is None
    er = g.exact_resume
    assert er.stats["errors"] == 1 and not er.states and er.stats["kept"] == 0
    assert sorted(er.free_slots) == sorted(er.bank)
    assert "keeping a job's end state failed" in capsys.readouterr().out


# --------------------------------------------------------------------------------------------
#   The decode step
# --------------------------------------------------------------------------------------------

class Recorder:
    """Generator.exact_resume as the decode step sees it: what a job leaves when it ends"""

    def __init__(self):
        self.ends = []

    def keep(self, job):
        st = job.recurrent_state
        seq = job.sequences[0]
        self.ends.append((job.name, st.position, seq.kv_position, st.target.last_history,
                          dict(st.target.acc), list(seq.sequence_ids.ids)))
        return None


def toy_fold(model, ids, page0):
    """The toy layers' values after these ids, read from the start"""
    out = {}
    for layer in model.layers:
        acc = 0
        for pos, t in enumerate(ids):
            acc = TOY.mix(acc, t, layer, pos, page0)
        out[layer] = acc
    return out


@pytest.mark.parametrize("stagger", [False, True])
@pytest.mark.parametrize("num_draft_tokens", [1, 3])
def test_a_job_ending_inside_a_window_leaves_its_state_at_its_last_token(monkeypatch, stagger, num_draft_tokens):
    # The toy's staging rows for windows of up to 3 drafts with 4 jobs (as the cache's max_history)
    monkeypatch.setattr(TOY.ToyLayerState, "ROWS", 4 * 4)
    lengths = {"a": 37, "b": 41, "c": 29, "d": 53}
    released = []
    real_release = TOY.ToyJob.deallocate_pages

    def release(job):
        st = job.recurrent_state
        if st is not None:
            released.append((job.name, st.position, job.sequences[0].kv_position))
        real_release(job)

    monkeypatch.setattr(TOY.ToyJob, "deallocate_pages", release)
    ref, _, ref_jobs = TOY.run("abcd", stagger, num_draft_tokens = num_draft_tokens, lengths = lengths)
    past = [(n, pos, kv) for n, pos, kv in released if pos != kv]
    released.clear()

    rec = Recorder()

    def setup(g):
        g.recurrent_exact_resume = True
        g.exact_resume = rec

    out, g, jobs = TOY.run("abcd", stagger, num_draft_tokens = num_draft_tokens, lengths = lengths, setup = setup)
    assert out == ref
    for name, job in jobs.items():
        r = ref_jobs[name]
        assert (job.accepted_draft_tokens, job.rejected_draft_tokens) == (r.accepted_draft_tokens, r.rejected_draft_tokens)
    assert sorted(e[0] for e in rec.ends) == list("abcd")
    for name, pos, kv, history, acc, ids in rec.ends:
        assert pos == kv and history == 0, f"{name}: ended with its state at {pos}, its position {kv}"
        assert acc == toy_fold(g.model, ids[:kv], jobs[name].first_page), f"{name}: not the state of its tokens"
    assert all(pos == kv for _, pos, kv in released)
    # Without the switch a window that ends a job leaves the state past it (else this proves nothing)
    if num_draft_tokens > 1:
        assert past, "no job ended inside a window"


def test_the_generator_reads_the_switch_once_and_names_why_it_is_off():
    """Generator.__init__ (not run here) reads EXL3_RECURRENT_EXACT_RESUME and refuses tensor parallelism
    and a recurrent draft model"""
    src = open(GEN.__file__).read()
    assert 'os.environ.get("EXL3_RECURRENT_EXACT_RESUME", "0")' in src
    assert 'os.environ.get("EXL3_RECURRENT_EXACT_RESUME_STATES", "")' in src
    g = GEN.Generator.__new__(GEN.Generator)
    g.recurrent_cache = object()
    g.target_recurrent = True
    g.draft_recurrent = False
    g.model = type("M", (), {"loaded_tp": False})()
    assert g._exact_resume_unavailable() is None
    g.model.loaded_tp = True
    assert "tensor parallelism" in g._exact_resume_unavailable()
    g.model.loaded_tp = False
    g.draft_recurrent = True
    assert "draft model" in g._exact_resume_unavailable()
    g.recurrent_cache = None
    assert "no recurrent state" in g._exact_resume_unavailable()
    # A generator made without __init__ has it off
    assert GEN.Generator.recurrent_exact_resume is False and GEN.Generator.exact_resume is None
