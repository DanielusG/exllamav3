"""
Backfilling behind a job passed max_skips times (Generator.admission_backfill, EXL3_ADMISSION_BACKFILL;
FORK.md).

No GPU or model is required: the real page table, the real Job (queued, its pages counted and allocated)
and the generator's real iterate_start_jobs, over test_page_revert's stand-in model and caches. Nobody
prefills or decodes here: a job "running" is a job started, holding its pages; a job "ending" (or yielding
its round) is a job cancelled, which lets go of them.

Upstream starts a job that fits even when a job ahead of it in the queue does not (the skipped job's count
goes up), until a skipped job has been passed max_skips times (4): then nothing behind it starts in that
iteration. In production on 2026-11-27 (17:02-17:04) that held a 48k-token prompt for 99 s with room for
it in the cache, behind a 178k-token prompt that could not start before the job generating beside it
yielded its round anyway. The first test replays that queue with its page counts.
"""

import inspect
import os
import sys
import types
from unittest.mock import Mock

import pytest
import torch

import test_page_revert as PR
from test_page_revert import _fake_lane   # noqa: F401 (autouse fixture: lanes without CUDA)

pytestmark = pytest.mark.nogpu

GEN, JOB = PR.GEN, PR.JOB
PAGE = PR.PAGE
NEW = 100                                     # max_new_tokens of every job here
POOL = 1240                                   # production's page table on 2026-11-27 (317440 tokens)
ENV = "EXL3_ADMISSION_BACKFILL"


@pytest.fixture
def generators():
    made = []

    def make(n_pages = POOL, backfill = False, max_batch_size = 6):
        g = PR.make_generator(n_pages = n_pages)
        g.admission_backfill = backfill
        g.admission_stats = {"held": 0, "backfilled": 0}
        g.max_batch_size = max_batch_size
        made.append(g)
        return g

    yield make
    for g in made:
        g.close()


_next_base = [1_000_000]


def queue(g, pages: int, max_skips: int = 4) -> "JOB.Job":
    """A job of its own conversation (no page shared with any other) holding `pages` pages once started:
    a prompt of pages * PAGE - NEW - 2 tokens and NEW new tokens (with the stand-in's MTP head, its budget
    is the prompt, the new tokens and one draft token past them)"""
    n = pages * PAGE - NEW - 2
    base = _next_base[0]
    _next_base[0] += n + 1
    ids = torch.arange(base, base + n, dtype = torch.long).unsqueeze(0)
    job = JOB.Job(input_ids = ids, max_new_tokens = NEW, max_skips = max_skips)
    g.enqueue(job)
    assert job.total_pages_required() == pages
    return job


def admit(g) -> list:
    results = []
    g.iterate_start_jobs(results)
    return [r["job"] for r in results if r["stage"] == "started"]


def free(g) -> int:
    return g.pagetable.num_unreferenced_pages()


def replay_until_the_small_prompt(g):
    """The queue of 2026-11-27 17:02:09-17:03:10, page counts from the cache log's START lines"""
    a = queue(g, 577)                         # the 146k-token job, its round restarted at 17:02:09.033
    assert admit(g) == [a] and free(g) == 663
    big = queue(g, 737)                       # 178535 tokens, queued 21 ms later
    assert admit(g) == [] and big.skips == 0
    for pages in (65, 97, 97, 129):           # a short conversation's four turns, 17:02:20-17:02:57
        short = queue(g, pages)
        assert admit(g) == [short]
        g.cancel(short)
    assert big.skips == big.max_skips == 4
    small = queue(g, 225)                     # 48168 tokens, 17:03:10
    assert small.current_new_pages_required() <= free(g) == 663
    return a, big, small


def test_upstream_holds_the_small_prompt_until_the_big_one_starts(generators):
    g = generators(backfill = False)
    a, big, small = replay_until_the_small_prompt(g)
    assert admit(g) == []
    assert g.pending_jobs == [big, small]
    assert g.admission_stats == {"held": 1, "backfilled": 0}
    # counted once while it waits
    assert admit(g) == [] and g.admission_stats["held"] == 1
    # 17:04:47: the job generating yields its round, and goes behind them (the server's fair requeue)
    g.cancel(a)
    a2 = queue(g, 577)
    assert admit(g) == [big, small]
    assert g.pending_jobs == [a2] and free(g) == POOL - 737 - 225


def test_backfilled_the_small_prompt_starts_and_the_big_one_starts_when_it_did(generators):
    g = generators(backfill = True)
    a, big, small = replay_until_the_small_prompt(g)
    assert admit(g) == [small]
    assert small.backfilled and not big.backfilled and not a.backfilled
    assert g.pending_jobs == [big]
    assert g.admission_stats == {"held": 1, "backfilled": 1}
    assert free(g) == 663 - 225
    # 17:04:47, the small prompt still generating: the big one finds the room it was kept
    g.cancel(a)
    a2 = queue(g, 577)
    assert free(g) == POOL - 225 >= 737
    assert admit(g) == [big]
    assert g.pending_jobs == [a2]


def test_a_job_that_would_take_the_waiting_job_s_room_is_passed_over(generators):
    g = generators(backfill = True)
    a = queue(g, 577)
    admit(g)
    big = queue(g, 737, max_skips = 0)        # passed max_skips times already
    wide = queue(g, 600)                      # fits now (663 free), but 737 + 600 > 1240
    narrow = queue(g, 100)
    assert admit(g) == [narrow]
    assert g.pending_jobs == [big, wide]
    assert wide.skips == 1 and not wide.backfilled and narrow.backfilled
    assert g.admission_stats == {"held": 2, "backfilled": 1}
    g.cancel(a)
    assert admit(g) == [big]                  # 1240 - 100 free; the wide one then waits for room
    assert g.pending_jobs == [wide]


def test_the_jobs_started_behind_it_count_until_they_end(generators):
    g = generators(backfill = True)
    a = queue(g, 577)
    admit(g)
    big = queue(g, 737, max_skips = 0)
    s1 = queue(g, 300)
    assert admit(g) == [s1]                   # 737 + 300 <= 1240
    s2 = queue(g, 250)                        # fits now (363 free), but 737 + 300 + 250 > 1240
    assert s2.current_new_pages_required() <= free(g)
    assert admit(g) == []
    g.cancel(s1)
    assert admit(g) == [s2]
    assert g.admission_stats == {"held": 2, "backfilled": 2}


def test_every_job_passed_max_skips_times_keeps_its_room(generators):
    g = generators(n_pages = 100, backfill = True)
    a = queue(g, 60)
    admit(g)
    j1 = queue(g, 45, max_skips = 0)
    j2 = queue(g, 41, max_skips = 0)
    s1 = queue(g, 5)
    s2 = queue(g, 10)                         # 45 + 41 + 5 + 10 > 100
    s3 = queue(g, 4)
    assert admit(g) == [s1, s3]
    assert g.pending_jobs == [j1, j2, s2]
    g.cancel(a)
    assert admit(g) == [j1, j2]               # 100 - 9 free, both fit


def test_and_its_sequences_their_place_in_the_batch(generators):
    g = generators(n_pages = 100, backfill = True, max_batch_size = 3)
    a = queue(g, 60)
    admit(g)
    j1 = queue(g, 45, max_skips = 0)
    j2 = queue(g, 41, max_skips = 0)
    s1 = queue(g, 5)
    s2 = queue(g, 5)                          # pages fit (96), but j1, j2, s1, s2 are four sequences
    assert admit(g) == [s1]
    assert g.pending_jobs == [j1, j2, s2]
    assert len(a.sequences) + len(s1.sequences) + len(s2.sequences) <= g.max_batch_size


def test_a_job_queued_again_has_let_go_of_its_pages(generators):
    # a requeued job is queued again (Job.prepare_for_requeue -> prepare_for_queue): it no longer holds
    # the pages of a job started behind a waiting one, and waits to be counted as held again
    g = generators(backfill = True)
    a = queue(g, 577)
    admit(g)
    queue(g, 737, max_skips = 0)
    small = queue(g, 225)
    assert admit(g) == [small] and small.backfilled and small.admission_held
    g.cancel(small)
    small.prepare_for_queue(g, small.serial_number, rq = True)
    assert not small.backfilled and not small.admission_held and small.skips == 0


def test_with_nobody_passed_max_skips_times_nothing_changes(generators):
    for backfill in (False, True):
        g = generators(backfill = backfill)
        a = queue(g, 577)
        admit(g)
        big = queue(g, 737)
        shorts = [queue(g, 65) for _ in range(3)]
        assert admit(g) == shorts
        assert big.skips == 3 and not any(s.backfilled for s in shorts)
        assert g.admission_stats == {"held": 0, "backfilled": 0}


def test_total_pages_counts_the_shared_pages_too(generators):
    # a prompt that shares its first pages with a job running: its new pages leave them out, its total not
    g = generators(backfill = True)
    ids = torch.arange(5_000_000, 5_000_000 + 10 * PAGE, dtype = torch.long).unsqueeze(0)
    first = JOB.Job(input_ids = ids, max_new_tokens = NEW)
    g.enqueue(first)
    admit(g)
    second = JOB.Job(input_ids = torch.cat([ids, ids[:, :PAGE]], dim = -1), max_new_tokens = NEW)
    g.enqueue(second)
    assert second.total_pages_required() == (11 * PAGE + NEW + 2 + PAGE - 1) // PAGE
    assert second.current_new_pages_required() < second.total_pages_required()


def _generator(monkeypatch, **kwargs):
    model = types.SimpleNamespace(config = types.SimpleNamespace(vocab_size = 256),
                                  caps = {"recurrent_states": False}, loaded_tp = False)
    cache = types.SimpleNamespace(num_slots = 4, max_history = 0, reset_states = Mock())
    monkeypatch.setattr(GEN, "PageTable", lambda *a, **k: types.SimpleNamespace(max_pages = 16))
    return GEN.Generator(model, cache, tokenizer = None, **kwargs)


def test_the_generator_s_switch(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    g = _generator(monkeypatch)
    assert g.admission_backfill is False and g.admission_stats == {"held": 0, "backfilled": 0}
    assert _generator(monkeypatch, admission_backfill = True).admission_backfill is True
    monkeypatch.setenv(ENV, "1")
    assert _generator(monkeypatch).admission_backfill is True
    monkeypatch.setenv(ENV, "0")
    assert _generator(monkeypatch).admission_backfill is False


def test_a_generator_made_without_init_counts_too(generators):
    # upstream's tests make a Generator with __new__: the class holds the switch off and no counters, and
    # a job held behind a waiting one makes them
    g = generators(backfill = False)
    g.admission_stats = None
    del g.admission_backfill
    assert GEN.Generator.admission_backfill is False and GEN.Generator.admission_stats is None
    a = queue(g, 577)
    admit(g)
    queue(g, 737, max_skips = 0)
    queue(g, 225)
    assert admit(g) == []
    assert g.admission_stats == {"held": 1, "backfilled": 0}


def test_the_names_the_server_reads():
    # exllamav3-openai-server: model_container.generator_takes("admission_backfill"), the worker reads
    # Generator.admission_backfill and admission_stats, the tracker Job.backfilled (its AGENTS.md)
    assert "admission_backfill" in inspect.signature(GEN.Generator.__init__).parameters
    src = inspect.getsource(JOB.Job.prepare_for_queue)
    assert "self.backfilled = False" in src and "self.admission_held = False" in src


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
