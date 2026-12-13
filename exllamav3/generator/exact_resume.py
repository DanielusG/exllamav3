"""
The next turn of a conversation resumed at the exact end of the previous one
(Generator(recurrent_exact_resume = True), EXL3_RECURRENT_EXACT_RESUME=1).

A recurrent model resumes a cached prompt only from a page boundary that has a stashed checkpoint
(PageTable.allocate_pages caps the cached prefix there), so a conversation's next turn reads again
the 1 to 255 tokens its previous job left on its last, partial page, although their K/V is still in
that page: upstream copies a partial page's K/V from a matching page for models without recurrent
state only (Job._prefill_co), since the state at a position inside a page is nowhere.

With the switch, a job that ends with its last page partial leaves that state behind: a copy of its
recurrent state at its end (the stash of a regular checkpoint, in system RAM, never on disk), with
the partial page it wrote, the hash of the page before it and the page's tokens. A later job whose
prompt holds the same pages and those tokens resumes there: the page table is asked for the pages
before the partial one only (Sequence.allocate_pages), the page's K/V is copied from the page the
ended job left (Cache.copy_page, the target's cache and the draft model's), the state is restored at
that position, and prefill reads only what follows. Anything that does not hold (a page gone or
moved, another page cached there, a prompt that differs) is the regular resume.

Kept per state: one stash (the size of a checkpoint) and a copy of the ended job's partial page in a page
of the bank, pages the page table gave up when the generator was made (PageTable.reserve_pages, one per
state), so that neither the page table's eviction nor a defragmentation can take or move it: the copy is
made when the job ends, before its pages go back to the page table (Cache.copy_page, both caches, the QSA
raw-key ring with them). At most max_states states (Generator.max_batch_size by default,
recurrent_exact_resume_states), the least recently used goes first.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import torch

from ..constants import PAGE_SIZE
from ..cache.recurrent import host_pool, note_freed


@dataclass
class ExactState:
    prev_hash: bytes | None     # hash of the page before the partial one (None for the first page)
    p: int                      # the partial page's index in its sequence
    tokens: torch.Tensor        # the partial page's tokens with K/V, int64, 1-D, on the host
    slot: int                   # the bank page holding a copy of the partial page's K/V (both caches)
    stashed: dict               # the recurrent state at the end, as PairedState.stash() leaves it
    salt_hash: bytes | None = None  # the job's cache salt digest (Job(cache_salt), upstream's), None without one

    @property
    def n(self) -> int:
        return int(self.tokens.numel())

    @property
    def position(self) -> int:
        return self.p * PAGE_SIZE + self.n

    def gone(self, pagetable = None) -> str | None:
        """Why the state can no longer be resumed from, None if it can (the page table cannot take its bank
        page: only letting the state go does)"""
        if self.stashed is None:
            return "dropped"
        return None


def _bump(d: dict, key: str):
    d[key] = d.get(key, 0) + 1


class ExactResume:

    def __init__(self, max_states: int, bank: list[int]):
        """bank: the physical pages the page table gave up for the states' partial pages
        (PageTable.reserve_pages), at least max_states of them"""
        self.max_states = max(1, int(max_states))
        assert len(bank) >= self.max_states, f"{len(bank)} bank pages for {self.max_states} states"
        self.bank = list(bank)
        self.free_slots = list(reversed(self.bank))
        self.states: "OrderedDict[int, ExactState]" = OrderedDict()
        self._next = 0
        # kept: states left by ended jobs; t_keep: seconds spent copying them to RAM and their partial
        # page to the bank; resumed: jobs resumed from one; tokens: tokens those jobs did not read again;
        # dropped: states let go, of which evicted (the least recently used, to make room) and replaced
        # (by the same end again, or by the end of the conversation's next turn), the rest at close;
        # bank_pages: the pages the page table gave up for them; not_kept / missed: why an ended job left
        # none, why a job whose prompt matched one did not resume from it
        self.stats = {"kept": 0, "t_keep": 0.0, "resumed": 0, "tokens": 0, "dropped": 0, "evicted": 0,
                      "replaced": 0, "bank_pages": len(self.bank), "not_kept": {}, "missed": {}}

    # ------------------------------------------------------------ a job ends

    def keep(self, job) -> ExactState | None:
        """
        The state at the end of a job that ended normally, its pages and recurrent state still its own
        (before Job.deallocate_pages): the recurrent state copied to RAM, the partial page's K/V to a page
        of the bank. None when the job leaves none: a job of several sequences or with embeddings, a state
        that is not at the job's position, a last page that is complete (the page checkpoints cover it), a
        page before it that is not complete and hashed
        """
        why = self._why_not(job)
        if why is not None:
            _bump(self.stats["not_kept"], why)
            return None
        seq = job.sequences[0]
        kv = seq.kv_position
        p, n = divmod(kv, PAGE_SIZE)
        page = seq.allocated_pages[p]
        prev_hash = seq.allocated_pages[p - 1].phash if p > 0 else None
        # Upstream's cache salt: a state on the first page has no previous hash to carry it, so the state keeps
        # it, and it is part of every match (the same end here, the prompt in find)
        salt_hash = getattr(job, "salt_hash", None)
        tokens = seq.sequence_ids.torch_slice(p * PAGE_SIZE, kv)[0].to("cpu", torch.long).clone()
        t0 = time.perf_counter()
        stashed = job.recurrent_state.stash()
        # The same end again (a turn made twice) replaces the state it left before, and so does the end of a
        # job that resumed from a state: the conversation has moved on past it (a state per conversation)
        superseded = getattr(job, "exact_from", None)
        for k, old in list(self.states.items()):
            if old is superseded or (old.prev_hash == prev_hash and old.p == p and old.salt_hash == salt_hash and
                                     torch.equal(old.tokens, tokens)):
                self._drop(k, "replaced")
        while self.states and (len(self.states) >= self.max_states or not self.free_slots):
            self._drop(next(iter(self.states)), "evicted")
        slot = self.free_slots.pop()
        try:
            # Stream-ordered with the passes that wrote the page and with whatever writes it once the page
            # table has it back (the same streams); a resume's copy out of a bank page is ordered the same way
            for c in _caches(job.generator):
                c.copy_page(c, page.page_index, slot, n)
        except Exception:
            self.free_slots.append(slot)
            host_pool.give(stashed)
            note_freed(stashed.get("checkpoint_size", 0))
            raise
        self.stats["t_keep"] += time.perf_counter() - t0
        st = ExactState(prev_hash = prev_hash, p = p, tokens = tokens, slot = slot, stashed = stashed,
                        salt_hash = salt_hash)
        self.states[self._next] = st
        self._next += 1
        self.stats["kept"] += 1
        return st

    def _why_not(self, job) -> str | None:
        if len(job.sequences) != 1:
            return "sequences"
        if job.embeddings:
            return "embeddings"
        rs = job.recurrent_state
        if rs is None or rs.target is None or rs.draft is not None:
            return "state"
        # (a banned-string hold keeps pages unhashed)
        if getattr(job, "checkpoint", None) is not None:
            return "hold"
        seq = job.sequences[0]
        kv = seq.kv_position
        if rs.position != kv or getattr(rs.target, "last_history", 0):
            return "position"
        p, n = divmod(kv, PAGE_SIZE)
        if n == 0:
            return "page_boundary"
        pages = seq.allocated_pages or []
        if p >= len(pages):
            return "pages"
        page = pages[p]
        if page.kv_position < n:
            return "pages"
        if p > 0:
            prev = pages[p - 1]
            if prev.kv_position != PAGE_SIZE or page.prev_hash != prev.phash or not _is_content_hash(prev.phash):
                return "unhashed"
        elif page.prev_hash is not None:
            return "unhashed"
        return None

    # ------------------------------------------------------------ a job starts

    def find(self, job, seq, page_hashes: list) -> ExactState | None:
        """
        The state a job's sequence can resume from: the same page before the partial page (its hash in
        page_hashes, the pages the page table may resume), the partial page's tokens at the start of that
        page of the prompt, and at least one token of the prompt after them for prefill to read (the MTP
        head's carry, and the last token is the decode's), left by a job of the sequence's cache salt
        (Sequence.salt_hash, upstream's Job(cache_salt); None with none). The longest such state; it becomes
        the most recently used
        """
        if len(job.sequences) != 1 or job.embeddings or not self.states:
            return None
        ids = None
        length = len(seq.sequence_ids)
        # (upstream's cache salt: only a state its own salt left; past the first page the hash of the page before
        # it carries the salt too, on the first page nothing else does)
        salt_hash = getattr(seq, "salt_hash", None)
        best_key, best = None, None
        for k, st in self.states.items():
            if st.salt_hash != salt_hash:
                continue
            if st.p > len(page_hashes):
                continue
            if st.p > 0 and page_hashes[st.p - 1] != st.prev_hash:
                continue
            if st.p == 0 and st.prev_hash is not None:
                continue
            if st.position > length - 2:
                continue
            if best is not None and st.position <= best.position:
                continue
            if ids is None:
                ids = seq.sequence_ids
            if not torch.equal(ids.torch_slice(st.p * PAGE_SIZE, st.position)[0].to("cpu", torch.long), st.tokens):
                continue
            why = st.gone(job.pagetable)
            if why is not None:
                _bump(self.stats["missed"], why)
                continue
            best_key, best = k, st
        if best is not None:
            self.states.move_to_end(best_key)
        return best

    def resume(self, job, seq, st: ExactState):
        """
        Give the sequence the partial page's K/V and tokens (seq.allocated_pages[st.p] is the job's own
        page there, allocated by Sequence.allocate_pages, which left the job at st.p * PAGE_SIZE) and move
        it to the state's position; the job's recurrent state is restored from st.stashed by the caller
        """
        page = seq.allocated_pages[st.p]
        n = st.n
        for c in _caches(job.generator):
            c.copy_page(c, st.slot, page.page_index, n)
        page.prev_hash = st.prev_hash
        page.sequence[:, :n].copy_(st.tokens.view(1, -1))
        page.kv_position = n
        page.can_revert = False
        seq.kv_position = st.position
        job.cached_tokens += n
        # (the state this job's own end replaces, ExactResume.keep)
        job.exact_from = st
        self.stats["resumed"] += 1
        self.stats["tokens"] += n

    def miss(self, why: str):
        _bump(self.stats["missed"], why)

    # ------------------------------------------------------------ housekeeping

    def _drop(self, key: int, why: str | None = None):
        st = self.states.pop(key, None)
        if st is not None:
            self._release(st)
            if why is not None:
                self.stats[why] += 1

    def _release(self, st: ExactState):
        host_pool.give(st.stashed)
        note_freed(st.stashed.get("checkpoint_size", 0))
        st.stashed = None
        self.free_slots.append(st.slot)
        self.stats["dropped"] += 1

    def size(self) -> int:
        return sum(st.stashed["checkpoint_size"] for st in self.states.values() if st.stashed is not None)

    def close(self):
        for k in list(self.states):
            self._drop(k)


def _caches(gen) -> list:
    """The caches a partial page's K/V lives in: the target's, and the draft model's (the MTP head's)"""
    # (a drafter that reads the target's cache has none of its own)
    return [c for c in ([gen.cache] if not gen.draft_model else [gen.cache, gen.draft_cache]) if c is not None]


def _is_content_hash(h: bytes | None) -> bool:
    # Mirrors generator.pagetable.is_content_hash: random page hashes are counters below 2^64
    return h is not None and h[:8] != bytes(8)
