"""
Upstream 1.7.4's cache salt (Job(cache_salt = ...), generator/pagetable.py) beside the fork's content hashing
(Generator.mm_content_hash) and exact resume (Generator.recurrent_exact_resume).

No GPU or model is required: the real Job, PageTable, Sequence and Generator prompt rounds over the stand-ins of
test_page_revert.py, and for the exact resume those of test_exact_resume.py (when the compiled extension is not
installed the source files under test are loaded on their own, with the rest of the package stubbed).

What is checked:

- a salt goes into a chain's first page in place of the previous hash it does not have, so every hash function
  keeps its (ids, prev_hash) form (the server's cache tracker calls them so): tensor_hash_checksum(ids, salt) is
  upstream's tensor_hash_checksum(ids, None, salt) byte for byte, and content_hash_checksum takes it the same
  way (a page without placeholders hashes as the tensor hash, salted or not);
- without a salt a prompt's page hashes are 1.7.0's chain (blake2b-128 over the previous hash and the page's
  int64 ids, computed here by hand), with content hashing on and off, so the disk tier's files and the server's
  mirror stay valid;
- jobs with different salts never share pages, jobs with the same salt (or none) do, with content hashing on and
  off, and the page table validates (upstream's tightened invariants: a page with a previous hash has no salt,
  a sequence's first page has its salt) after every round;
- the exact resume: a state on a sequence's first page (p == 0) has no previous hash to carry the salt, so it
  keeps its job's salt digest (ExactResume.keep, ExactState.salt_hash) and ExactResume.find matches it: only a
  job with the same salt resumes from it, another one prefills as without a state; the control, the state
  without its salt, shows that the digest is what keeps it apart. The salt is part of the match, so a shorter
  state of the job's own salt is found behind a longer one of another salt, and the end of a job with another
  salt does not replace a state with the same first-page tokens. A state past the first page is found by the
  hash of the page before it, salted already.
"""

import hashlib
import random

import pytest
import torch

import test_page_revert as PR
import test_exact_resume as XR
from test_page_revert import _fake_lane   # noqa: F401 (autouse fixture: lanes without CUDA)
from test_stagger_decode import _host_torch   # noqa: F401 (autouse fixture: the toy's host tensors)

pytestmark = pytest.mark.nogpu

GEN, JOB, PT = PR.GEN, PR.JOB, PR.PT
PAGE = PR.PAGE


def chain_170(ids: list, n: int) -> list:
    """1.7.0's page hashes of a prompt's first n pages, by hand"""
    out, prev = [], None
    for i in range(n):
        h = hashlib.blake2b(digest_size = 16)
        if prev is not None:
            h.update(prev)
        h.update(torch.tensor([ids[i * PAGE:(i + 1) * PAGE]], dtype = torch.long).numpy().tobytes())
        prev = h.digest()
        out.append(prev)
    return out


def make_job(g, ids, salt, max_new_tokens = 1):
    job = JOB.Job(input_ids = torch.tensor([ids], dtype = torch.long), max_new_tokens = max_new_tokens,
                  cache_salt = salt)
    g.enqueue(job)
    return job


# --------------------------------------------------------------------------------------------
#   The hashes
# --------------------------------------------------------------------------------------------

def test_the_salt_stands_where_the_previous_hash_would_be():
    rng = random.Random(0)
    salt = PT.cache_salt_hash("tenant")
    assert PT.cache_salt_hash(None) is None and PT.cache_salt_hash("") is None
    assert salt is not None and salt != PT.cache_salt_hash("other")
    for _ in range(20):
        ids = torch.tensor([[rng.randrange(0, 150000) for _ in range(PAGE)]], dtype = torch.long)
        assert PT.tensor_hash_checksum(ids, salt) == PT.tensor_hash_checksum(ids, None, salt)
        assert PT.content_hash_checksum(ids, salt) == PT.tensor_hash_checksum(ids, None, salt)
        assert PT.content_hash_checksum(ids, None) == PT.tensor_hash_checksum(ids, None)
        assert PT.tensor_hash_checksum(ids, salt) != PT.tensor_hash_checksum(ids, None)


@pytest.mark.parametrize("content", [False, True])
def test_without_a_salt_a_prompt_hashes_as_1_7_0(content):
    rng = random.Random(1)
    ids = [rng.randrange(0, 150000) for _ in range(3 * PAGE + 7)]
    seq = PT.Sequence(torch.tensor([ids]), torch.tensor([ids]))
    seq.mm_first_page = None
    seq.prepare(False, 10, content_hash = content)
    assert seq.page_hashes == chain_170(ids, 3)


@pytest.mark.parametrize("content", [False, True])
def test_a_salted_prompt_salts_its_first_page_only(content):
    rng = random.Random(2)
    ids = [rng.randrange(0, 150000) for _ in range(3 * PAGE + 7)]
    salt = PT.cache_salt_hash("tenant")
    seq = PT.Sequence(torch.tensor([ids]), torch.tensor([ids]), salt_hash = salt)
    seq.mm_first_page = None
    seq.prepare(False, 10, content_hash = content)
    first = PT.tensor_hash_checksum(torch.tensor([ids[:PAGE]]), None, salt)
    assert seq.page_hashes[0] == first
    assert seq.page_hashes[1] == PT.tensor_hash_checksum(torch.tensor([ids[PAGE:2 * PAGE]]), first)
    assert not set(seq.page_hashes) & set(chain_170(ids, 3))


# --------------------------------------------------------------------------------------------
#   Pages shared or not
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mm_content_hash", [False, True])
def test_different_salts_never_share_pages_the_same_salt_does(mm_content_hash):
    g = PR.make_generator(n_pages = 8)
    g.mm_content_hash = mm_content_hash
    try:
        cached = []
        for salt in ("t1", None, "t1", "t2", None):
            job = make_job(g, PR.A, salt)
            PR.ingest(g, job)
            g.pagetable.validate_pagetable(g.active_jobs)
            cached.append(job.cached_pages)
            g.cancel(job)
            g.pagetable.validate_pagetable(g.active_jobs)
        # a new salt (or none, after a salted run) reads it all; the same salt again, or none again, reuses
        assert cached[0] == 0 and cached[1] == 0 and cached[3] == 0
        assert cached[2] > 0 and cached[4] > 0, cached
        # the unsalted pages are under 1.7.0's hashes
        assert all(h in g.pagetable.unreferenced_pages for h in chain_170(PR.A, 2))
    finally:
        g.close()


# --------------------------------------------------------------------------------------------
#   The exact resume
# --------------------------------------------------------------------------------------------

# A first turn that ends inside its first page: its state is on page 0, with no previous hash
SHORT = [100 + (i * 7) % 900 for i in range(101)]
NEW = [3 + i % 50 for i in range(40)]


def turn(g, ids, salt):
    g.model.passes.clear()
    job = make_job(g, ids, salt)
    PR.ingest(g, job)
    return job


@pytest.mark.parametrize("first, second, resumes", [
    (None, None, True), ("a", "a", True), ("a", None, False), (None, "a", False), ("a", "b", False)])
def test_a_first_page_state_resumes_only_with_its_salt(first, second, resumes):
    g = XR.make_generator()
    try:
        kept = XR.end_turn(g, turn(g, SHORT, first))
        assert kept is not None and kept.p == 0 and kept.salt_hash == PT.cache_salt_hash(first)
        nxt = SHORT + NEW
        job = turn(g, nxt, second)
        g.pagetable.validate_pagetable(g.active_jobs)
        assert (job.sequences[0].exact_resumed is kept) == resumes
        if resumes:
            assert sum(g.model.passes) == len(nxt) - len(SHORT)
            assert g.exact_resume.stats["missed"] == {}
        else:
            # another salt's state is not this job's to find: no state, a prefill from the start
            assert g.exact_resume.stats["missed"] == {}
            assert sum(g.model.passes) == len(nxt) - 1
        XR.assert_state(g, job, nxt[:-1])
        XR.assert_kv(g, job, nxt[:-1])
    finally:
        g.close()


def test_the_control_a_first_page_state_without_its_salt_would_be_resumed_by_anyone():
    g = XR.make_generator()
    try:
        kept = XR.end_turn(g, turn(g, SHORT, "a"))
        kept.salt_hash = None
        job = turn(g, SHORT + NEW, None)
        assert job.sequences[0].exact_resumed is kept
    finally:
        g.close()


def test_a_shorter_state_of_the_job_s_own_salt_is_found_behind_a_longer_one_of_another_salt():
    """Two first-page states that both start the next prompt: the longer one left by a job of salt "b", the
    shorter by a job of salt "a". A job of salt "a" resumes from the shorter one (find skips the other salt's
    instead of returning the longest and having it refused)"""
    g = XR.make_generator()
    longer = SHORT + [7000 + i for i in range(50)]
    try:
        ours = XR.end_turn(g, turn(g, SHORT, "a"))
        theirs = XR.end_turn(g, turn(g, longer, "b"))
        assert ours is not None and theirs is not None and theirs.position > ours.position
        nxt = longer + NEW
        job = turn(g, nxt, "a")
        assert job.sequences[0].exact_resumed is ours
        assert sum(g.model.passes) == len(nxt) - len(SHORT)
        assert g.exact_resume.stats["missed"] == {}
        XR.assert_state(g, job, nxt[:-1])
        XR.assert_kv(g, job, nxt[:-1])
    finally:
        g.close()


def test_the_end_of_another_salt_does_not_replace_a_state_with_the_same_first_page_tokens():
    """The same first turn under salts "a" and "b": two states (keep's "the same end again" is the same end
    under the same salt), each resumed by its own salt"""
    g = XR.make_generator()
    try:
        a = XR.end_turn(g, turn(g, SHORT, "a"))
        b = XR.end_turn(g, turn(g, SHORT, "b"))
        st = g.exact_resume.stats
        assert st["replaced"] == 0 and len(g.exact_resume.states) == 2
        assert a.salt_hash == PT.cache_salt_hash("a") and b.salt_hash == PT.cache_salt_hash("b")
        for salt, state in (("b", b), ("a", a)):
            job = turn(g, SHORT + NEW, salt)
            assert job.sequences[0].exact_resumed is state
            XR.assert_state(g, job, (SHORT + NEW)[:-1])
            g.cancel(job)
        # the same end under the same salt still replaces
        XR.end_turn(g, turn(g, SHORT, "a"))
        assert st["replaced"] == 1
    finally:
        g.close()


@pytest.mark.parametrize("salt", [None, "a"])
def test_a_state_past_the_first_page_follows_the_salted_chain(salt):
    g = XR.make_generator()
    try:
        kept = XR.end_turn(g, turn(g, XR.FIRST, salt))
        assert kept is not None and kept.p == 2
        nxt = XR.FIRST + XR.NEW
        job = turn(g, nxt, salt)
        g.pagetable.validate_pagetable(g.active_jobs)
        assert job.sequences[0].exact_resumed is kept
        XR.assert_state(g, job, nxt[:-1])
        XR.assert_kv(g, job, nxt[:-1])
        g.cancel(job)
        # another salt finds neither the pages nor the state
        job = turn(g, nxt, "z" if salt else "a")
        g.pagetable.validate_pagetable(g.active_jobs)
        assert job.sequences[0].exact_resumed is None and job.cached_pages == 0
        assert "salt" not in g.exact_resume.stats["missed"]
    finally:
        g.close()
