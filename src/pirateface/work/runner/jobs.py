"""Per-job execution for the work runner: build, submit and report one queued job."""

import contextlib
import sys

from pirateface import ui
from pirateface._internal.skip import kept_files
from pirateface.client import api
from pirateface.config import API, TORRENT_OVERSIZE_MESSAGE, flag
from pirateface.seed import hybrid, proofs, user
from pirateface.work import build, checkpoint, control, site, source, state
from pirateface.work.errors import LeaseHeld, LeaseLost, Oversize, WorkError, WorkUnreachable
from pirateface.work.renewal import Lease
from pirateface.work.runner.helpers import _job_size, _said


def _release(key, job, post=None):
    """Give the lease back, best effort: unanswered, the lease lapses on its own. Never masks the
    outcome the caller is already deciding.

    Broad on purpose. site.release answers in many ways this client cannot use -- api.post parses the
    body with json.loads, so a 200 whose body is HTML from a proxy raises JSONDecodeError, and that is a
    ValueError, which none of the runner's arms catch. A refused job must still report its refusal."""
    with contextlib.suppress(Exception):
        status, answer = site.release(key, job["leaseId"], post=post)
        if status in {204, 410}:
            return True
        return (
            status == 200 and isinstance(answer, dict) and (answer.get("released") is True or answer.get("ok") is True)
        )
    return False


def _reconcile(job, name, infohash, keep=None):
    """A public listing confirms availability, never which worker got credit."""
    record = api.torrent_status(infohash)
    repo = job["repoId"]
    listed = (
        isinstance(record, dict)
        and record.get("infohash") == infohash
        and record.get("repo") == repo
        and record.get("revision") == job["revision"]
        and record.get("status") == "approved"
    )
    if listed:
        print(f"    Found matching listing: {API}/{repo} ({infohash}); worker credit unknown.")
    else:
        print(f"Submission unconfirmed for {repo} ({infohash}); keeping hashes for reuse.", file=sys.stderr)
    if keep is not None:
        keep.finish() if listed else keep.unlisted(infohash)
    state.clear(name, files=listed)
    return listed


def _process_job(
    job,
    key,
    trackers,
    name,
    max_bytes=None,
    max_download_rate=None,
    connections=source.CONNECTIONS,
    *,
    fresh=False,
    threads=1,
    post=None,
    submission=None,
    keep=None,
):
    lane = control.current.get()
    lane.publish("verifying", job["repoId"])
    files = kept_files(job["files"])
    skipped = len(job["files"]) - len(files)
    job = {**job, "files": files}
    total = _job_size(job, max_bytes)
    ui.aligned(
        [
            ("revision", job["revision"][:12]),
            ("files", str(len(files)) + (f" (skipped {skipped})" if skipped else "")),
            ("size", ui.gb(total)),
            ("leased", job["repoId"]),
        ]
    )
    try:
        if not files:
            raise WorkError(f"{job['repoId']}: every leased file is excluded from the torrent; nothing to build")
        if fresh:
            state.save(job, name)
        try:
            source.ensure_public_repo(job["repoId"], job["revision"])
        except WorkUnreachable as e:
            if _release(key, job, post=post):
                state.clear(name, files=False)
            else:
                e.allow_lapse = True
                print("Could not confirm lease release; keeping the checkpoint.", file=sys.stderr)
            raise
        plen = hybrid.piece_length(total)
        lane.publish("hashing", job["repoId"])
        saved = checkpoint.load_progress(job, plen, not flag("PF_NO_BLOCK_PROOFS"), name)

        for attempt in range(2):
            lease = Lease(key, job["leaseId"], total, name, post=post)
            try:
                with proofs.sidecar(checkpoint.blocks_path(name)) as blocks:
                    data, manifest, infohash = build.build(
                        job,
                        key,
                        trackers,
                        name,
                        blocks,
                        max_download_rate,
                        connections,
                        saved=saved,
                        lease=lease,
                        report=lane.progress,
                        threads=threads,
                        keep=keep,
                    )
                    if user.torrent_oversize(len(data)):
                        raise WorkError(f"{job['repoId']}: {TORRENT_OVERSIZE_MESSAGE}")
                    lane.publish("submitting", job["repoId"])
                    block_proofs = proofs.answer(key, data, blocks)
            except (ValueError, RuntimeError) as e:
                if attempt or not any(saved):
                    raise
                # Retry a corrupt checkpoint once, after closing the sidecar. Never replay a POST here.
                print(f"    Discarded unusable checkpoint ({e}); rebuilding from scratch.")
                checkpoint.clear_files(name)
                saved = ([], None)
            else:
                lease.note(0)  # Check for a lost lease during proof upload.
                # A timeout or crash can hide a successful submission. Save its identity before POST.
                state.save(job, name, submission=infohash)
                if keep is not None:
                    keep.submitting(data, infohash)
                status, answer = site.complete(key, job["leaseId"], data, manifest, block_proofs, post=post)
                break
            finally:
                lease.stop()
    except WorkUnreachable:
        raise
    except (WorkError, user.SeedError) as e:
        if isinstance(e, LeaseLost) and submission:
            return _reconcile(job, name, submission, keep)
        state.clear(name, files=not isinstance(e, LeaseLost))
        _release(key, job, post=post)
        raise
    except (OSError, RuntimeError):
        # A local failure in the job path (an unreadable file, a full disk on the checkpoint, an
        # unrestorable SHA-256 state rebuilt only to fail again) is not a lease failure: give the lease
        # back so the site can offer the row again, keep the checkpoint for the next run, and let the
        # caller turn it into a clean message instead of a traceback.
        with contextlib.suppress(Exception):
            _release(key, job, post=post)
        raise
    if status in {404, 410}:
        return _reconcile(job, name, infohash, keep)
    if site.transient(status):
        # The job is fully hashed at this point and its checkpoint is kept, so the next loop turn
        # resumes the lease and submits again without re-downloading anything: say that phase, and
        # the status, so "the site could not be reached" is not the whole story (#410).
        raise WorkUnreachable(
            f"could not submit the finished job for {job['repoId']} (HTTP {status}): "
            f"{_said(answer, 'the site could not be reached')}; the hashed work is kept and submitted again",
            status=status,
        )
    # A 200 body answers only when the site served the request: ok with a known status and no error key.
    # Anything else (empty or non-dict body, error key, unexpected status) is not listed.
    if (
        status == 200
        and isinstance(answer, dict)
        and answer.get("ok") is True
        and not answer.get("error")
        and answer.get("status") in ("approved", "already_listed", "pending")
    ):
        state.clear(name, files=True)
        if answer["status"] == "pending":
            lane.publish("pending", job["repoId"])
            ui.aligned([("pending", job["repoId"]), ("infohash", infohash)])
        # already_listed: the same files are listed under another infohash, which the site returns.
        elif answer["status"] == "already_listed":
            print(f"    Already listed: {API}/{job['repoId']} ({answer.get('infohash', '')})")
        else:
            ui.aligned([("listed", f"{API}/{job['repoId']}"), ("infohash", infohash)])
        if keep is not None:
            other = answer["status"] == "already_listed" and (answer.get("infohash") or infohash) != infohash
            keep.refused(infohash) if other else keep.finish()  # a torrent the site does not list has no swarm to seed
        return True
    if status == 200:
        # The site answered 200 but not with a listing: a refused job. Release the lease and clear the
        # checkpoint, as the other refused paths do, so the next poll can take the next job; keeping the
        # checkpoint would re-submit the refused lease forever.
        if keep is not None:
            plain = isinstance(answer, dict) and (answer.get("error") or answer.get("ok") is False)
            keep.refused(infohash) if plain else keep.unlisted(infohash)
        _release(key, job, post=post)
        state.clear(name, files=True)
        print(f"    Not listed (unexpected 200 body): {answer!r}")
        return False
    # A refused job: clear the checkpoint and release the lease, so the next poll can take the next job
    # instead of holding this one for the lease's 10-minute lapse.
    if keep is not None:
        keep.refused(infohash)
    _release(key, job, post=post)
    state.clear(name, files=True)
    print(f"    Not listed ({status}): {_said(answer, 'request failed')}")
    return False


def _work_once(
    key,
    trackers,
    name,
    max_bytes=None,
    max_download_rate=None,
    connections=source.CONNECTIONS,
    *,
    threads=1,
    post=None,
    keep=None,
):
    """Take one new job. Returns None if none was queued, else True if listed, False if refused."""
    options = {"threads": threads, "post": post, "keep": keep}
    control.current.get().publish("polling")
    status, job = site.lease(key, name, max_bytes, post=post)
    if status == 204:
        return None
    if status == 409:
        lease_id = site.held_lease_id(job)
        try:
            saved = state.load(name) if lease_id else None
        except OSError as error:
            raise user.SeedError(str(error)) from error
        if saved and saved.get("leaseId") == lease_id:
            print(f"Resuming saved lease for {saved['job'].get('repoId', 'model')}.")
            resumed = _resume_once(key, trackers, name, saved, max_bytes, max_download_rate, connections, **options)
            if resumed is None:
                # The saved lease expired between the 409 and renew. Let the main loop pause and ask for the next
                # job; retrying at once would spin.
                return False
            return resumed
        if lease_id is None:
            # 409 without a lease this client can name: nothing to wait out, so keep the shared curve.
            raise WorkUnreachable(f"lease refused (409): {_said(job, 'lease already held')}", status=status)
        raise LeaseHeld(f"lease refused (409): {_said(job, 'lease already held')}; no checkpoint here names it")
    if site.transient(status):
        raise WorkUnreachable(f"lease refused ({status}): {_said(job, 'request failed')}", status=status)
    if status != 200:
        raise user.SeedError(f"lease refused ({status}): {_said(job, 'request failed')}")
    return _process_job(job, key, trackers, name, max_bytes, max_download_rate, connections, fresh=True, **options)


def _resume_once(
    key,
    trackers,
    name,
    saved,
    max_bytes=None,
    max_download_rate=None,
    connections=source.CONNECTIONS,
    *,
    threads=1,
    post=None,
    keep=None,
):
    """Renew and process the saved job. Returns None if the saved lease expired."""
    control.current.get().publish("resuming", saved["job"]["repoId"])
    saved = {**saved, "job": {**saved["job"], "files": kept_files(saved["job"]["files"])}}
    try:
        _job_size(saved["job"], max_bytes)
    except Oversize:
        state.clear(name)
        raise
    status, answer = site.renew(key, saved["leaseId"], name=name, post=post)
    if status in {404, 410} and saved.get("submission"):
        return _reconcile(saved["job"], name, saved["submission"], keep)
    if status in {401, 403, 404, 410}:
        state.clear(name, files=False)  # keep finished-file and piece checkpoints for a later lease
        reason = "expired" if status == 410 else f"could not be renewed ({status})"
        print(f"Saved lease checkpoint {state.lease_path(name)} {reason}; taking a new job.", file=sys.stderr)
        return None
    if site.transient(status):
        raise WorkUnreachable(_said(answer, f"lease renewal failed ({status})"), status=status)
    if status != 200:
        raise user.SeedError(f"could not resume lease ({status}): {_said(answer, 'request failed')}")
    print(f"Resuming {saved['job'].get('repoId', 'saved job')}.")
    options = {"threads": threads, "post": post, "submission": saved.get("submission"), "keep": keep}
    return _process_job(saved["job"], key, trackers, name, max_bytes, max_download_rate, connections, **options)
