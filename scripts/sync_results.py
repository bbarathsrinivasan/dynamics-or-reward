"""Copy every new result file from the Modal volumes of one account to this laptop, and record what arrived.

    MODAL_PROFILE=<profile> python3 scripts/sync_results.py            # download what is new or changed
    MODAL_PROFILE=<profile> python3 scripts/sync_results.py --dry      # only count

Everything goes to  <Deep RL folder>/results_all/<profile>/<volume>/...  (full archive, nothing is ever deleted there).
MBPO files that the analysis scripts read are also copied into results_dec23/. Checkpoints and replay buffers (*.pt, *.npz) and
files above 100 MB stay on Modal; they are counted in the last line. A run that exists on a volume but is not named in
EXPERIMENTS.md is printed, so nothing is left out of the records.
"""
import argparse, csv, os, re, shutil, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import modal
except ImportError:  # use the Python that the `modal` command itself runs on
    exe = shutil.which("modal"); py = open(exe).readline()[2:].strip() if exe else ""
    if not py or os.environ.get("_SYNC_RETRY"):
        sys.exit("cannot import modal: run `pip install modal` first")
    sys.exit(subprocess.run([py, *sys.argv], env=dict(os.environ, _SYNC_RETRY="1")).returncode)

REPO = Path(__file__).resolve().parent.parent
VOLUMES = ("dor-runs", "deeprl-runs", "plan-runs")
SKIP = (".pt", ".npz", ".pth")


def wanted(path, size):
    return not path.endswith(SKIP) and "events.out" not in path and size < 100e6


def analysis_copy(volume, path):
    """Where the MBPO analysis scripts expect this file, or None."""
    if volume != "dor-runs":
        return None
    if m := re.fullmatch(r"value_check/(\w+\.csv)", path):
        return f"results_dec23/value_check/{m[1]}"
    if m := re.fullmatch(r"fixed_starts/(\w+\.csv)", path):
        return f"results_dec23/fixed_starts/{m[1]}"
    if m := re.fullmatch(r"overtrain/(\w+_e\d+)_k25_(hz_rf\w+)/config\.json", path):
        return f"results_dec23/mbpo_refit/{m[1]}_{m[2]}/config.json"
    if m := re.fullmatch(r"runs/(\w+)/metrics\.csv", path):
        return f"results_dec23/mbpo/runs/{m[1]}/metrics.csv"
    return None


def fetch(vol, entry, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as fh:
        for chunk in vol.read_file(entry.path):
            fh.write(chunk)
    os.replace(tmp, dst)
    os.utime(dst, (entry.mtime, entry.mtime))


def sync(profile, volume, root, dry):
    vol = modal.Volume.from_name(volume)
    try:
        entries = [e for e in vol.listdir("/", recursive=True) if e.type.name == "FILE"]
    except modal.exception.NotFoundError:
        return [], set(), 0
    seen, todo, kept = set(), [], 0
    for e in entries:
        p = e.path.strip("/")
        top = p.split("/")
        seen.add("/".join(top[:2]) if volume == "dor-runs" and len(top) > 2 else top[0])
        if not wanted(p, e.size):
            kept += 1; continue
        dst = root / profile / volume / p
        if not dst.exists() or dst.stat().st_size != e.size or int(dst.stat().st_mtime) != int(e.mtime):
            todo.append((e, p, dst))
    done = []

    def one(t):
        e, p, dst = t
        try:
            fetch(vol, e, dst)
        except Exception as x:  # a file still being written: the next sync gets it
            print(f"  not copied ({type(x).__name__}): {p}"); return
        if c := analysis_copy(volume, p):
            c = REPO / c; c.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(dst, c)
            g = REPO / c.relative_to(REPO).as_posix().replace("results_dec23/mbpo/runs", "data/mbpo_training").replace("results_dec23", "data")
            g.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(dst, g)  # small files that are committed to git
        done.append(p)
    if not dry:
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    print(f"{volume}: {len(entries)} files, {'would copy' if dry else 'copied'} {len(todo) if dry else len(done)}, {kept} checkpoints or large files left on Modal")
    return done, seen, kept


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dry", action="store_true"); a.add_argument("--root", default=str(REPO.parent / "results_all"))
    a = a.parse_args(); profile = os.environ.get("MODAL_PROFILE")
    if not profile:
        sys.exit("set the account first, e.g.  MODAL_PROFILE=yousha python3 scripts/sync_results.py")
    text = (REPO / "EXPERIMENTS.md").read_text() if (REPO / "EXPERIMENTS.md").exists() else ""
    new = []
    for v in VOLUMES:
        done, seen, _ = sync(profile, v, Path(a.root), a.dry)
        new += [(v, p) for p in done]
        names = {re.sub(r"_s\d+.*", "", s.split("/")[-1]) for s in seen if re.search(r"_s\d+", s)}
        tags = {m[1] for s in seen if (m := re.search(r"_k\d+_(\w+)$", s))}
        miss = sorted(n for n in names | tags if f"`{n}`" not in text)
        if miss:
            print(f"  NOT in EXPERIMENTS.md: {', '.join(miss)}")
    if new:
        log = REPO / "sync_log.csv"; first = not log.exists()
        with open(log, "a", newline="") as fh:
            w = csv.writer(fh)
            if first:
                w.writerow(["time", "account", "volume", "group", "files"])
            for (v, g), n in sorted(Counter((v, "/".join(p.split("/")[:2])) for v, p in new).items()):
                w.writerow([time.strftime("%Y-%m-%d %H:%M"), profile, v, g, n])


if __name__ == "__main__":
    main()
