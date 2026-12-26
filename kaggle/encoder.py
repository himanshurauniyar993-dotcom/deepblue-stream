# ===== Deep Blue encoder v3 (runs on Kaggle) =====
# Two ways to run it:
#   1) by hand: paste into ONE notebook cell (Kaggle Secrets HF_TOKEN, GH_TOKEN, GH_REPO must be attached), press Run
#   2) from the Admin page: the GitHub workflow "Run encoder on Kaggle" fills in the three values below and starts it
# Queue and schedule live in the private GitHub repo (data/queue.json, data/schedule.json).
# Live progress is written to the branch "status" of the same repo (progress.json) and shown in the Admin page.

import subprocess, os, json, shutil, time, base64, re
import requests
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

EMB_HF, EMB_GH, EMB_REPO = "__HF_TOKEN__", "__GH_TOKEN__", "__GH_REPO__"   # the workflow replaces these; keep them as they are for manual runs


def secret(name, embedded):
    if embedded and not embedded.startswith("__"):
        return embedded
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name, "")


HF_TOKEN = secret("HF_TOKEN", EMB_HF)
GH_TOKEN = secret("GH_TOKEN", EMB_GH)
GH_REPO = secret("GH_REPO", EMB_REPO)

DATASET = "jpingovernmen/watch-party-files"
QUEUE_REPO = "jpingovernmen/watch-queue"      # old private queue, imported once if the GitHub queue is missing
SEG = 4
COPY_TOP = False      # reuse the source as the top rung when it is already H.264 8-bit and light enough (no quality loss)
REDO = []            # e.g. ["ep01"] to rebuild an episode that is already ready
STATUS_BRANCH = "status"
BASE = "https://huggingface.co/datasets/" + DATASET + "/resolve/main/"
api = HfApi(token=HF_TOKEN)

GH_REPOAPI = "https://api.github.com/repos/" + GH_REPO
GH_API = GH_REPOAPI + "/contents/"
GH_H = {"Authorization": "Bearer " + GH_TOKEN, "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"}


# ---------- GitHub: queue, schedule, progress ----------
def gh_get(path, ref=None):
    r = requests.get(GH_API + path + (("?ref=" + ref) if ref else ""), headers=GH_H, timeout=30)
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    j = r.json()
    return json.loads(base64.b64decode(j["content"]).decode("utf-8")), j["sha"]


def gh_put(path, obj, msg, branch=None):
    data = base64.b64encode(json.dumps(obj, indent=1, ensure_ascii=False).encode("utf-8")).decode()
    for _ in range(4):
        _, sha = gh_get(path, branch)            # fresh sha right before writing
        body = {"message": msg, "content": data}
        if sha:
            body["sha"] = sha
        if branch:
            body["branch"] = branch
        r = requests.put(GH_API + path, headers=GH_H, json=body, timeout=30)
        if r.status_code in (200, 201):
            return
        if r.status_code in (409, 422):
            time.sleep(1.5)
            continue
        r.raise_for_status()
    raise RuntimeError("could not save " + path + " to GitHub")


def ensure_status_branch():
    if requests.get(GH_REPOAPI + "/git/ref/heads/" + STATUS_BRANCH, headers=GH_H, timeout=30).status_code == 200:
        return
    default = requests.get(GH_REPOAPI, headers=GH_H, timeout=30).json().get("default_branch", "main")
    sha = requests.get(GH_REPOAPI + "/git/ref/heads/" + default, headers=GH_H, timeout=30).json()["object"]["sha"]
    r = requests.post(GH_REPOAPI + "/git/refs", headers=GH_H, json={"ref": "refs/heads/" + STATUS_BRANCH, "sha": sha}, timeout=30)
    if r.status_code not in (200, 201, 422):
        r.raise_for_status()


class Progress:
    """What the Admin page shows: one entry per video of this run, with a stage and a percentage."""

    def __init__(self):
        self.items, self.state, self.message = [], "running", ""
        self.started, self.last, self.branch_ok = int(time.time() * 1000), 0.0, False

    def add(self, ep_id, title):
        self.items.append({"id": ep_id, "title": title, "stage": "waiting", "pct": 0, "note": ""})

    def set(self, ep_id, stage=None, pct=None, note=None, force=False):
        for it in self.items:
            if it["id"] == ep_id:
                if stage is not None and stage != it["stage"]:
                    it["stage"] = stage
                    force = True
                if pct is not None:
                    it["pct"] = round(pct, 1)
                if note is not None:
                    it["note"] = note
        self.push(force)

    def push(self, force=False):
        now = time.time()
        if not force and now - self.last < 6:
            return
        if force and now - self.last < 1.5:
            time.sleep(1.5)
        self.last = time.time()
        doc = {"state": self.state, "message": self.message, "started": self.started,
               "updated": int(self.last * 1000), "items": self.items}
        try:
            if not self.branch_ok:
                ensure_status_branch()
                self.branch_ok = True
            gh_put("progress.json", doc, "encoder progress", branch=STATUS_BRANCH)
        except Exception as e:
            print("  (progress not saved:", type(e).__name__, str(e)[:80] + ")")


# ---------- queue ----------
def load_queue():
    q, _ = gh_get("data/queue.json")
    if q is None:
        # first run after moving to GitHub: bring the old queue over from the private Hugging Face dataset
        try:
            p = hf_hub_download(QUEUE_REPO, "queue.json", repo_type="dataset", token=HF_TOKEN, force_download=True)
            q = json.load(open(p))
            print("Imported the old queue from Hugging Face:", len(q.get("episodes", [])), "episodes")
            gh_put("data/queue.json", q, "import queue from Hugging Face")
        except Exception as e:
            print("No old queue to import (" + type(e).__name__ + "), starting empty")
            q = {}
    q.setdefault("settings", {})
    q.setdefault("episodes", [])
    return q


def update_ep(ep_id, **fields):
    q = load_queue()                      # reload first so admin edits made meanwhile are not lost
    for e in q["episodes"]:
        if e["id"] == ep_id:
            e.update(fields)
    gh_put("data/queue.json", q, "encoder: " + ep_id)
    return q


def build_schedule(q):
    t = q["settings"].get("first_start")
    if not t:
        print("WARNING: no start time set in the Admin page, schedule not written")
        return []
    gap = q["settings"].get("gap", 0) * 1000
    eps = []
    ready = [e for e in q["episodes"] if e.get("status") == "ready"]
    order = q["settings"].get("playlist")
    if order:
        byid = {e["id"]: e for e in ready}
        ready = [byid[i] for i in order if i in byid]
    for e in ready:
        eps.append({"id": e["id"], "title": e.get("title", e["id"]), "start": t,
                    "duration": e["duration"], "playlist": BASE + e["id"] + "/index.m3u8", "status": "ready"})
        t += int(e["duration"] * 1000 + gap)
    if not eps:
        print("No ready episodes yet, schedule not changed")
        return []
    gh_put("data/schedule.json", {"loop": False, "episodes": eps}, "encoder: schedule")
    return eps


# ---------- download, probe, encode ----------
def download(url, dest, on_pct):
    with requests.get(url, stream=True, timeout=(30, 120), headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0.0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if time.time() - last > 1.0:
                    last = time.time()
                    on_pct(100.0 * got / total if total else None, str(got // 1048576) + " MB")
    on_pct(100.0, str(got // 1048576) + " MB")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    try:
        br = float(j["format"].get("bit_rate") or 0)        # total bits/s (video + audio)
    except Exception:
        br = 0
    try:
        dur = float(j["format"].get("duration") or 0)
    except Exception:
        dur = 0
    return v["codec_name"], v.get("pix_fmt"), int(v["width"]), int(v["height"]), br, dur


def hls_duration(m3u8):
    total = 0.0
    for line in open(m3u8):
        if line.startswith("#EXTINF"):
            total += float(line.split(":")[1].split(",")[0])
    return round(total, 3)


def run_ffmpeg(cmd, total_sec, on_pct):
    full = cmd[:1] + ["-progress", "pipe:1", "-nostats"] + cmd[1:]
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        line = line.strip()
        m = re.match(r"out_time_(?:us|ms)=(\d+)", line)
        if m:
            if total_sec:
                on_pct(min(99.0, int(m.group(1)) / 1e6 / total_sec * 100))
        elif line and "=" not in line:
            tail = (tail + [line])[-6:]
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + " | ".join(tail[-3:]))


def rung_spec(h):
    if h >= 900: return 22, 4500, "128k"     # crf, max video kbps, audio bitrate
    if h >= 600: return 23, 2200, "96k"
    if h >= 400: return 24, 1300, "96k"
    return 25, 800, "80k"


def copy_limit(h):
    if h >= 900: return 4.0e6
    if h >= 600: return 2.6e6
    return 1.5e6


def enc_args(crf, maxk, ab):
    return ["-c:v", "libx264", "-preset", "veryfast", "-profile:v", "high",
            "-crf", str(crf), "-maxrate", str(maxk) + "k", "-bufsize", str(maxk * 2) + "k",
            "-pix_fmt", "yuv420p", "-sc_threshold", "0",
            "-force_key_frames", "expr:gte(t,n_forced*" + str(SEG) + ")",
            "-c:a", "aac", "-b:a", ab, "-ac", "2"]


def seg_stats(d):
    """(biggest segment in bytes, average segment in bytes, longest segment in seconds) of one rung folder"""
    sizes = [os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".ts")]
    durs = [float(l.split(":")[1].split(",")[0]) for l in open(d + "/index.m3u8") if l.startswith("#EXTINF")]
    return (max(sizes) if sizes else 0, (sum(sizes) / len(sizes)) if sizes else 0, max(durs) if durs else 0)


def hls_args(ep_id, H, d):
    return ["-f", "hls", "-hls_time", str(SEG), "-hls_playlist_type", "vod",
            "-hls_base_url", BASE + ep_id + "/v" + str(H) + "/",
            "-hls_segment_filename", d + "/seg_%04d.ts", d + "/index.m3u8"]


def encode(src, ep_id, vcodec, pix, w, h, br, src_dur, on_pct):
    out = "out/" + ep_id
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    top = min(1080, h)
    heights = [top] + ([720] if top > 720 else [])
    copy_top = COPY_TOP and vcodec == "h264" and pix == "yuv420p" and top == h and 0 < br <= copy_limit(h)
    jobs = []
    for H in heights:
        if H == top and copy_top:
            jobs.append((H, "copy", 0, int(br * 1.15 / 1000) + 130, "128k"))
        else:
            crf, maxk, ab = rung_spec(H)
            jobs.append((H, "enc", crf, maxk, ab))
    print("  mode: LADDER", [(j[0], j[1]) for j in jobs], "(source", vcodec, pix, str(w) + "x" + str(h), str(round(br / 1e6, 1)) + " Mbps)")
    for j in jobs:
        os.makedirs(out + "/v" + str(j[0]))
    has_copy = any(j[1] == "copy" for j in jobs)

    for H, kind, crf, maxk, ab in jobs:
        if kind == "copy":
            run_ffmpeg(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "128k", "-ac", "2"] + hls_args(ep_id, H, out + "/v" + str(H)),
                       src_dur, lambda p: on_pct(p * 0.10))

    # A copied rung keeps the source's bitrate PEAKS. The average can look light while one scene makes a segment several times
    # bigger than the rest, and that segment stalls the player. Refuse such a copy and encode that rung instead.
    for k, (H, kind, crf, maxk, ab) in enumerate(jobs):
        if kind != "copy":
            continue
        d = out + "/v" + str(H)
        biggest, _, longest = seg_stats(d)
        limit = int(rung_spec(H)[1] * 1000 / 8 * SEG * 1.5)
        if biggest > limit or longest > SEG * 1.6:
            print("  copy of", str(H) + "p rejected: biggest segment", round(biggest / 1e6, 1), "MB (limit", str(round(limit / 1e6, 1)) + "), longest",
                  round(longest, 1), "s -> encoding that rung instead")
            shutil.rmtree(d)
            os.makedirs(d)
            c, m, a2 = rung_spec(H)
            jobs[k] = (H, "enc", c, m, a2)
    has_copy = any(j[1] == "copy" for j in jobs)

    enc_jobs = [j for j in jobs if j[1] == "enc"]
    if enc_jobs:
        n = len(enc_jobs)
        if n == 1:
            fc = "[0:v:0]scale=-2:" + str(enc_jobs[0][0]) + "[o0]"
        else:
            fc = "[0:v:0]split=" + str(n) + "".join("[s" + str(i) + "]" for i in range(n)) + ";"
            fc += ";".join("[s" + str(i) + "]scale=-2:" + str(enc_jobs[i][0]) + "[o" + str(i) + "]" for i in range(n))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-filter_complex", fc]
        for i, (H, kind, crf, maxk, ab) in enumerate(enc_jobs):
            cmd += ["-map", "[o" + str(i) + "]", "-map", "0:a:0?"] + enc_args(crf, maxk, ab) + hls_args(ep_id, H, out + "/v" + str(H))
        base = 10.0 if has_copy else 0.0
        run_ffmpeg(cmd, src_dur, lambda p: on_pct(base + p * (100.0 - base) / 100.0))

    master = ["#EXTM3U", "#EXT-X-VERSION:3"]
    for H, kind, crf, maxk, ab in jobs:
        wd = 2 * round(w * H / h / 2)
        master += ["#EXT-X-STREAM-INF:BANDWIDTH=%d,RESOLUTION=%dx%d" % ((maxk + 100) * 1000, wd, H),
                   BASE + ep_id + "/v" + str(H) + "/index.m3u8"]
    open(out + "/index.m3u8", "w").write("\n".join(master) + "\n")
    parts = []
    for H, kind, crf, maxk, ab in jobs:
        big, avg, _ = seg_stats(out + "/v" + str(H))
        parts.append(str(H) + "p" + (" copied" if kind == "copy" else "") + " avg " + str(round(avg / 1e6, 1)) + " max " + str(round(big / 1e6, 1)) + " MB")
    return hls_duration(out + "/v" + str(top) + "/index.m3u8"), "; ".join(parts)


def make_thumb(src, dur, dest):
    # a representative frame a few seconds in (the very first frame is often black); falls back to a plain frame
    t = max(1.0, min(8.0, dur * 0.05)) if dur else 0.0
    if os.path.exists(dest):
        os.remove(dest)
    for vf in ("thumbnail=60,scale=480:-2", "scale=480:-2"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", src, "-vf", vf,
                        "-frames:v", "1", "-q:v", "4", dest], check=True)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:    # ffmpeg can finish "successfully" without writing a picture
            return
    raise RuntimeError("could not make a preview picture")


# ---------- upload to Hugging Face in batches (so progress can be shown) ----------
def upload_episode(ep_id, out, on_pct):
    try:
        api.delete_folder(ep_id, repo_id=DATASET, repo_type="dataset", commit_message="replace " + ep_id)
    except Exception as e:
        print("  (no old folder to replace:", type(e).__name__ + ")")
    files = [os.path.join(r, n) for r, _, ns in os.walk(out) for n in ns]
    rel = lambda p: ep_id + "/" + os.path.relpath(p, out).replace(os.sep, "/")
    segs = sorted(f for f in files if f.endswith(".ts"))
    rest = sorted(f for f in files if not f.endswith(".ts"))     # playlists and preview last: the player never sees a playlist without its segments
    batches = [segs[i:i + 150] for i in range(0, len(segs), 150)] + ([rest] if rest else [])
    done = 0
    for b in batches:
        ops = [CommitOperationAdd(path_in_repo=rel(f), path_or_fileobj=f) for f in b]
        for attempt in range(3):
            try:
                api.create_commit(repo_id=DATASET, repo_type="dataset", operations=ops, commit_message="add " + ep_id)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        done += len(b)
        on_pct(100.0 * done / len(files))


def get_text(u):
    r = requests.get(u, timeout=30)
    r.raise_for_status()
    return r.text


def backfill_previews(prog, limit=60):
    """Videos encoded earlier have no preview picture: make one from their second segment (small download)."""
    try:
        folders = [x.path for x in api.list_repo_tree(DATASET, repo_type="dataset") if x.__class__.__name__ == "RepoFolder"][:limit]
    except Exception as e:
        print("  (could not list the library:", type(e).__name__ + ")")
        return 0
    ops = []
    for f in folders:
        try:
            if api.file_exists(DATASET, f + "/thumb.jpg", repo_type="dataset"):
                continue
            url = BASE + f + "/index.m3u8"
            txt = get_text(url)
            if "#EXT-X-STREAM-INF" in txt:
                lines = [l.strip() for l in txt.split("\n")]
                url = next(lines[i + 1] for i, l in enumerate(lines) if l.startswith("#EXT-X-STREAM-INF"))   # first rung = best quality
                txt = get_text(url)
            segs = [l.strip() for l in txt.split("\n") if l.strip() and not l.startswith("#")]
            if not segs:
                continue
            seg = requests.get(segs[1] if len(segs) > 1 else segs[0], timeout=60)
            seg.raise_for_status()
            os.makedirs("tmp_prev", exist_ok=True)
            ts, jpg = "tmp_prev/" + f + ".ts", "tmp_prev/" + f + ".jpg"
            open(ts, "wb").write(seg.content)
            make_thumb(ts, 0, jpg)
            ops.append(CommitOperationAdd(path_in_repo=f + "/thumb.jpg", path_or_fileobj=jpg))
            prog.message = "Making preview pictures (" + str(len(ops)) + ")"
            prog.push()
        except Exception as e:
            print("  (no preview for", f, "-", type(e).__name__ + ")")
    if ops:
        api.create_commit(repo_id=DATASET, repo_type="dataset", operations=ops, commit_message="add preview pictures")
    shutil.rmtree("tmp_prev", ignore_errors=True)
    return len(ops)


# ---------- main ----------
def process(ep, prog):
    ep_id = ep["id"]
    src = ep_id + "_src.mkv"
    try:
        if ep.get("status") != "processing" and ep_id not in REDO and not ep.get("redo"):
            try:
                exists = api.file_exists(DATASET, ep_id + "/index.m3u8", repo_type="dataset")
            except Exception:
                exists = False
            if exists:
                raise RuntimeError("A video called " + ep_id + " already exists in the library. Remove this queue item and add the video again.")
        update_ep(ep_id, status="processing", error=None)
        prog.set(ep_id, "downloading", 0, "")
        download(ep["url"], src, lambda p, note=None: prog.set(ep_id, pct=p if p is not None else 0, note=note or ""))
        prog.set(ep_id, "analyzing", 0, "")
        vcodec, pix, w, h, br, src_dur = probe(src)
        prog.set(ep_id, "encoding", 0, str(h) + "p source")
        dur, stats = encode(src, ep_id, vcodec, pix, w, h, br, src_dur, lambda p: prog.set(ep_id, pct=p))
        print("  segments:", stats)
        out = "out/" + ep_id
        try:
            make_thumb(src, src_dur, out + "/thumb.jpg")
        except Exception as e:
            print("  (no preview picture:", type(e).__name__ + ")")
        prog.set(ep_id, "uploading", 0, stats)
        upload_episode(ep_id, out, lambda p: prog.set(ep_id, pct=p))
        prog.set(ep_id, "finishing", 100, "")
        q = update_ep(ep_id, status="ready", duration=dur, error=None, redo=False)
        build_schedule(q)
        prog.set(ep_id, "ready", 100, str(round(dur / 60, 1)) + " min", force=True)
        print("  READY, minutes:", round(dur / 60, 1))
        return True
    except Exception as e:
        print("  FAILED:", e)
        prog.set(ep_id, "failed", None, str(e)[:120], force=True)
        try:
            update_ep(ep_id, status="failed", error=str(e)[:150])
        except Exception:
            pass
        return False
    finally:
        shutil.rmtree("out/" + ep_id, ignore_errors=True)
        if os.path.exists(src):
            os.remove(src)


def main():
    if not (HF_TOKEN and GH_TOKEN and GH_REPO):
        raise SystemExit("Missing HF_TOKEN, GH_TOKEN or GH_REPO (Kaggle Secrets, or the GitHub workflow secrets).")
    prog = Progress()
    try:
        q = load_queue()
        todo = [e for e in q["episodes"] if e.get("status") in ("queued", "failed", "processing") or e["id"] in REDO]
        for e in todo:
            prog.add(e["id"], e.get("title") or e["id"])
        prog.message = "Encoding " + str(len(todo)) + " video(s)" if todo else "Nothing to encode"
        prog.push(force=True)
        print("To do:", [e["id"] for e in todo] if todo else "nothing")
        ok = 0
        for e in todo:
            print("==", e["id"], "==")
            ok += 1 if process(e, prog) else 0
        made = backfill_previews(prog)
        prog.state = "done"
        prog.message = (str(ok) + " ready" + (", " + str(len(todo) - ok) + " failed" if len(todo) > ok else "") if todo else "Nothing to encode") \
            + (", " + str(made) + " preview pictures added" if made else "")
        prog.push(force=True)
        build_schedule(load_queue())
        print("DONE")
    except Exception as e:
        prog.state, prog.message = "error", str(e)[:200]
        prog.push(force=True)
        raise


if __name__ == "__main__":
    main()
