"""Scores every team's latest code and writes the leaderboard website into <site_dir>.
Run by .github/workflows/leaderboard.yml; see leaderboard/README.md.

    python leaderboard/score.py <site_dir>                 # everything on this machine
    python leaderboard/score.py plan <state_dir>           # the workflow runs these three stages instead
    python leaderboard/score.py shard <state_dir> <i> <n>
    python leaderboard/score.py finish <state_dir> <site_dir>

Env: TEAM_REPOS_TOKEN      read access to the private team repos
     PREVIOUS_RESULTS_URL  the last published results.json, so only new (planner, scene) pairs are run
     LEADERBOARD_UNSAFE_NO_DOCKER=1   local testing only: student code runs unsandboxed
"""

import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import jinja2

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "leaderboard"
TEAMS = json.loads((HERE / "teams.json").read_text())   # {"team_1": {"kind": "scenes"|"planner", "repo": "owner/name"}}
UNSAFE = os.environ.get("LEADERBOARD_UNSAFE_NO_DOCKER") == "1"
IMAGE = "adc-leaderboard"
RUN_TIMEOUT_S = 600
IGNORE = shutil.ignore_patterns(".git", ".github", "training", "results", "frames", "venv", "__pycache__",
                                "tutorial_images", "*.md")


# ---------------------------------------------------------------------------
# Team code
# ---------------------------------------------------------------------------
def fetch(team: str, info: dict, dest: Path, want: Optional[str] = None):
    """Clone the team's repo (at commit `want`, else the latest) into dest. Returns the commit id, or None."""
    token = os.environ.get("TEAM_REPOS_TOKEN")
    auth = f"x-access-token:{token}@" if token else ""
    p = subprocess.run(["git", "clone", "--quiet", "--depth", "1", f"https://{auth}github.com/{info['repo']}.git",
                        str(dest)], capture_output=True)
    if not p.returncode and want:                        # a newer upload arrived since the plan job: go back
        subprocess.run(["git", "-C", str(dest), "fetch", "--quiet", "--depth", "1", "origin", want], capture_output=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", want], capture_output=True)
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True)
    if p.returncode or sha.returncode or (want and sha.stdout.strip() != want):   # no access, or an empty repo
        print(f"{team}: nothing to score in {info['repo']}")
        return None
    shutil.rmtree(dest / ".git")                         # the clone URL holds the token
    return sha.stdout.strip()


def prepare(kind: str, d: Path):
    """Check the layout of a team's code; returns an error message or None."""
    if kind == "scenes":
        return None if (d / "scenes.py").exists() else "scenes.py not found at the top of the repo"
    if not (d / "planner.py").exists():
        inner = [p for p in d.iterdir() if p.is_dir() and (p / "planner.py").exists()]
        if len(inner) != 1:
            return "planner.py not found at the top of the repo"
        for p in inner[0].iterdir():                     # the team uploaded the folder, not its contents
            p.rename(d / p.name)
    (d / "__init__.py").touch()
    return None


# ---------------------------------------------------------------------------
# Running student code in the sandbox
# ---------------------------------------------------------------------------
@functools.cache
def build_image():
    subprocess.run(["docker", "build", "-t", IMAGE, str(HERE)], check=True)


def run_job(args, subs=(), out: Optional[Path] = None):
    """Copy the project + the given team code into a temp dir, run runner.py there, return its JSON."""
    ws = Path(tempfile.mkdtemp(prefix="adc_"))
    try:
        shutil.copytree(ROOT, ws, dirs_exist_ok=True, ignore=IGNORE)
        ws.chmod(0o755)                                  # readable by the sandbox user
        for s in subs:
            if s["kind"] == "planner":
                shutil.copytree(s["dir"], ws / "planners" / s["team"])
            else:
                shutil.copy(s["dir"] / "scenes.py", ws / "scenarios" / f"upload_{s['team']}.py")
        cmd = ["python", "leaderboard/runner.py", *args]
        if out:                                          # the video goes to out/video.mp4
            out.chmod(0o777)
            cmd.append(str(out / "video.mp4") if UNSAFE else "/out/video.mp4")
        if UNSAFE:
            cmd[0] = sys.executable
        else:
            cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "2g", "--cpus", "1",
                   "--pids-limit", "256", "--user", "65534", "--read-only", "--tmpfs", "/tmp",
                   *(["-v", f"{out}:/out"] if out else []),
                   "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{ws}:/work:ro", "-w", "/work",
                   IMAGE, "timeout", str(RUN_TIMEOUT_S), *cmd]
        env = {k: v for k, v in os.environ.items() if k != "TEAM_REPOS_TOKEN"}
        try:
            p = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True, timeout=RUN_TIMEOUT_S + 60)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"timed out after {RUN_TIMEOUT_S} s")
        if p.returncode:
            raise RuntimeError("\n".join((p.stderr or p.stdout or f"exit code {p.returncode}").strip().splitlines()[-3:]))
        return json.loads(p.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def safe_run(args, subs=(), out: Optional[Path] = None):
    try:
        return run_job(args, subs, out)
    except Exception as e:
        return {"score": 0.0, "error": str(e)}


PRACTICE = "student_scenario"      # scenarios/student_scenario.py: shown to everyone, not in the official test set


def core_version() -> str:
    """Changes whenever the simulator or the scoring changes, which invalidates every old result."""
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("simulator/*.py"), *ROOT.glob("scenarios/*.py"), *ROOT.glob("planners/*.py"),
                     HERE / "runner.py", HERE / "Dockerfile"]):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def previous_results(core: str) -> dict:
    url = os.environ.get("PREVIOUS_RESULTS_URL")
    try:
        old = json.load(urllib.request.urlopen(url, timeout=30)) if url else {}
    except Exception as e:
        print(f"no previous results ({e}); scoring everything")
        old = {}
    return old if old.get("core") == core else {"core": core, "lists": {}, "runs": {}}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# A run has three stages, so the planner simulations can be spread over many GitHub machines:
#   plan   fetch the team code, list the scenes, run the baseline, write state.json with the planner runs to do
#   shard  (on each machine) fetch the same commits again and run every n-th planner run
#   finish merge the shard results, write the website
# Results are keyed "<planner>|<scene source>/<scene>", e.g. "team_7@abc1234|team_3@def5678/fallen_tree".
MAX_SHARDS = 10
MAX_VIDEO_BYTES = 50_000_000
HARDEST, HARDEST_SHOWN = "Hardest scenes (lowest score by any planner)", 4
# Videos: every scene is also run once with the leading planner (from the previous update) and saved as a video.
# results.json keeps "videos": {"<leader>|<source>/<scene>": result}; the files live on the site under videos/.


def load_teams(work: Path, shas: Optional[dict] = None) -> dict:
    subs = {}
    for team, info in TEAMS.items():
        if shas is not None and team not in shas:
            continue
        d = work / team
        sha = fetch(team, info, d, shas[team] if shas else None)
        if sha and any(not p.name.lower().startswith("readme") for p in d.iterdir()):   # not just our README
            subs[team] = dict(team=team, kind=info["kind"], dir=d, sha=sha, key=f"{team}@{sha[:7]}",
                              error=prepare(info["kind"], d))
    return subs


def video_name(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16] + ".mp4"      # scene names are student input


def run_keys(keys: list, subs: dict, video_dir: Optional[Path] = None) -> dict:
    """Runs the given results in parallel on this machine. With video_dir, also saves each run's video there."""
    def one(k):
        planner, source = k.split("|")
        source, scene = source.split("/", 1)
        p, s = planner.split("@")[0], source.split("@")[0]
        args = [p, f"upload_{s}" if "@" in source else source, scene]
        team_code = [subs[t] for t in (p, s) if t in subs]
        if video_dir is None:
            return safe_run(["run", *args], team_code)
        out = Path(tempfile.mkdtemp(prefix="adc_video_"))
        try:
            r = safe_run(["video", *args], team_code, out)
            f = out / "video.mp4"
            if not r.get("error") and (not f.is_file() or f.is_symlink() or f.stat().st_size > MAX_VIDEO_BYTES):
                r = {"score": 0.0, "error": "no video was written"}
            if not r.get("error"):
                shutil.move(f, video_dir / video_name(k))
            return r
        finally:
            shutil.rmtree(out, ignore_errors=True)
    if keys and not UNSAFE:
        build_image()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return dict(zip(keys, pool.map(one, keys)))


def needed_teams(keys) -> set:
    return {part.split("@")[0] for k in keys for part in k.replace("/", "|").split("|") if "@" in part}


def layout(st: dict):
    """subs, scenes, planners and valid scenes, rebuilt from state.json."""
    subs = {t: dict(team=t, kind=TEAMS[t]["kind"], sha=sha, key=f"{t}@{sha[:7]}", error=st["errors"].get(t))
            for t, sha in st["shas"].items()}
    scenes = [("example", None, n) for n in st["lists"]["example"]] + [(PRACTICE, None, n) for n in st["lists"][PRACTICE]]
    for s in subs.values():
        if s["kind"] == "scenes" and not s["error"]:
            scenes += [(s["key"], s, n) for n in st["lists"][s["key"]]]
    planners = [("baseline", None)] + [(s["key"], s) for s in subs.values() if s["kind"] == "planner" and not s["error"]]
    valid = [s for s in scenes if is_valid(st["runs"].get(f"baseline|{s[0]}/{s[2]}"))]
    return subs, scenes, planners, valid


def plan(state_dir: Path) -> dict:
    core = core_version()
    cache = previous_results(core)
    before = hashlib.sha256(json.dumps(cache, sort_keys=True).encode()).hexdigest()
    work = Path(tempfile.mkdtemp(prefix="adc_teams_"))
    subs = load_teams(work)

    lists = {}
    def scene_list(key, args, sub_list):
        if key not in cache["lists"]:
            if not UNSAFE:
                build_image()
            cache["lists"][key] = safe_run(args, sub_list)
        lists[key] = cache["lists"][key]
        return lists[key]

    for module in ("example", PRACTICE):
        if isinstance(scene_list(module, ["list", module], []), dict):
            raise SystemExit(f"cannot list the {module} scenes: {lists[module]['error']}")
    for s in subs.values():
        if s["kind"] == "scenes" and not s["error"]:
            names = scene_list(s["key"], ["list", f"upload_{s['team']}"], [s])
            if isinstance(names, dict):
                s["error"] = names["error"]

    st: dict = dict(core=core, before=before, lists=lists, runs={},
              shas={t: s["sha"] for t, s in subs.items()}, errors={t: s["error"] for t, s in subs.items()})
    _, scenes, planners, _ = layout(st)
    base = [f"baseline|{s[0]}/{s[2]}" for s in scenes]   # baseline first: it decides which scenes are valid
    new = [k for k in base if k not in cache["runs"]]
    cache["runs"].update(run_keys(new, subs))
    st["runs"] = {k: cache["runs"][k] for k in base}
    shutil.rmtree(work, ignore_errors=True)

    _, scenes, planners, valid = layout(st)
    for k in (f"{p[0]}|{s[0]}/{s[2]}" for p in planners[1:] for s in valid):
        st["runs"][k] = cache["runs"].get(k)
    st["todo"] = [k for k, v in st["runs"].items() if v is None]
    st["baseline_runs"] = len(new)
    leader = cache.get("leader") if cache.get("leader") in [p[0] for p in planners] else None
    st["leader"] = leader
    st["videos"] = {f"{leader}|{s[0]}/{s[2]}": cache.get("videos", {}).get(f"{leader}|{s[0]}/{s[2]}")
                    for s in scenes} if leader else {}
    st["video_todo"] = [k for k, v in st["videos"].items() if v is None]
    st["site_url"] = os.environ.get("PREVIOUS_RESULTS_URL", "").rsplit("/", 1)[0] + "/"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(json.dumps(st))
    jobs = len(st["todo"]) + len(st["video_todo"])
    shards = list(range(min(MAX_SHARDS, -(-jobs // 4))))   # >= about 4 runs per 4-CPU machine
    output(shards=json.dumps(shards))
    print(f"plan: {len(new)} baseline runs done, {len(st['todo'])} planner runs and "
          f"{len(st['video_todo'])} videos over {len(shards)} machines")
    return st


def shard(state_dir: Path, i: int, n: int) -> None:
    st = json.loads((state_dir / "state.json").read_text())
    mine, videos = st["todo"][i::n], st["video_todo"][i::n]
    work = Path(tempfile.mkdtemp(prefix="adc_teams_"))
    subs = load_teams(work, {t: sha for t, sha in st["shas"].items() if t in needed_teams(mine + videos)})
    mine = [k for k in mine if needed_teams([k]) <= subs.keys()]   # a team repo we can't fetch: retried next run
    videos = [k for k in videos if needed_teams([k]) <= subs.keys()]
    (state_dir / "videos").mkdir(exist_ok=True)
    runs = run_keys(mine, subs)                  # one after the other, so the plan() timings stay fair
    made = run_keys(videos, subs, state_dir / "videos")
    (state_dir / f"shard-{i}.json").write_text(json.dumps({"runs": runs, "videos": made}))
    shutil.rmtree(work, ignore_errors=True)
    print(f"shard {i}/{n}: ran {len(mine)} simulations and {len(videos)} videos")


def finish(state_dir: Path, site: Path) -> bool:
    st = json.loads((state_dir / "state.json").read_text())
    for f in state_dir.glob("shard-*.json"):
        shard_out = json.loads(f.read_text())
        st["runs"].update(shard_out["runs"])
        st["videos"].update(shard_out["videos"])
    missing = [k for k, v in st["runs"].items() if v is None]   # a machine failed: scored again next run
    data = {"core": st["core"], "lists": st["lists"], "runs": {k: v for k, v in st["runs"].items() if v is not None},
            "status": {t: [sha, st["errors"][t]] for t, sha in st["shas"].items()}}
    for k in missing:
        st["runs"][k] = {"score": 0.0, "error": "not scored yet: retried in the next update"}
    subs, scenes, planners, valid = layout(st)
    counted = [s for s in valid if s[0] != PRACTICE]
    totals = {p: sum(st["runs"][f"{p}|{s[0]}/{s[2]}"]["score"] for s in counted) for p, _ in planners[1:]}
    data["leader"] = max(totals, key=totals.__getitem__) if totals else None   # the next update makes its videos
    data["videos"] = {k: v for k, v in st["videos"].items() if v is not None}
    # GitHub Pages silently drops deploys when there are too many, so the workflow deploys only on a change.
    changed = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != st["before"]
    site.mkdir(parents=True, exist_ok=True)
    if changed:                                  # a deploy replaces the whole site: bring the older videos along
        (site / "videos").mkdir(exist_ok=True)
        for k, v in list(data["videos"].items()):
            new, dest = state_dir / "videos" / video_name(k), site / "videos" / video_name(k)
            if v.get("error") or dest.exists():
                continue
            try:
                if new.exists():
                    shutil.copy(new, dest)
                else:
                    with urllib.request.urlopen(st["site_url"] + "videos/" + video_name(k), timeout=60) as r:
                        dest.write_bytes(r.read())
            except Exception as e:
                print(f"video {k} lost ({e}); made again in the next update")
                del data["videos"][k]
    (site / "results.json").write_text(json.dumps(data))
    (site / "index.html").write_text(render(subs, scenes, valid, planners, st["runs"]))
    (site / "videos.html").write_text(render_videos(subs, scenes, st, data["videos"]))
    output(changed=str(changed).lower())
    print(f"{len(valid)} valid scenes, {len(planners) - 1} planner teams, {len(missing)} missing; changed={changed}")
    return changed


def output(**values) -> None:
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{k}={v}\n" for k, v in values.items())


def score(site: Path) -> int:
    """All three stages on this machine (used by the test). Returns how many simulations were run."""
    state_dir = Path(tempfile.mkdtemp(prefix="adc_state_"))
    st = plan(state_dir)
    shard(state_dir, 0, 1)
    finish(state_dir, site)
    return st["baseline_runs"] + len(st["todo"]) + len(st["video_todo"])


def is_valid(r) -> bool:
    """A scene counts only if the baseline reaches the goal without collision or leaving the road."""
    return bool(r and r.get("completed") and not r.get("collision") and not r.get("road_departure"))


def render_videos(subs, scenes, st, videos) -> str:
    leader = st["leader"]
    _, _, planners, valid = layout(st)
    worst = {f"{s[0]}/{s[2]}": min(st["runs"][f"{p}|{s[0]}/{s[2]}"]["score"] for p, _ in planners[1:])
             for s in valid if s[0] != PRACTICE} if len(planners) > 1 else {}
    hardest = sorted([s for s in valid if f"{s[0]}/{s[2]}" in worst],
                     key=lambda s: worst[f"{s[0]}/{s[2]}"])[:HARDEST_SHOWN]
    groups: dict = {}
    for skey, ssub, n in hardest + scenes:
        k = f"{leader}|{skey}/{n}"
        group = ssub["team"] if ssub else "Practice scene (not counted)" if skey == PRACTICE else "Baseline scenes"
        if len(groups.get(HARDEST, [])) < len(hardest):
            group = HARDEST
        groups.setdefault(group, []).append({
            "name": n, "file": video_name(k), "result": videos.get(k),
            "valid": is_valid(st["runs"].get(f"baseline|{skey}/{n}")),
            "team": ssub["team"] if ssub else None, "worst": worst.get(f"{skey}/{n}")})
    return jinja2.Environment(autoescape=True).from_string(VIDEO_PAGE).render(
        style=STYLE, leader=leader.replace("@", " ") if leader else None, groups=groups, hardest=HARDEST)


def render(subs, scenes, valid, planners, runs) -> str:
    def name(sub):
        return f"{sub['team']} ({sub['sha'][:7]})" if sub else "baseline (reference)"

    shown, valid = valid, [s for s in valid if s[0] != PRACTICE]   # practice scenes are shown but never counted
    planner_rows = []
    for pkey, psub in planners:
        cells = [runs[f"{pkey}|{s[0]}/{s[2]}"] for s in valid]
        ms = [c["plan_ms_avg"] for c in cells if "plan_ms_avg" in c]
        planner_rows.append(dict(name=name(psub), reference=not psub, count=len(cells),
                                 cells=[runs[f"{pkey}|{s[0]}/{s[2]}"] for s in shown],
                                 total=sum(c["score"] for c in cells), ms=max(ms) if ms else None,
                                 goals=sum(bool(c.get("completed")) for c in cells),
                                 crashes=sum(bool(c.get("collision") or c.get("road_departure")) for c in cells)))
    planner_rows.sort(key=lambda r: -r["total"])

    scene_rows = {}
    for skey, ssub, n in scenes:
        baseline = runs[f"baseline|{skey}/{n}"]
        scores = [runs[f"{p}|{skey}/{n}"]["score"] for p, _ in planners[1:]] if is_valid(baseline) else []
        if not is_valid(baseline):
            score = 0.0
        else:
            score = 100 - sum(scores) / len(scores) if scores else None   # None: no planner teams yet
        row = scene_rows.setdefault(skey if ssub else "baseline", dict(name=name(ssub), reference=not ssub, scenes=[]))
        row["scenes"].append(dict(name=n, valid=is_valid(baseline), score=score,
                                  why=baseline.get("error") or baseline.get("end_reason")))
    for row in scene_rows.values():
        known = [i["score"] for i in row["scenes"] if i["score"] is not None]
        row["total"] = sum(known) / len(known) if known else None
    scene_rows = sorted(scene_rows.values(), key=lambda r: -(r["total"] or 0))

    status = [dict(team=t, kind=i["kind"], repo=i["repo"], sha=subs[t]["sha"][:7] if t in subs else "",
                   error=subs[t]["error"] if t in subs else "no code uploaded yet") for t, i in TEAMS.items()]
    return jinja2.Environment(autoescape=True).from_string(PAGE).render(
        style=STYLE, valid=valid, shown=shown, practice=PRACTICE, planner_rows=planner_rows, scene_rows=scene_rows, status=status,
        repo=os.environ.get("GITHUB_REPOSITORY"), updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))


STYLE = """<style>
:root{--bg:#f4f6fa;--card:#fff;--ink:#14181f;--muted:#5d6675;--line:#e3e7ee;--accent:#2f6fed;--bad:#c62828;
 --hero1:#14213d;--hero2:#2f6fed;--heat-l:88%;--heat-s:75%;--gold:#e9b824;--silver:#a7b0bc;--bronze:#c98a52}
@media (prefers-color-scheme:dark){:root{--bg:#0f131a;--card:#171c25;--ink:#e8ecf2;--muted:#98a2b3;--line:#273041;
 --accent:#6b9bff;--bad:#ff6b6b;--hero1:#0b1220;--hero2:#1d3c8a;--heat-l:30%;--heat-s:55%}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
.wrap{max-width:1180px;margin:0 auto;padding:0 16px}
a{color:var(--accent)}
header{background:linear-gradient(120deg,var(--hero1),var(--hero2));color:#fff;padding:36px 0 28px}
header h1{margin:4px 0 6px;font-size:clamp(26px,4vw,38px);letter-spacing:-.02em}
.eyebrow{margin:0;text-transform:uppercase;letter-spacing:.12em;font-size:12px;opacity:.75}
.sub{margin:0;opacity:.8}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:22px 0 18px}
.stats div{background:rgba(255,255,255,.12);border-radius:12px;padding:10px 16px;min-width:130px}
.stats b{display:block;font-size:26px;line-height:1.1}.stats span{font-size:13px;opacity:.8}
nav{display:flex;gap:6px;flex-wrap:wrap}
nav a{color:#fff;text-decoration:none;font-size:14px;padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.14)}
nav a:hover{background:rgba(255,255,255,.26)}
section{margin:28px 0}
h2{margin:0 0 4px;font-size:22px}
.lead{margin:0 0 14px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.scroll{overflow-x:auto}
table{border-collapse:separate;border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:center;white-space:nowrap}
tr:last-child td{border-bottom:0}
th{font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;vertical-align:bottom}
th.scene{text-transform:none;letter-spacing:0;white-space:normal;min-width:84px;max-width:110px;font-size:12px}
th.scene small{display:block;font-weight:400;opacity:.8}
.l{text-align:left}
.sticky{position:sticky;left:0;background:var(--card);z-index:1}
.rank{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;font-weight:700;font-size:13px;background:var(--line)}
.r1{background:var(--gold);color:#3a2a00}.r2{background:var(--silver);color:#1e2329}.r3{background:var(--bronze);color:#2e1a07}
.team{font-weight:600}.team small{display:block;font-weight:400;color:var(--muted);font-family:ui-monospace,monospace;font-size:12px}
.ref td{color:var(--muted);background:repeating-linear-gradient(135deg,transparent 0 8px,rgba(127,127,127,.05) 8px 16px)}
.ref .sticky{background:var(--card)}
.total{min-width:150px;text-align:left}.total b{font-size:17px}.total span{color:var(--muted);font-size:12px}
.bar{height:6px;border-radius:3px;background:var(--line);margin-top:4px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}
.heat{background:hsl(calc(var(--s) * 1.2) var(--heat-s) var(--heat-l));font-weight:600;border-left:2px solid var(--card)}
.x{color:var(--bad);font-weight:700}
.bad{color:var(--bad)}
.legend{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;margin:10px 2px 0}
.legend i{width:120px;height:8px;border-radius:4px;background:linear-gradient(90deg,hsl(0 var(--heat-s) var(--heat-l)),hsl(60 var(--heat-s) var(--heat-l)),hsl(120 var(--heat-s) var(--heat-l)))}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-flex;gap:8px;align-items:center;border-radius:999px;padding:3px 4px 3px 12px;font-size:13px;border:1px solid var(--line);background:var(--bg)}
.chip b{border-radius:999px;padding:1px 9px;min-width:44px;text-align:center}
.chip.invalid{border-color:var(--bad);color:var(--bad)}.chip.invalid b{background:transparent}
.empty{padding:22px;text-align:center;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.st{padding:12px 14px}.st .top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.tag{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;border-radius:6px;padding:2px 7px;background:var(--line);color:var(--muted)}
.ok{color:#1f8a4c;font-size:13px}.st pre{margin:6px 0 0;white-space:pre-wrap;font-size:12px;color:var(--bad);max-height:7.5em;overflow:auto}
.st code{font-size:12px;color:var(--muted)}.wait{color:var(--muted);font-size:13px}
footer{color:var(--muted);font-size:13px;padding:10px 0 40px}
@media (max-width:600px){header{padding:24px 0 20px}.stats div{min-width:0;flex:1}th,td{padding:7px 6px}}
</style>
"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60"><title>Driving Challenge Leaderboard</title>
{{ style|safe }}</head><body>
<header><div class="wrap">
  <p class="eyebrow">Final project leaderboard</p>
  <h1>Autonomous Driving Challenge</h1>
  <p class="sub">Scores last changed {{ updated }} · new uploads are scored within about 5 minutes; this page reloads every minute</p>
  <div class="stats">
    <div><b>{{ valid|length }}</b><span>scenes in the test set</span></div>
    <div><b>{{ planner_rows|length - 1 }}</b><span>planning teams scored</span></div>
    <div><b>{{ scene_rows|rejectattr('reference')|list|length }}</b><span>scene teams scored</span></div>
  </div>
  <nav><a href="#planning">Trajectory Planning</a><a href="#scenes">Scene Generation</a><a href="#status">Team status</a><a href="videos.html">Simulation videos</a>
  {% if repo %}<a href="https://github.com/{{ repo }}#7-submitting-your-code-and-the-leaderboard">Rules &amp; how to submit</a>{% endif %}</nav>
</div></header>

<main class="wrap">
<section id="planning">
  <h2>AV Trajectory Planning</h2>
  <p class="lead">Total score over every scene in the test set, 100 points each. The baseline scenes come with the project; practice scenes don't count toward the total. ✕ = collision or left the road. Hover over a score to see how the run ended.</p>
  <div class="card scroll"><table>
    <tr><th class="sticky">#</th><th class="l sticky" style="left:48px">Team</th><th class="l">Total</th><th>Goals</th><th>Crashes</th><th title="Average time per plan() call; must stay under about 50 ms">plan() ms</th>
    {% for s in shown %}<th class="scene">{{ s[2]|replace('_', ' ') }}<small>{{ s[1].team if s[1] else 'practice, not counted' if s[0] == practice else 'baseline' }}</small></th>{% endfor %}</tr>
    {% set ns = namespace(rank=0) %}
    {% for r in planner_rows %}{% if not r.reference %}{% set ns.rank = ns.rank + 1 %}{% endif %}
    <tr class="{{ 'ref' if r.reference }}">
      <td class="sticky">{% if r.reference %}–{% else %}<span class="rank r{{ ns.rank }}">{{ ns.rank }}</span>{% endif %}</td>
      <td class="l sticky team" style="left:48px">{{ r.name.split(' ')[0] }}<small>{{ 'reference' if r.reference else r.name.split(' ')[1][1:-1] }}</small></td>
      <td class="total"><b>{{ '%.1f'|format(r.total) }}</b> <span>/ {{ 100 * valid|length }}</span>
        <div class="bar"><i style="width:{{ (100 * r.total / (100 * valid|length)) if valid else 0 }}%"></i></div></td>
      <td>{{ r.goals }}/{{ r.count }}</td>
      <td class="{{ 'bad' if r.crashes }}">{{ r.crashes }}</td>
      <td class="{{ 'bad' if r.ms and r.ms > 50 }}">{{ '%.1f'|format(r.ms) if r.ms is not none else '–' }}</td>
      {% for c in r.cells %}<td class="heat" style="--s:{{ c.score }}" title="{{ c.error or c.end_reason }}">{% if c.error or c.collision or c.road_departure %}<span class="x">✕</span> {% endif %}{{ '%.0f'|format(c.score) }}</td>{% endfor %}
    </tr>{% endfor %}
  </table>
  {% if planner_rows|length == 1 %}<p class="empty">No planning team has uploaded code yet. The baseline is shown for reference.</p>{% endif %}
  </div>
  <div class="legend">0 <i></i> 100 points</div>
</section>

<section id="scenes">
  <h2>LLM-based Traffic Scene Generation</h2>
  <p class="lead">Scene score = 100 − the planning teams' average on it, so harder scenes score higher. A scene the baseline can't solve is invalid and scores 0. Team score = average of its scenes. The baseline row shows the scenes that come with the project, for comparison; it is not ranked.</p>
  <div class="card scroll"><table>
    <tr><th>#</th><th class="l">Team</th><th class="l">Team score</th><th class="l">Scenes</th></tr>
    {% set ns.rank = 0 %}
    {% for r in scene_rows %}{% if not r.reference %}{% set ns.rank = ns.rank + 1 %}{% endif %}<tr class="{{ 'ref' if r.reference }}">
      <td>{% if r.reference %}–{% else %}<span class="rank r{{ ns.rank }}">{{ ns.rank }}</span>{% endif %}</td>
      <td class="l team">{{ r.name.split(' ')[0] }}<small>{{ r.name.split(' ')[1][1:-1] }}</small></td>
      <td class="total">{% if r.total is not none %}<b>{{ '%.1f'|format(r.total) }}</b> <span>/ 100</span>
        <div class="bar"><i style="width:{{ r.total }}%"></i></div>{% else %}<span>waiting for planning teams</span>{% endif %}</td>
      <td class="l"><div class="chips">{% for i in r.scenes %}
        <span class="chip {{ '' if i.valid else 'invalid' }}" title="{{ 'baseline: ' ~ i.why }}">{{ i.name }}
        {% if not i.valid %}<b>invalid</b>{% elif i.score is none %}<b>–</b>{% else %}<b class="heat" style="--s:{{ i.score }}">{{ '%.1f'|format(i.score) }}</b>{% endif %}</span>{% endfor %}
      </div></td>
    </tr>{% endfor %}
  </table>
  {% if not scene_rows|rejectattr('reference')|list %}<p class="empty">No scene team has uploaded scenes yet.</p>{% endif %}
  </div>
</section>

<section id="status">
  <h2>Team status</h2>
  <p class="lead">Planning teams: put <code>planner.py</code> and the rest of your <code>planners/team_N/</code> folder at the top of your team repo.
  Scene teams: put <code>scenes.py</code>, which defines <code>STUDENT_SCENARIOS</code>, at the top of your team repo.</p>
  <div class="grid">{% for s in status %}
    <div class="card st"><div class="top"><span class="team">{{ s.team }}</span><span class="tag">{{ 'planning' if s.kind == 'planner' else 'scenes' }}</span></div>
    {% if s.sha == '' %}<span class="wait">waiting for the first upload</span>{% elif s.error %}<pre>{{ s.error }}</pre>{% else %}<span class="ok">✓ scored</span> <code>{{ s.sha }}</code>{% endif %}</div>{% endfor %}
  </div>
</section>
</main>
<footer class="wrap">Scores come from the simulator only, using what the car actually did. Only each team's latest upload counts.</footer>
</body></html>"""


VIDEO_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simulation Videos</title>{{ style|safe }}
<style>.vids{display:grid;gap:14px}
.vid{padding:12px 14px}.vid h3{margin:0 0 6px;font-size:16px}.vid video{width:100%;border-radius:8px;background:#000;aspect-ratio:1650/760}
.vid p{margin:6px 0 0;font-size:13px;color:var(--muted)}</style>
</head><body>
<header><div class="wrap">
  <p class="eyebrow">Final project leaderboard</p>
  <h1>Simulation videos</h1>
  <p class="sub">{% if leader %}Every scene, driven by the top-ranked planner: {{ leader.split(' ')[0] }} ({{ leader.split(' ')[1] }}).{% else %}The videos appear after the next update.{% endif %}
  New scenes and a new top planner are filmed within about 10 minutes.</p>
  <nav style="margin-top:18px"><a href="index.html">← Back to the leaderboard</a></nav>
</div></header>
<main class="wrap">{% for group, items in groups.items() %}
<section><h2>{{ group }}</h2><div class="vids">{% for v in items %}
  <div class="card vid"{% if group != hardest %} id="{{ v.file[:-4] }}"{% endif %}><h3>{{ v.name }}{% if group == hardest %} <small class="wait">by {{ v.team or 'baseline' }} · lowest planner score {{ '%.1f'|format(v.worst) }}</small>{% endif %}{% if not v.valid %} <span class="tag">invalid: the baseline fails it</span>{% endif %}</h3>
  {% if v.result and not v.result.error %}<video controls preload="metadata" src="videos/{{ v.file }}"></video>
  <p>{{ v.result.end_reason }} · {{ '%.1f'|format(v.result.score) }} points{% if v.result.collision or v.result.road_departure %} · <span class="bad">✕ crash</span>{% endif %}</p>
  {% elif v.result %}<p class="bad">No video: {{ v.result.error }}</p>{% else %}<p>Being filmed, check back in a few minutes.</p>{% endif %}
  </div>{% endfor %}</div></section>{% endfor %}
</main>
<footer class="wrap">Videos play at real speed. Left: the car's own view; middle: the map; right: what the planner decided and the live score.</footer>
</body></html>"""


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    if stage == "plan":
        plan(Path(args[0]))
    elif stage == "shard":
        shard(Path(args[0]), int(args[1]), int(args[2]))
    elif stage == "finish":
        finish(Path(args[0]), Path(args[1]))
    else:
        score(Path(stage))
