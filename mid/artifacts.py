"""Large result tables kept outside git: a store of the raw files, a manifest of their hashes in git, and a reduced summary of each in git.

    python3 mid/artifacts.py move PATH...      raw file -> store; writes PATH's summary beside it and adds it to the manifest
    python3 mid/artifacts.py verify            every manifest entry is in the store with its recorded size and sha256
    python3 mid/artifacts.py restore [PATH...] copies raw files back to their paths in the checkout (for the scripts that read them)

The store is the directory in MID_ARTIFACTS (default: data/mid/artifacts/phase2-2026-12-06 in the main q-lm checkout, git-ignored); a file sits
there under its repository path. The manifest (docs/mid/tables/ARTIFACTS.json) records path, bytes, sha256 and the summary's path. A summary
(`NAME.summary.json`) is the raw JSON with every list longer than 16 entries, every mapping of more than 64 structured entries and every text
longer than 2,000 characters replaced by a count: settings, code hashes and aggregates stay readable; per-story rows do not. Restored raw
files are ignored by git (docs/mid/tables/.gitignore), so they cannot be committed again by accident.
"""
import hashlib, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = os.environ.get("MID_ARTIFACTS") or os.path.expanduser("~/chris-source/esoteric/q-lm/data/mid/artifacts/phase2-2026-12-06")
MANIFEST = os.path.join(ROOT, "docs/mid/tables/ARTIFACTS.json")
IGNORE = os.path.join(ROOT, "docs/mid/tables/.gitignore")
LIST, MAPPING, TEXT = 16, 64, 2000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reduced(o):
    if isinstance(o, dict):
        if len(o) > MAPPING and all(isinstance(v, (dict, list)) for v in o.values()):
            return {"_omitted": "mapping", "entries": len(o)}
        return {k: reduced(v) for k, v in o.items()}
    if isinstance(o, list):
        return {"_omitted": "list", "entries": len(o)} if len(o) > LIST else [reduced(v) for v in o]
    if isinstance(o, str) and len(o) > TEXT:
        return {"_omitted": "text", "chars": len(o)}
    return o


def manifest():
    return json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"store": "MID_ARTIFACTS (see mid/artifacts.py)", "files": []}


def save(m):
    m["files"].sort(key=lambda e: e["path"])
    with open(MANIFEST, "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    with open(IGNORE, "w") as f:
        f.write("# raw tables restored from the artifact store (mid/artifacts.py); the manifest is ARTIFACTS.json\n")
        f.writelines("/" + os.path.relpath(e["path"], "docs/mid/tables") + "\n" for e in m["files"])


def move(paths):
    m = manifest()
    known = {e["path"] for e in m["files"]}
    for p in paths:
        rel = os.path.relpath(os.path.abspath(p), ROOT)
        if rel in known:
            sys.exit(f"already in the manifest: {rel}")
        src, dst = os.path.join(ROOT, rel), os.path.join(STORE, rel)
        entry = dict(path=rel, bytes=os.path.getsize(src), sha256=sha256(src))
        if rel.endswith(".json"):
            entry["summary"] = rel[:-5] + ".summary.json"
            with open(os.path.join(ROOT, entry["summary"]), "w") as f:
                json.dump(dict(summary_of=rel, sha256=entry["sha256"], content=reduced(json.load(open(src)))), f, indent=1)
                f.write("\n")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        if sha256(dst) != entry["sha256"]:
            sys.exit(f"copy of {rel} does not match; nothing removed")
        os.remove(src)
        m["files"].append(entry)
        print(f"moved {rel} ({entry['bytes']} bytes, {entry['sha256'][:12]})")
    save(m)


def verify():
    bad = 0
    for e in manifest()["files"]:
        p = os.path.join(STORE, e["path"])
        ok = os.path.exists(p) and os.path.getsize(p) == e["bytes"] and sha256(p) == e["sha256"]
        bad += not ok
        if not ok:
            print("MISSING OR DIFFERENT", e["path"])
    n = len(manifest()["files"])
    print(f"{n - bad} of {n} files verified in {STORE}")
    sys.exit(1 if bad else 0)


def restore(paths):
    want = {os.path.relpath(os.path.abspath(p), ROOT) for p in paths}
    for e in manifest()["files"]:
        if want and e["path"] not in want:
            continue
        src = os.path.join(STORE, e["path"])
        if not os.path.exists(src) or sha256(src) != e["sha256"]:
            sys.exit(f"not in the store with the recorded hash: {e['path']}")
        os.makedirs(os.path.dirname(os.path.join(ROOT, e["path"])), exist_ok=True)
        shutil.copy2(src, os.path.join(ROOT, e["path"]))
        print("restored", e["path"])


if __name__ == "__main__":
    cmd, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "move" and rest:
        move(rest)
    elif cmd == "verify":
        verify()
    elif cmd == "restore":
        restore(rest)
    else:
        sys.exit(__doc__)
