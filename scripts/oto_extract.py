"""otoSpeech (WebDataset tars): take out the call audio (one voice per channel) and the metadata; the videos are not needed.
usage: python -I scripts/oto_extract.py <repo_dir> <root>      reads <repo_dir>/data/train/*.tar
  -> <root>/sess/<id>/<id>.flac, <id>.json"""
import sys, os, glob, tarfile, re
repo, root = sys.argv[1], sys.argv[2]; SAFE = re.compile(r"^[0-9a-f]{32}\.(flac|json)$")
for tf in sorted(glob.glob(f"{repo}/data/train/*.tar")):
    with tarfile.open(tf) as t:
        for m in t:
            if not m.isfile() or not SAFE.match(m.name): continue
            d = f"{root}/sess/{m.name.split('.')[0]}"; os.makedirs(d, exist_ok=True)
            if not os.path.exists(f"{d}/{m.name}"):
                with open(f"{d}/{m.name}", "wb") as f: f.write(t.extractfile(m).read())
    print(os.path.basename(tf), flush=True)
