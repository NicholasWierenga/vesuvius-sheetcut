"""Verify or fetch the locked 74-region input set. See benchmark/INPUTS.md."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
import time

PLAN_SHA = "6bb83e2534af94f9ecf35877bedf6aca4b7da27da473c93448293d91a58ff11d"
MANIFEST_SHA = "218e0596428e27856e66f8b20cd92e828a99bfd891a10b52de4e6751f4cd8a0b"
ORIGIN = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SESSIONS = threading.local()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def locked_text(path, expected):
    # Read in universal-newline mode so LF and CRLF checkouts behave alike.
    text = path.read_text(encoding="utf-8")
    if digest(text.encode("utf-8")) != expected:
        raise ValueError(f"Unexpected SHA-256 after normalizing line endings: {path}")
    return text


def local_name(kind, index):
    return kind + "." + "_".join(map(str, index))


def expected_files(plan):
    if Counter(r["scroll"] for r in plan) != {"PHerc0139": 50, "PHerc1447": 24}:
        raise ValueError("Unexpected scroll counts")
    files = set()
    seen = set()
    for row in plan:
        scroll, index = row["scroll"], row["index"]
        files.add(f"{scroll}/data/" + local_name("ct", index))
        for winding in row["group"]:
            for axis in "zyx":
                files.add(f"{scroll}/data/{scroll}_w{winding:03}.{axis}.tif")
        start = [128 * i for i in index]
        core = tuple(i // 192 for i in start)
        if any((i + 127) // 192 != i // 192 for i in start):
            raise ValueError("Core crosses prediction chunks")
        spans = [range((i - 32) // 192, (i + 159) // 192 + 1) for i in start]
        for pos in product(*spans):
            if (scroll, pos) in seen:
                raise ValueError("Two contexts share a prediction chunk")
            seen.add((scroll, pos))
            folder = "data" if pos == core else "halo"
            files.add(f"{scroll}/{folder}/" + local_name("m7", pos))
    return files


def manifest(path):
    plan = json.loads(locked_text(path.with_name("plan.json"), PLAN_SHA))
    text = locked_text(path, MANIFEST_SHA)
    rows = list(csv.DictReader(io.StringIO(text)))
    if (len(rows) != 765 or len({r["url"] for r in rows}) != len(rows)
            or {r["file"] for r in rows} != expected_files(plan)):
        raise ValueError("Input inventory differs from the 74-region plan")
    for row in rows:
        scroll = row["file"].split("/")[0]
        if not row["url"].startswith(ORIGIN + scroll + "/"):
            raise ValueError("Unexpected source")
    return rows


def download(row):
    import requests

    if not hasattr(SESSIONS, "http"):
        SESSIONS.http = requests.Session()
    size = int(row["bytes"])
    for attempt in range(5):
        try:
            with SESSIONS.http.get(row["url"], stream=True, timeout=(10, 50),
                                   allow_redirects=False) as response:
                if response.status_code != 200:
                    raise OSError(f"HTTP {response.status_code} for {row['url']}")
                data = response.raw.read(size + 1)
            if len(data) != size:
                raise OSError(f"Wrong response length for {row['url']}")
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
            continue
        if digest(data) != row["sha256"]:
            raise ValueError(f"Source content changed: {row['url']}")
        return data


def retrieve(root, row, verify_only):
    path = root / row["file"]
    size = int(row["bytes"])
    if path.is_file():
        if path.stat().st_size != size or digest(path.read_bytes()) != row["sha256"]:
            raise ValueError(f"Cached input differs, left unchanged: {path}")
        return size
    if verify_only:
        raise FileNotFoundError(f"Missing cached input: {path}")
    data = download(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="inputs.csv beside plan.json")
    parser.add_argument("cache", type=Path, help="Directory for original public data")
    parser.add_argument("--verify-only", action="store_true", help="Offline, no writes")
    parser.add_argument("--core-only", action="store_true", help="Skip the exterior predictions")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        rows = manifest(args.manifest)
        print("Verified the 74-region plan and source manifest.", flush=True)
        total = count = 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for stage in (["data"] if args.core_only else ["data", "halo"]):
                group = [r for r in rows if r["file"].split("/")[1] == stage]
                values = pool.map(lambda r: retrieve(args.cache, r, args.verify_only), group)
                subtotal = sum(values)
                print(f"{stage}  {len(group)} files  {subtotal:,} bytes", flush=True)
                total += subtotal
                count += len(group)
        print(f"Verified {count} files and {total:,} bytes.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Verification failed. {error}\n")


if __name__ == "__main__":
    main()

