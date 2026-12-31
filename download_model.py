"""Download the public Qwen checkpoint over a direct HTTPS connection."""
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent / "models" / "Qwen3.5-2B"
API = "https://modelscope.cn/api/v1/models/Qwen/Qwen3.5-2B/repo"
CURL = ["curl.exe", "--noproxy", "*", "--fail", "--silent", "--show-error",
        "--location", "--retry", "5", "--connect-timeout", "30"]


def valid(path, entry):
    if not path.exists() or path.stat().st_size != entry["Size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["Sha256"]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    result = subprocess.check_output(CURL + [API + "/files?Revision=master&Recursive=true"])
    files = json.loads(result)["Data"]["Files"]
    for entry in sorted(files, key=lambda item: item["Size"]):
        name = entry["Path"]
        if entry["Type"] != "blob" or name.startswith(".") or Path(name).name != name:
            continue
        path = ROOT / name
        if valid(path, entry):
            continue
        partial = path.with_name(name + ".part")
        url = API + "?" + urlencode({"Revision": entry["Revision"], "FilePath": name})
        print(f"Downloading {name} ({entry['Size']:,} bytes)", flush=True)
        if not valid(partial, entry):
            if partial.exists() and partial.stat().st_size >= entry["Size"]:
                partial.unlink()
            subprocess.run(CURL + ["--continue-at", "-", "--output", str(partial), url], check=True)
        if not valid(partial, entry):
            raise ValueError(f"SHA256 or size mismatch for {name}")
        partial.replace(path)
    print("Download complete. All files verified.", flush=True)


if __name__ == "__main__":
    main()
