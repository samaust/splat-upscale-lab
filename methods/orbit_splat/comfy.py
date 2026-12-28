"""Talk to a running ComfyUI without its page. Start one with methods/orbit_splat/with_comfyui.sh."""
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = "http://127.0.0.1:8199"


def node(kind, **inputs):
    """One node, in the format of ComfyUI's /prompt address. Inputs from other nodes are [name, number of the output]."""
    return {"class_type": kind, "inputs": inputs}


def ask(server, address, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(server + address, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as problem:
        raise SystemExit(f"ComfyUI refused: {problem.read().decode()[:3000]}")


def give_picture(comfyui, picture, name):
    """Copy a picture to where the LoadImage node finds it."""
    folder = Path(comfyui) / "input"
    folder.mkdir(exist_ok=True)
    shutil.copy(picture, folder / name)
    return name


def run(comfyui, workflow, server=SERVER, save="save"):
    """Run a workflow and return the paths of the pictures that its node `save` made, and the seconds it took."""
    start = time.time()
    number = ask(server, "/prompt", {"prompt": workflow})["prompt_id"]
    while not (done := ask(server, f"/history/{number}")):
        time.sleep(3)
    result = done[number]
    if result["status"]["status_str"] != "success":
        raise SystemExit(json.dumps(result["status"])[:3000])
    pictures = result["outputs"][save]["images"]
    return [Path(comfyui) / "output" / p["subfolder"] / p["filename"] for p in pictures], time.time() - start
