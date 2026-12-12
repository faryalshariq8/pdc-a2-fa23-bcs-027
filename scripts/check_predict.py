"""Imitates the grader. Run in a Kaggle notebook (Food-101 attached, Internet ON):
   python check_predict.py http://<EC2-IP>:8000 test.txt"""
import os, random, sys
from pathlib import Path
import requests

url, test_file = sys.argv[1].rstrip("/"), sys.argv[2]
img_dir = None
for root, dirs, _ in os.walk("/kaggle/input"):
    if "images" in dirs and os.path.isfile(os.path.join(root, "meta", "classes.txt")):
        img_dir = Path(root) / "images"; break
    dirs[:] = [d for d in dirs if d != "images"]
print("accuracy endpoint:", requests.get(url + "/accuracy", timeout=30).json())
ids = [l.strip() for l in open(test_file) if l.strip()]
ok = 0
for n, iid in enumerate(random.Random().sample(ids, 200), 1):
    with open(img_dir / f"{iid}.jpg", "rb") as f:
        r = requests.post(url + "/predict", files={"image": (iid.split("/")[1] + ".jpg", f, "image/jpeg")}, timeout=60)
    ok += r.json()["label"] == iid.split("/")[0]
    if n % 50 == 0: print(f"{n}/200  running accuracy {ok / n:.3f}")
print(f"/predict accuracy on 200 test images: {ok / 200:.3f}")
