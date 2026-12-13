"""Food-101 trainer - PDC Assignment 2 (FA23-BCS-027).

Runs as a Kaggle *script* kernel on GPU T4 x2, using DistributedDataParallel (1 process per GPU).
  First run  (checkpoint dataset has no model.pt): ImageNet ResNet-50 -> all of train.txt, EPOCHS_FIRST epochs.
  Later runs (checkpoint dataset has model.pt):    load it -> 5 epochs on the new batch + 30,000 random train.txt images.
  Benchmark  (python train.py --bench 1  or  --bench 2): time ONE epoch of train.txt on 1 or 2 GPUs, then exit.
Outputs in /kaggle/working: model.pt, metrics.json, train.txt, test.txt
"""
import csv, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms as T

STUDENT_ID = "FA23-BCS-027"
SEED, TRAIN_FRAC, TEST_FRAC = 1197360100, 0.7, 0.2
EXPECTED_BATCH = None          # Jenkins replaces this line with the batch name it just uploaded

EPOCHS_FIRST, LR_FIRST = 18, 0.02
EPOCHS_RETRAIN, LR_RETRAIN = 5, 0.002
RETRAIN_EXTRA = 30000
BATCH_PER_GPU = 64
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
TEST_TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------- same logic as split.py (Appendix A) ----------------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---------------- locating the attached Kaggle datasets ----------------
def walk_inputs():
    for root, dirs, files in os.walk(INPUT):
        dirs[:] = [d for d in dirs if d != "images"]      # never walk the 101k images
        yield Path(root), dirs, files


def find_food_dir():
    for root, dirs, files in os.walk(INPUT):
        if "images" in dirs and (Path(root) / "meta" / "classes.txt").is_file():
            return Path(root)
        dirs[:] = [d for d in dirs if d != "images"]
    sys.exit("Food-101 (meta/ + images/) not found under /kaggle/input")


def find_checkpoint_dir():
    for root, _, files in walk_inputs():
        if "model.pt" in files:
            return root
    return None


def find_batch_csv():
    found = []
    for root, _, files in walk_inputs():
        for f in files:
            if f.lower().endswith(".csv"):
                with open(root / f, encoding="utf-8-sig") as fh:
                    head = {h.strip().lower() for h in fh.readline().split(",")}
                if {"image_id", "label"} <= head:
                    found.append(root / f)
    return sorted(found)[-1] if found else None


# ---------------- data / model ----------------
class Food(Dataset):
    def __init__(self, img_dir, items, tf):
        self.img_dir, self.items, self.tf = str(img_dir), items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        with Image.open(f"{self.img_dir}/{iid}.jpg") as im:
            return self.tf(im.convert("RGB")), y


def build_model(n, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


# ---------------- one DDP process per GPU ----------------
def worker(rank, world, job):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.manual_seed(1234 + rank)
    nw = max(1, (os.cpu_count() or 4) // world)

    model = build_model(len(job["classes"]), pretrained=job["init"] is None)
    if job["init"]:
        ck = torch.load(job["init"], map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
    model = model.to(dev, memory_format=torch.channels_last)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    tr_ds = Food(job["img_dir"], job["train_items"], TRAIN_TF)
    tr_smp = DistributedSampler(tr_ds, world, rank, shuffle=True, seed=1234, drop_last=True)
    tr_dl = DataLoader(tr_ds, BATCH_PER_GPU, sampler=tr_smp, num_workers=nw, pin_memory=True,
                       drop_last=True, persistent_workers=True, prefetch_factor=4)

    steps = job["epochs"] * len(tr_dl)
    warm = len(tr_dl) if job["init"] is None else 0
    opt = torch.optim.SGD(ddp.parameters(), lr=job["lr"], momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.cuda.amp.GradScaler()
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_times = []
    for ep in range(job["epochs"]):
        tr_smp.set_epoch(ep)
        ddp.train()
        t_ep = time.time()
        tot = torch.zeros(2, device=dev)
        for x, y in tr_dl:
            x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(ddp(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot[0] += loss.detach().float() * y.size(0)
            tot[1] += y.size(0)
        torch.cuda.synchronize()
        dt = time.time() - t_ep
        epoch_times.append(dt)
        dist.all_reduce(tot)
        if rank == 0:
            log(f"epoch {ep + 1}/{job['epochs']}  loss {(tot[0] / tot[1]).item():.4f}  "
                f"{dt / 60:.2f} min  ({len(tr_dl) * BATCH_PER_GPU * world / dt:.0f} img/s on {world} GPU)")

    acc = None
    if job["test_items"]:
        te_ds = Food(job["img_dir"], job["test_items"], TEST_TF)
        te_dl = DataLoader(te_ds, 128, sampler=DistributedSampler(te_ds, world, rank, shuffle=False),
                           num_workers=nw, pin_memory=True)
        model.eval()
        c = torch.zeros(2, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in te_dl:
                x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(dev, non_blocking=True)
                c[0] += (model(x).argmax(1) == y).sum()
                c[1] += y.numel()
        dist.all_reduce(c)
        acc = (c[0] / c[1]).item()

    if rank == 0:
        if job["save"]:
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            torch.save({"arch": "resnet50", "classes": job["classes"], "state_dict": sd}, OUT / "model.pt")
        json.dump({"accuracy": acc, "epoch_times": epoch_times}, open(OUT / "_result.json", "w"))
    dist.barrier()
    dist.destroy_process_group()


def run(world, job):
    if world > 1:
        mp.spawn(worker, args=(world, job), nprocs=world, join=True)
    else:
        worker(0, 1, job)
    return json.load(open(OUT / "_result.json"))


def main():
    t_start = time.time()
    bench = int(sys.argv[sys.argv.index("--bench") + 1]) if "--bench" in sys.argv else 0
    ngpu = torch.cuda.device_count()
    log(f"GPU count: {ngpu}  {[torch.cuda.get_device_name(i) for i in range(ngpu)]}")
    log(f"CPUs: {os.cpu_count()}  torch {torch.__version__}  torchvision {torchvision.__version__}")
    if ngpu == 0:
        sys.exit("No GPU - set the accelerator to GPU T4 x2")

    food = find_food_dir()
    img_dir = food / "images"
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"Food-101 at {food}: train={len(train_ids)} test={len(test_ids)}")
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
    train_items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
    test_items = [(i, cidx[i.split("/")[0]]) for i in test_ids]
    job = dict(classes=classes, img_dir=str(img_dir), test_items=test_items, save=True)

    if bench:
        world = min(bench, ngpu)
        build_model(len(classes), True)
        job.update(train_items=train_items, test_items=[], epochs=1, lr=LR_FIRST, init=None, save=False)
        res = run(world, job)
        log(f"BENCHMARK: one epoch of train.txt ({len(train_items)} images) on {world} GPU(s) = "
            f"{res['epoch_times'][0]:.1f} s ({res['epoch_times'][0] / 60:.2f} min)")
        return

    ck_dir = find_checkpoint_dir()
    world = ngpu
    if ck_dir is None and EXPECTED_BATCH:
        sys.exit(f"CHECKPOINT_NOT_MOUNTED: expected checkpoint for {EXPECTED_BATCH}")
    if ck_dir is None:
        log("MODE: first run (no checkpoint) - ImageNet ResNet-50 on all of train.txt")
        build_model(len(classes), True)            # download weights once, before spawning
        prev, batch_name = {}, "none"
        job.update(train_items=train_items, epochs=EPOCHS_FIRST, lr=LR_FIRST, init=None)
    else:
        log(f"MODE: retrain from checkpoint in {ck_dir}")
        prev = json.load(open(ck_dir / "metrics.json")) if (ck_dir / "metrics.json").is_file() else {}
        bpath = find_batch_csv()
        batch_name = bpath.stem if bpath else "none"
        log(f"batch file: {bpath}")
        if EXPECTED_BATCH and batch_name != EXPECTED_BATCH:
            sys.exit(f"BATCH_NOT_MOUNTED: expected {EXPECTED_BATCH}, found {batch_name}")
        rows, skipped = [], 0
        if bpath:
            with open(bpath, encoding="utf-8-sig", newline="") as fh:
                rd = csv.DictReader(fh)
                rd.fieldnames = [f.strip().lower() for f in rd.fieldnames]
                for r in rd:
                    iid = r["image_id"].strip().removesuffix(".jpg")
                    lab = r["label"].strip()                 # always trust the label column
                    if lab in cidx and (img_dir / f"{iid}.jpg").is_file():
                        rows.append((iid, cidx[lab]))
                    else:
                        skipped += 1
        extra = random.Random().sample(train_items, RETRAIN_EXTRA)
        log(f"retrain set: {len(rows)} batch rows (skipped {skipped}) + {len(extra)} train.txt images")
        job.update(train_items=rows + extra, epochs=EPOCHS_RETRAIN, lr=LR_RETRAIN, init=str(ck_dir / "model.pt"))

    res = run(world, job)
    minutes = (time.time() - t_start) / 60
    first = ck_dir is None
    metrics = {
        "accuracy": round(res["accuracy"], 4),
        "model_version": "build-0" if first else "candidate",   # Jenkins sets build-N on deploy
        "trained_on_batch": batch_name,
        "gpus": world if first else prev.get("gpus", world),
        "train_minutes": round(minutes, 1) if first else prev.get("train_minutes", round(minutes, 1)),
        "student_id": STUDENT_ID,
        # extra fields for the report (the app does not expose them)
        "this_run_minutes": round(minutes, 1),
        "this_run_gpus": world,
        "epoch_minutes": [round(t / 60, 2) for t in res["epoch_times"]],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "_result.json").unlink(missing_ok=True)
    log("metrics.json:\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
