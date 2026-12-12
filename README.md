# PDC Assignment 2 – Food-101 on 2 GPUs + Docker + Jenkins (FA23-BCS-027)

```
config/fa23-bcs-027.json   my split config
split.py                   Appendix A (unchanged)
data/                      batch CSVs pushed by the grader (data/batch_01.csv)
kaggle/train.py            Kaggle training script (DDP on T4 x2; first run / retrain / --bench)
kaggle/kernel-metadata.json
app/main.py                FastAPI: GET /accuracy, POST /predict
Dockerfile
jenkins/build.sh           the Jenkins "Execute shell" step
scripts/                   setup_ec2.sh, make_test_batch.py, check_predict.py
```

Placeholders to replace: `faryalshariq1704`, `faryalshariq`, `faryalshariq8`, `3.105.42.61` (the VM's Elastic IP).

---

## Step 0 – Pick ONE EC2 instance

Jenkins and the app run on the same VM, so it needs **≥ 4 GB RAM** (t3.medium; t3.large is more comfortable) and **≥ 30 GB disk**.

1. In the EC2 console, look at the *Instance type* of your 5 stopped machines in both regions. Use any one with ≥ 4 GB. If none has it: select one → *Actions → Instance settings → Change instance type* → `t3.medium` (only works while stopped).
2. Disk: *Storage* tab → volume → *Modify* → 30 GB if smaller (then `sudo growpart /dev/nvme0n1 1 && sudo resize2fs /dev/nvme0n1p1` after boot, or just reboot on recent Ubuntu).
3. **Elastic IP**: *Network & Security → Elastic IPs → Allocate → Associate* with the instance. Without it the public IP changes every stop/start and your webhook and grading URL break.
4. Security group inbound rules: `22` (My IP), `8080` (0.0.0.0/0 – GitHub webhook + grader), `8000` (0.0.0.0/0 – app).
5. Start it and SSH in. These steps assume Ubuntu (`cat /etc/os-release`).

The VM has to stay running until grading is over, so keep the other 4 stopped.

## Step 1 – Accounts and tokens

- **Kaggle**: verify your phone (Settings) – needed for GPU + internet. Settings → API → create a token and download `kaggle.json` (if the page offers both a new token and a *legacy* `kaggle.json` key, take the `kaggle.json` one).
- **Docker Hub**: create a **public** repo `fa23-bcs-027-food101`. Account settings → Personal access tokens → Read & Write token.
- **GitHub**: create repo `pdc-a2-fa23-bcs-027`, push this folder to `main`, and add `qasimalik@gmail.com` as a collaborator. If the repo is private, also create a fine-grained PAT (Contents: read) for Jenkins.

## Step 2 – Set up the VM

```bash
git clone https://github.com/faryalshariq8/pdc-a2-fa23-bcs-027.git && cd pdc-a2-fa23-bcs-027
bash scripts/setup_ec2.sh          # Docker, Jenkins, Kaggle CLI, swap; prints the Jenkins password
exit                               # log out/in so the docker group applies
mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json   # paste the token
kaggle datasets list -s food-101 | head   # proves the CLI works
kaggle kernels push --help | grep -i -A3 accelerator   # note the T4 x2 value (expected: NvidiaTeslaT4)
```

## Step 3 – Create the two private Kaggle datasets (one time)

```bash
KU=faryalshariq1704
sed -i "s/faryalshariq1704/$KU/g" kaggle/kernel-metadata.json   # commit this change
for ds in batches checkpoint; do
  mkdir -p /tmp/$ds && echo placeholder > /tmp/$ds/placeholder.txt
  printf '{"title":"fa23-bcs-027-%s","id":"%s/fa23-bcs-027-%s","licenses":[{"name":"CC0-1.0"}]}' $ds $KU $ds > /tmp/$ds/dataset-metadata.json
  kaggle datasets create -p /tmp/$ds        # private by default
done
```

## Step 4 – Split + 1-GPU vs 2-GPU timing (Kaggle web notebook)

New notebook → *Add input* `dansbecker/food-101` → Accelerator **GPU T4 x2** → Internet on.

```python
%%writefile split.py
# paste split.py here
```
```python
%%writefile config.json
# paste config/fa23-bcs-027.json here
```
```python
import glob; food = glob.glob('/kaggle/input/**/meta/classes.txt', recursive=True)[0].rsplit('/meta', 1)[0]; print(food)
!python split.py config.json {food} .        # expect train=70700 test=20200  (screenshot)
```
Then paste `kaggle/train.py` into a cell with `%%writefile train.py` and run:
```python
!python train.py --bench 1      # one epoch on 1 GPU  (screenshot the BENCHMARK line)
!python train.py --bench 2      # one epoch on 2 GPUs (screenshot) → speedup = t1 / t2
```
Download `train.txt` and `test.txt` from the output panel.

## Step 5 – First training run (Part I), from the VM

```bash
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
watch -n 60 kaggle kernels status $KU/fa23-bcs-027-train     # ~45-60 min, Ctrl-C when complete
kaggle kernels output $KU/fa23-bcs-027-train -p kout
grep "GPU count" kout/*.log; cat kout/metrics.json
```
Check: `gpus` = 2, `train_minutes` between 30 and 90, `accuracy` ≥ 0.70. If train_minutes < 30, raise `EPOCHS_FIRST` to 20; if > 90, lower it.

Save it as the first checkpoint:
```bash
mkdir -p /tmp/ckpt && cp kout/model.pt kout/metrics.json /tmp/ckpt/
cp /tmp/checkpoint/dataset-metadata.json /tmp/ckpt/
kaggle datasets version -p /tmp/ckpt -m "build-0 first run"
```

## Step 6 – First deploy

```bash
DU=faryalshariq; IMG=$DU/fa23-bcs-027-food101
mkdir -p model && cp kout/model.pt kout/metrics.json model/
docker build -t $IMG:latest -t $IMG:build-0 .
docker login -u $DU                     # paste the access token
docker push $IMG:build-0 && docker push $IMG:latest
docker run -d --name food101 --restart always -p 8000:8000 $IMG:build-0   # name must be food101
curl localhost:8000/accuracy
```
From any browser: `http://3.105.42.61:8000/accuracy` and `http://3.105.42.61:8000/docs` (try /predict there).
Grader check: in the Kaggle notebook, upload `scripts/check_predict.py` and `test.txt`, then
`!python check_predict.py http://3.105.42.61:8000 test.txt` → should be ≥ 0.65 and close to the reported accuracy.

## Step 7 – Jenkins

Open `http://3.105.42.61:8080`, paste the initial password, *Install suggested plugins*, create the admin user, set Jenkins URL to `http://3.105.42.61:8080/`.

**Credentials** (Manage Jenkins → Credentials → System → Global → Add):
- *Secret file*, ID `kaggle-json`, upload `kaggle.json`
- *Username with password*, ID `dockerhub`, Docker Hub username + access token
- (private repo only) *Username with password*, ID `github`, GitHub username + PAT

**Job**: New Item → `pdc-a2-fa23-bcs-027` → Freestyle project
- Source Code Management → Git: `https://github.com/faryalshariq8/pdc-a2-fa23-bcs-027.git`, branch `*/main`
- Build Triggers → **GitHub hook trigger for GITScm polling**
- Build Environment → **Use secret text(s) or file(s)**:
  Secret file → variable `KAGGLE_JSON`, credential `kaggle-json`;
  Username and password (separated) → `DOCKER_USER` / `DOCKER_TOKEN`, credential `dockerhub`
- Build Steps → Execute shell: `bash jenkins/build.sh`

**Security**: Manage Jenkins → Security → Authorization → *Logged-in users can do anything* + tick *Allow anonymous read access*. Check in a private browser window that the job is visible.

**Webhook**: GitHub repo → Settings → Webhooks → Add: `http://3.105.42.61:8080/github-webhook/`, content type `application/json`, *Just the push event*. The delivery should show a green tick.

## Step 8 – Test the whole loop

```bash
python3 scripts/make_test_batch.py train.txt data/batch_00.csv 1000
git add data/batch_00.csv && git commit -m "test batch" && git push
```
A build must start by itself, take ~15-25 min, and end with `model deployed` (then /accuracy shows `build-N` and `batch_00`, and Docker Hub has `build-N`) or `model rejected` (nothing changes). Both are correct outcomes. Do not name your test file `batch_01.csv`.

## Report checklist (≤ 6 pages, ≥ 8 screenshots, file FA23-BCS-027.pdf)

Architecture (diagram) · Jenkins (SCM, trigger, credentials binding, build step + build.sh) · Dockerfile (+ kernel-metadata.json) · Console log (one full build) · Speedup (first run `train_minutes` vs retrain `this_run_minutes`; 1-GPU vs 2-GPU epoch from Step 4).
