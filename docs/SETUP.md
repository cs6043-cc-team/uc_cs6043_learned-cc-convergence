# Setup guide: run the project on a lab Ubuntu machine and publish it on GitHub

This guide assumes nothing has been set up on the machine yet. Each step says how to check that it
worked; finish the check before moving on.

Overview:

| Stage | What you do | Time |
|---|---|---|
| A | Check the tools on the machine; install what is missing (admin, or yourself with `uv`) | 10 min |
| B | Get the code and create a Python virtual environment | 15 min |
| C | Run the tests | 2 min |
| D | Run the experiments and make the figures | 10 min (without retraining) |
| E | (Optional) Retrain the learned models | about 1 hour per seed |
| F | Set up GitHub and push the code | 20 min |
| G | Turn on GitHub Pages so the demo has a public URL | 5 min |

---

## A. Prepare the machine

### A1. Open a terminal

On the Ubuntu desktop press `Ctrl` + `Alt` + `T`. Run every command below in this window.

> If you connect to the lab machine over SSH from your laptop, the commands are the same; type them in the SSH session.

### A2. Check what is installed (no `sudo` needed)

Paste this block into the terminal:

```bash
lsb_release -d
for c in python3 git make curl unzip tmux; do
  printf "%-8s " "$c"; command -v $c >/dev/null && echo "OK" || echo "MISSING"
done
python3 -c "import sys; v=sys.version.split()[0]; print('python3 ' + v + (' OK' if sys.version_info >= (3,10) else ' TOO OLD (need 3.10+)'))"
python3 -m venv /tmp/venv-test && echo "venv     OK" && rm -rf /tmp/venv-test || echo "venv     MISSING (python3-venv)"
sudo -n true 2>/dev/null && echo "sudo     YES" || echo "sudo     NO"
```

**Reading the result:**

| Result | Next step |
|---|---|
| Everything `OK`, Python 3.10 or newer | Go to **B** |
| Something `MISSING` or `TOO OLD`, and `sudo YES` | Do **A3** |
| Something `MISSING` or `TOO OLD`, and `sudo NO` | Ask an admin to do **A3**, or do **A4** yourself (no `sudo` needed) |

> `tmux` is only needed for retraining over SSH (stage E); everything else works without it.

### A3. With `sudo`: install system tools

Run this yourself if you have `sudo`, or ask an admin:

```bash
sudo apt update
sudo apt install -y git make curl unzip tmux python3-venv python3-pip
```

| Tool | Used for |
|---|---|
| `git` | Version control and pushing to GitHub |
| `make` | Shortcuts defined in the `Makefile` |
| `curl` | Downloading the LTE traces and other tools |
| `unzip` | Unpacking a zip of the project |
| `tmux` | Keeping long jobs running if SSH disconnects |
| `python3-venv` | Creating the Python virtual environment |

If Python is older than 3.10 (Ubuntu 20.04 ships 3.8), also run:

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv
```

Then use `make install PYTHON=python3.11` in B3.

**Check:** rerun A2; everything should be `OK`.

### A4. Without `sudo`: install Python under your own account with `uv`

`uv` is a Python package and version manager. It installs into your home directory without `sudo`
and downloads its own Python 3.12, so an old system Python or a missing `python3-venv` does not matter.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # without curl: wget -qO- https://astral.sh/uv/install.sh | sh
source ~/.bashrc                                     # or close and reopen the terminal
uv --version
```

**Check:** `uv --version` prints a version number.

Then use `make install-uv` in B3.

Tools that may still be missing:

| Missing | Effect | Workaround without `sudo` |
|---|---|---|
| `make` | `make xxx` does not work | Run the commands from the `Makefile` directly; e.g. `make test` is `.venv/bin/pytest -m "not slow"` |
| `unzip` | Cannot unpack a zip | `python3 -m zipfile -e uc_cs6043_learned-cc-convergence.zip .` |
| `git` | Cannot push to GitHub | Ask an admin to install it, or do stage F on your laptop |
| `tmux` | Training stops if SSH disconnects | `nohup make train > train.log 2>&1 &`, then `tail -f train.log` to follow progress |

### A5. Shared servers: check resources and avoid disturbing others (no `sudo`, installs nothing)

```bash
df -h ~ | tail -1                  # free space in your home directory (about 2 GB needed)
quota -s 2>/dev/null | tail -2     # personal quota, if any (no output means none)
nproc                              # number of CPU cores
uptime                             # the last three numbers are the 1/5/15-minute load averages
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv 2>/dev/null
python3 -c "import torch, gymnasium, stable_baselines3; print('conda already has torch', torch.__version__)" 2>/dev/null || echo "conda base: torch / gymnasium / stable-baselines3 not all installed"
```

**Rules:**

| Item | Practice |
|---|---|
| Packages | Install everything into the project's own `.venv/` in your home directory; never change the shared conda base environment |
| Downloads | Packages and traces are downloaded by the lab machine itself; only the small code checkout comes from GitHub |
| CPU | The project is CPU-only. Keep `--procs` at or below half of the idle cores; lower it when the load is high |
| GPU | Not used |
| Long jobs | Prefix training with `nice -n 10` so other users' jobs take priority |

**Why not use the torch already installed in conda base:** base is shared. If someone upgrades or
removes a package there, this project breaks, and installing into it can break other people's work.
A separate `.venv/` costs a few minutes of download and keeps everyone independent.

---

## B. Get the code and create the environment

### B1. Make a projects folder

```bash
mkdir -p ~/projects
cd ~/projects
```

`~` is your home directory (for example `/home/<your-user>`).

### B2. Get the code

Clone the repository:

```bash
git clone https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence.git
cd uc_cs6043_learned-cc-convergence
ls
```

Or, if you have a zip of the project, copy it from your laptop (run this on the **laptop**; replace
`my-server` with the host name you use for `ssh`) and unpack it on the server:

```bash
scp ~/Downloads/uc_cs6043_learned-cc-convergence.zip my-server:~/projects/
```

```bash
cd ~/projects
unzip uc_cs6043_learned-cc-convergence.zip
cd uc_cs6043_learned-cc-convergence
```

**Check:** you see `README.md`, `Makefile`, `src`, `tests`, `models` and the other files.

### B3. Create the virtual environment and install

**Why a virtual environment:** it is a Python package folder for this project only (`.venv/`), so
what you install does not affect other users or other projects.

```bash
make install          # if you used uv in A4: make install-uv
```

> If the prompt shows `(base)`, just run it: the `venv OK` check in A2 used this Python.
> It only borrows conda's Python interpreter to create `.venv/`; every package goes into `.venv/` and base is not changed.

This step:

1. Creates `.venv/`
2. Installs CPU-only PyTorch (about 200 MB; a few minutes depending on the network)
3. Installs this project and its dependencies (NumPy, Matplotlib, Gymnasium, Stable-Baselines3, pytest, ruff)

### B4. Activate the virtual environment

If the prompt starts with `(base)`, conda is active. Deactivate it first so the two environments do not stack:

```bash
conda deactivate
source .venv/bin/activate
```

**Check:** the prompt shows only `(.venv)`, and `which python` points inside `uc_cs6043_learned-cc-convergence/.venv/`. Then:

```bash
ccsim --help
```

You should see the commands `validate`, `train`, `run`, `figures`, `demo` and `sim`.

> **In every new terminal**, run `cd ~/projects/uc_cs6043_learned-cc-convergence && conda deactivate; source .venv/bin/activate` again.
> If you forget, you get `ccsim: command not found`.

---

## C. Run the tests

```bash
make test
```

**Check:** the last line reports something like `27 passed` (the number may differ by version) and no `failed`.

This confirms that the simulator, the algorithms and the RL environment behave correctly on your machine.

---

## D. Run the experiments and make the figures

### D1. Download the real-network traces

```bash
make traces
```

**Check:** three `.down` files are listed at the end (Verizon, ATT, TMobile), about 13 MB in total.

### D2. Validate the algorithms (E0)

```bash
ccsim validate
```

**Check:** every item in the output is `true`. The figures are saved as `figures/validate_windows.png` and `figures/validate_mathis.png`.

### D3. Run all experiments (E1–E5)

The trained models are already in `models/`, so no retraining is needed:

```bash
nproc                     # number of CPU cores
ccsim run --procs 4       # on a shared server, stay at or below half of the idle cores
ccsim figures
```

**Check:** `figures/` contains `e1_convergence.png` through `e5_phase_plane.png`, and `results/summary.json` summarizes every number.

### D4. View the figures

On the lab machine's desktop:

```bash
xdg-open figures/e5_phase_plane.png
```

Over SSH, copy them to your laptop (run this on the **laptop**):

```bash
scp -r <user>@<lab-machine>:~/projects/uc_cs6043_learned-cc-convergence/figures ./figures-from-lab
```

### D5. Try a single scenario

```bash
ccsim sim --cc cubic aurora --bw 300 --delay 0.05 --duration 120 --stagger 30
```

This starts one CUBIC flow, adds one Aurora flow 30 s later, on a 300 pkt/s link with 50 ms one-way
delay, for 120 s. In the output, `jain` is Jain's fairness index and `util` is link utilization.

---

## E. (Optional) Retrain the learned models

Trained models are already in `models/`, so every experiment runs without retraining. One seed takes
about 30–60 minutes, and the same seed gives exactly the same result. Over SSH, **always use `tmux`**,
or training stops when the connection drops.

```bash
tmux new -s train             # start a session named train
cd ~/projects/uc_cs6043_learned-cc-convergence && source .venv/bin/activate
nice -n 10 make train         # trains Aurora seeds 0 and 1; nice lets other users' jobs go first
nice -n 10 ccsim train --algo astraea --seed 0   # optional: Astraea, one seed at a time
```

- Leave it running: press `Ctrl` + `B`, release, then press `D`
- Come back later: `tmux attach -t train`
- Progress: a line such as `{'steps': ..., 'ep_rew_mean': ...}` is printed every few seconds

After training, rerun D3 to use the new models.

---

## F. Publish on GitHub

### F1. Set your git identity (once)

```bash
git config --global user.name "<Your Name>"
git config --global user.email "<your GitHub email>"
git config --global init.defaultBranch main
```

> To keep your email private: on GitHub go to **Settings → Emails**, tick *Keep my email addresses private*,
> and use the `xxxx@users.noreply.github.com` address shown on that page.

### F2. Create an SSH key so the machine can push to GitHub

```bash
ssh-keygen -t ed25519 -C "lab-computer"
```

Press `Enter` at each prompt (a passphrase is optional). Then print the public key:

```bash
cat ~/.ssh/id_ed25519.pub
```

Copy the whole line (it starts with `ssh-ed25519`). On GitHub, open your avatar → **Settings → SSH and GPG keys → New SSH key**,
set Title to `lab-computer`, paste the key, and click **Add SSH key**.

**Check:**

```bash
ssh -T git@github.com
```

The first time, answer `yes` to `Are you sure you want to continue connecting`.
You should see `Hi <your-username>! You've successfully authenticated`.

### F3. Create an empty repository on GitHub

Skip this if the repository already exists. On GitHub, click **+ → New repository**:

| Field | Value |
|---|---|
| Owner / Repository name | `cs6043-cc-team` / `uc_cs6043_learned-cc-convergence` |
| Visibility | Public (needed for GitHub Pages on a free plan) |
| Add a README / .gitignore / license | **Leave all unticked** (the project already has them) |

Click **Create repository**.

> If you use a different owner or repository name, replace the links in `README.md`, `demo/index.html` and this guide:
> `sed -i 's#cs6043-cc-team/uc_cs6043_learned-cc-convergence#<owner>/<repo>#g' README.md demo/index.html docs/SETUP.md`

### F4. Check before the first push

```bash
git init
git add .
git status
```

`git status` lists the files that will be uploaded. It **must not** include `.venv/`, `traces/*.down`,
`models/*.zip` or `results/*.json` (they are listed in `.gitignore`).

### F5. First commit and push

```bash
git commit -m "Initial commit: simulator, classic and learned congestion control, experiments E0-E5"
git remote add origin git@github.com:cs6043-cc-team/uc_cs6043_learned-cc-convergence.git
git push -u origin main
```

**Check:** refresh the GitHub page; the files and the README appear.

### F6. Check that CI passes

Open the **Actions** tab of the repository; `CI` runs for about 3–5 minutes.

- Green check: passed, and the CI badge in the README turns green.
- Red cross: open the run to see which step failed.

### F7. Every later change

```bash
git add .
git commit -m "Short description of the change"
git push
```

> Write commit messages that say what changed, for example `Add Vegas and E1 convergence experiment`.
> A few meaningful commits read better than one large upload.

---

## G. Turn on GitHub Pages (public demo URL)

1. Repository → **Settings → Pages**
2. Under **Source**, choose **GitHub Actions**
3. Open the **Actions** tab, choose `Deploy demo to GitHub Pages` on the left, then **Run workflow**

**Check:** open `https://cs6043-cc-team.github.io/uc_cs6043_learned-cc-convergence/`; the demo page appears.

> GitHub Pages on a private repository needs a paid plan for the repository's owner (GitHub Pro for a personal account, GitHub Team for an organization). On a free organization, keep the repository public.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ccsim: command not found` | The virtual environment is not active; run `source .venv/bin/activate` |
| `uv: command not found` | After installing uv, run `source ~/.bashrc` or reopen the terminal |
| `make: command not found` | make is not installed; see A3, or the workarounds in A4 |
| `python3: No module named venv` | Ask an admin to install `python3-venv`, or use `uv` (A4) |
| `ERROR: Package requires a different Python` | Python is too old; see A3 (with sudo) or A4 (without sudo) |
| `Permission denied` running `scripts/get_traces.sh` | `chmod +x scripts/get_traces.sh` |
| `git push` fails with `Permission denied (publickey)` | The SSH key is not set up; redo F2 |
| `git push` fails with `rejected ... fetch first` | The repository was created with a README; run `git pull --rebase origin main`, then push |
| Training stops after SSH disconnects | Use `tmux` (see E) |
| PyTorch download is slow or fails | Rerun `make install`; if the campus network blocks it, ask an admin or use another network |
| `Get Pages site failed ... Not Found` in the Pages workflow | Pages is not enabled; do G1–G2, then rerun the workflow |

## Docker (optional)

If the lab machine has Docker, you can skip the virtual environment:

```bash
docker build -t ccsim .
docker run --rm ccsim validate
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" \
    -v "$PWD/traces:/app/traces" ccsim run --procs 4
```

`-v` maps the output folders inside the container to your machine so the results are kept.
