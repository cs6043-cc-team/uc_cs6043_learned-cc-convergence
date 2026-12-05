# 從零開始：在實驗室 Ubuntu 電腦部署、執行，並上傳 GitHub

這份教學假設你從來沒有在這台電腦上設定過任何東西。每一步都附有「怎麼確認成功」，
確認成功再進下一步。專有名詞保留英文。

整體流程：

| 階段 | 做什麼 | 大約時間 |
|---|---|---|
| A | 檢查電腦上的工具，缺少的請管理員安裝或自己用 `uv` 裝 | 10 分鐘 |
| B | 放好程式碼，建立 Python 虛擬環境（virtual environment） | 15 分鐘 |
| C | 跑測試，確認安裝沒問題 | 2 分鐘 |
| D | 跑實驗、產生圖 | 10 分鐘（不重新訓練） |
| E | （選做）重新訓練 Aurora | 每個 seed 約 1 小時 |
| F | 設定 GitHub，上傳成作品集 | 20 分鐘 |
| G | 開啟 GitHub Pages，讓 demo 有公開網址 | 5 分鐘 |

---

## A. 準備電腦

### A1. 打開 Terminal

Ubuntu 桌面按 `Ctrl` + `Alt` + `T`。之後所有 `指令` 都貼到這個視窗執行。

> 如果你是從自己的筆電用 SSH 連進實驗室電腦，指令完全一樣，只是在 SSH 視窗裡打。

### A2. 檢查電腦上已經裝了什麼（不需要 `sudo`）

把下面整段貼進 Terminal：

```bash
lsb_release -d
for c in python3 git make curl unzip tmux; do
  printf "%-8s " "$c"; command -v $c >/dev/null && echo "OK" || echo "MISSING"
done
python3 -c "import sys; v=sys.version.split()[0]; print('python3 ' + v + (' OK' if sys.version_info >= (3,10) else ' TOO OLD (need 3.10+)'))"
python3 -m venv /tmp/venv-test && echo "venv     OK" && rm -rf /tmp/venv-test || echo "venv     MISSING (python3-venv)"
sudo -n true 2>/dev/null && echo "sudo     YES" || echo "sudo     NO"
```

**結果怎麼看**：

| 檢查結果 | 下一步 |
|---|---|
| 全部 `OK`，Python 3.10 以上 | 直接跳到 **B** |
| 有 `MISSING` 或 `TOO OLD`，而且 `sudo YES` | 做 **A3** 自己安裝 |
| 有 `MISSING` 或 `TOO OLD`，而且 `sudo NO` | 二選一：請管理員做 **A3**，或自己做 **A4**（不需要 `sudo`） |

> `tmux` 只有在 E（SSH 連線時重新訓練）才需要，缺少不影響其他步驟。

### A3. 有 `sudo` 權限時：安裝系統工具

自己有權限，或請學長／管理員執行：

```bash
sudo apt update
sudo apt install -y git make curl unzip tmux python3-venv python3-pip
```

| 工具 | 用途 |
|---|---|
| `git` | 版本控制，上傳 GitHub 用 |
| `make` | 執行 `Makefile` 裡寫好的指令捷徑 |
| `curl` | 下載 LTE traces 和其他工具 |
| `unzip` | 解開專案的 zip |
| `tmux` | SSH 斷線時讓程式繼續跑 |
| `python3-venv` | 建立 Python 虛擬環境 |

如果 Python 低於 3.10（Ubuntu 20.04 內建 3.8），再加上：

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv
```

之後 B3 的 `make install` 要改成 `make install PYTHON=python3.11`。

**確認**：重新執行 A2 的檢查，全部 `OK`。

### A4. 沒有 `sudo` 權限時：用 `uv` 在自己的帳號下安裝 Python

`uv` 是 Python 的套件和版本管理工具，裝在你的家目錄裡，不需要 `sudo`，也會自己下載 Python 3.12，
所以 Python 太舊或缺少 `python3-venv` 都不影響。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # 沒有 curl 時改用：wget -qO- https://astral.sh/uv/install.sh | sh
source ~/.bashrc                                     # 或關掉 Terminal 重開
uv --version
```

**確認**：`uv --version` 顯示版本號。

之後 B3 改用 `make install-uv`。

仍然缺少的工具：

| 缺少 | 影響 | 沒有 `sudo` 的替代做法 |
|---|---|---|
| `make` | 不能用 `make xxx` | 照 `Makefile` 裡的指令直接執行，例如 `make test` 等於 `.venv/bin/pytest -m "not slow"` |
| `unzip` | 不能解壓縮 | `python3 -m zipfile -e learned-cc-convergence.zip .` |
| `git` | 不能上傳 GitHub | 請管理員安裝；或在自己的筆電上做 F 階段 |
| `tmux` | SSH 斷線會中止訓練 | 改用 `nohup make train > train.log 2>&1 &`，之後用 `tail -f train.log` 看進度 |

### A5. 共用伺服器：確認資源，不影響別人（不需要 `sudo`，不會安裝任何東西）

```bash
df -h ~ | tail -1                  # 家目錄剩多少空間（需要約 2 GB）
quota -s 2>/dev/null | tail -2     # 有沒有個人容量上限（沒有輸出代表沒設）
nproc                              # CPU 核心數
uptime                             # 最後三個數字是 1/5/15 分鐘平均負載
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv 2>/dev/null
python3 -c "import torch, gymnasium, stable_baselines3; print('conda already has torch', torch.__version__)" 2>/dev/null || echo "conda base: torch / gymnasium / stable-baselines3 not all installed"
```

**原則**：

| 項目 | 做法 |
|---|---|
| 安裝套件 | 全部裝進專案自己的 `.venv/`，在你的家目錄裡，不動 conda 的 base 環境，也不影響其他人 |
| 下載 | 套件和 traces 都由實驗室電腦直接下載；從你的電腦只需要傳約 1 MB 的程式碼 zip |
| CPU | 本專案只用 CPU。`--procs` 設成閒置核心數的一半以內；負載高時降低 |
| GPU | 用不到，不會占用 GPU |
| 長時間執行 | 訓練前加 `nice -n 10`，讓別人的工作優先 |

**為什麼不直接用 conda base 裡已經裝好的 torch**：base 是大家共用的，別人升級或移除套件時你的專案會壞，
你裝東西也可能弄壞別人的。獨立的 `.venv/` 只多花幾分鐘下載，換來不互相影響。

---

## B. 放好程式碼、建立環境

### B1. 建一個放專案的資料夾

```bash
mkdir -p ~/projects
cd ~/projects
```

`~` 代表你的家目錄（例如 `/home/chenee`）。

### B2. 放入程式碼並解壓縮

zip 只有程式碼和訓練好的模型參數（約 1 MB），大檔案（PyTorch、traces）之後都由實驗室電腦直接下載。

從自己筆電傳過去：在**筆電**的 Terminal 執行（`my-server` 換成你 `ssh` 時用的主機名稱）

```bash
scp ~/Downloads/learned-cc-convergence.zip my-server:~/projects/
```

然後：

```bash
cd ~/projects
unzip learned-cc-convergence.zip
cd uc_cs6043_learned-cc-convergence
ls
```

**確認**：看到 `README.md`、`Makefile`、`src`、`tests`、`models` 等檔案。

### B3. 建立虛擬環境並安裝

**為什麼要虛擬環境**：它是專案專屬的 Python 套件資料夾（`.venv/`），裝的東西不會影響電腦上其他人或其他專案。

```bash
make install          # A4 用 uv 的話改成：make install-uv
```

> 提示字元有 `(base)` 時直接執行即可：A2 檢查時的 `venv OK` 用的就是這個 Python。
> 它只借用 conda 的 Python 程式本身來建立 `.venv/`，套件全部裝在 `.venv/` 裡，不會改動 base。

這一步會：

1. 建立 `.venv/`
2. 安裝 CPU 版 PyTorch（約 200 MB，視網速需要幾分鐘）
3. 安裝本專案和其他套件（NumPy、Matplotlib、Gymnasium、Stable-Baselines3、pytest、ruff）

### B4. 啟用虛擬環境

如果提示字元前面有 `(base)`，代表 conda 已經自動啟用。先關掉它，避免兩個環境疊在一起：

```bash
conda deactivate
source .venv/bin/activate
```

**確認**：提示字元前面只有 `(.venv)`，而且 `which python` 顯示的路徑在 `learned-cc-convergence/.venv/` 裡。接著：

```bash
ccsim --help
```

看到 `validate`、`train`、`run`、`figures`、`demo`、`sim` 這些指令就成功。

> **每次開新的 Terminal 都要重新執行** `cd ~/projects/learned-cc-convergence && conda deactivate; source .venv/bin/activate`。
> 忘記的話會出現 `ccsim: command not found`。

---

## C. 跑測試

```bash
make test
```

**確認**：最後一行出現 `27 passed`（數字可能因版本略有不同）且沒有 `failed`。

這一步確認模擬器、各演算法和 RL 環境在你的電腦上行為正確。

---

## D. 跑實驗、產生圖

### D1. 下載真實網路 traces

```bash
make traces
```

**確認**：最後列出三個 `.down` 檔（Verizon、ATT、TMobile），合計約 13 MB。

### D2. 驗證演算法（E0）

```bash
ccsim validate
```

**確認**：輸出的每一項都是 `true`。圖存在 `figures/validate_windows.png` 和 `figures/validate_mathis.png`。

### D3. 跑全部實驗（E1–E5）

`models/` 裡已經附了訓練好的 Aurora，所以不用重新訓練就能跑：

```bash
nproc                     # 看電腦有幾個 CPU 核心
ccsim run --procs 4       # 共用伺服器上不要超過閒置核心數的一半
ccsim figures
```

**確認**：`figures/` 裡出現 `e1_convergence.png` 到 `e5_phase_plane.png`，`results/summary.json` 是所有數字的摘要。

### D4. 看圖

在實驗室電腦桌面：

```bash
xdg-open figures/e5_phase_plane.png
```

從自己筆電透過 SSH：在**筆電**執行

```bash
scp -r 帳號@實驗室電腦IP:~/projects/learned-cc-convergence/figures ./figures-from-lab
```

### D5. 手動試一個情境

```bash
ccsim sim --cc cubic aurora --bw 300 --delay 0.05 --duration 120 --stagger 30
```

意思是：一條 CUBIC flow 先跑，30 秒後一條 Aurora flow 加入，鏈路 300 pkt/s、單向延遲 50 ms，跑 120 秒。
輸出的 `jain` 是 fairness index，`util` 是 utilization。

---

## E.（選做）重新訓練 Aurora

`models/` 裡已經附了訓練好的模型，不重新訓練也能做完所有實驗。訓練一個 seed 約 30–60 分鐘，用同一個 seed 會得到完全相同的結果。如果你是 SSH 連線，**一定要用 `tmux`**，否則斷線時訓練會中止。

```bash
tmux new -s train             # 開一個叫 train 的 session
cd ~/projects/learned-cc-convergence && source .venv/bin/activate
nice -n 10 make train         # 依序訓練 seed 0 和 seed 1；nice 讓別人的工作優先
```

- 暫時離開但讓它繼續跑：按 `Ctrl` + `B`，放開，再按 `D`
- 之後回來看：`tmux attach -t train`
- 看進度：畫面上每隔幾秒印出一行 `{'steps': ..., 'ep_rew_mean': ...}`；`steps` 到 4,000,000 就完成

訓練完成後，重跑 D3 就會用新的模型。

---

## F. 上傳 GitHub

### F1. 設定 git 的身分（只需做一次）

```bash
git config --global user.name "Yu-Wen Chen"
git config --global user.email "你的GitHub信箱"
git config --global init.defaultBranch main
```

> 不想公開信箱：到 GitHub → **Settings → Emails**，勾選 *Keep my email addresses private*，
> 改用頁面上顯示的 `xxxx@users.noreply.github.com`。

### F2. 建立 SSH key，讓電腦能推送到 GitHub

```bash
ssh-keygen -t ed25519 -C "lab-computer"
```

一路按 `Enter`（不設密碼也可以）。然後顯示公鑰：

```bash
cat ~/.ssh/id_ed25519.pub
```

複製整行（`ssh-ed25519 ...` 開頭）。到 GitHub → 右上角頭像 → **Settings → SSH and GPG keys → New SSH key**，
Title 填 `lab-computer`，Key 貼上，按 **Add SSH key**。

**確認**：

```bash
ssh -T git@github.com
```

第一次會問 `Are you sure you want to continue connecting`，輸入 `yes`。
看到 `Hi chenee0713! You've successfully authenticated` 就成功。

### F3. 在 GitHub 建立空的 repo

GitHub 右上角 **+ → New repository**：

| 欄位 | 填什麼 |
|---|---|
| Repository name | `learned-cc-convergence` |
| Visibility | Public（作品集要公開） |
| Add a README / .gitignore / license | **全部不要勾**（專案裡已經有了） |

按 **Create repository**。

> 用不同的 repo 名稱的話，要把 `README.md` 和 `README.zh-TW.md` 裡的 `cs6043-cc-team/uc_cs6043_learned-cc-convergence` 全部換掉：
> `sed -i 's#cs6043-cc-team/uc_cs6043_learned-cc-convergence#你的帳號/你的repo名#g' README.md README.zh-TW.md`

### F4. 上傳前檢查

1. 把 README 裡的 `[Name 1], [Name 2], [Name 3]` 換成組員名字（兩份 README 都要）。
2. 確認大檔案不會被上傳：

```bash
git init
git add .
git status
```

`git status` 列出的是要上傳的檔案。**不應該**出現 `.venv/`、`traces/*.down`、`models/*.zip`、`results/*.json`
（已經寫在 `.gitignore` 裡）。

### F5. 第一次 commit 和 push

```bash
git commit -m "Initial commit: simulator, classic and learned congestion control, experiments E0-E5"
git remote add origin git@github.com:cs6043-cc-team/uc_cs6043_learned-cc-convergence.git
git push -u origin main
```

**確認**：重新整理 GitHub 頁面，看到檔案和 README。

### F6. 確認 CI 通過

GitHub repo 頁面上方 **Actions** 分頁，會看到 `CI` 正在跑（約 3–5 分鐘）。

- 綠色勾勾：通過，README 上的 CI badge 也會變綠。
- 紅色叉叉：點進去看哪一步失敗，把錯誤訊息給我。

### F7. 之後每次修改

```bash
git add .
git commit -m "簡短說明這次改了什麼（英文）"
git push
```

> commit message 寫清楚做了什麼，例如 `Add Vegas and E1 convergence experiment`。
> 面試官會看 commit 紀錄，少量但有意義的 commits 比一次全部上傳好。

---

## G. 開啟 GitHub Pages（公開的 demo 網址）

1. GitHub repo → **Settings → Pages**
2. **Source** 選 **GitHub Actions**
3. 到 **Actions** 分頁，左邊選 `Deploy demo to GitHub Pages` → **Run workflow**

**確認**：完成後打開 `https://cs6043-cc-team.github.io/uc_cs6043_learned-cc-convergence/`，看到 demo 頁面。
這個網址可以直接放在履歷上。

---

## 常見問題

| 症狀 | 原因與解法 |
|---|---|
| `ccsim: command not found` | 沒有啟用虛擬環境，執行 `source .venv/bin/activate` |
| `uv: command not found` | 裝完 uv 後要 `source ~/.bashrc` 或重開 Terminal |
| `make: command not found` | 沒裝 make，見 A3 或 A4 的替代做法 |
| `python3: No module named venv` | 請管理員裝 `python3-venv`，或改用 A4 的 `uv` |
| `ERROR: Package requires a different Python` | Python 太舊，見 A3（有 sudo）或 A4（沒有 sudo） |
| `Permission denied` 執行 `scripts/get_traces.sh` | `chmod +x scripts/get_traces.sh` |
| `git push` 出現 `Permission denied (publickey)` | SSH key 沒設好，重做 F2 |
| `git push` 出現 `rejected ... fetch first` | 建 repo 時勾了 README，執行 `git pull --rebase origin main` 再 push |
| SSH 斷線後訓練停止 | 改用 `tmux`（見 E） |
| PyTorch 下載很慢或失敗 | 重跑 `make install`；學校網路擋的話，請管理員協助或改用手機熱點 |

## Docker（選做）

實驗室電腦有 Docker 的話，可以不建虛擬環境：

```bash
docker build -t ccsim .
docker run --rm ccsim validate
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" \
    -v "$PWD/traces:/app/traces" ccsim run --procs 4
```

`-v` 把容器裡的輸出資料夾對應到你的電腦，結果才會留下來。
