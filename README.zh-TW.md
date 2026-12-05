# Why Do Learned Congestion Controllers Fail to Generalize?

**A Convergence Analysis Through AIMD Theory**

[![CI](https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence/actions/workflows/ci.yml/badge.svg)](https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CS 6043 Computer Networking（2026 秋季），University of Cincinnati — 期末專題（programming track）
組員：陳伃汶、陳昱志· 書面報告與簡報：**2026-12-06**

[English README](README.md) · [Live demo](https://cs6043-cc-team.github.io/uc_cs6043_learned-cc-convergence/) · [部署教學](docs/SETUP.zh-TW.md)

一個 packet-level 的網路模擬器、五種 congestion control 演算法（其中一種用 reinforcement learning 訓練），
以及一組實驗，回答一個問題：**learned congestion controller 能不能像 AIMD 一樣收斂？**

<p align="center"><img src="figures/e5_phase_plane.png" alt="Chiu-Jain phase plane：Reno、CUBIC、BBR 收斂到公平點；Vegas 偏向第二條 flow；Aurora 停在起點附近" width="100%"></p>

---

## 1. 研究問題

> **Learned congestion controller 能否像 AIMD 一樣，不論從哪裡開始，都收斂到用滿 bottleneck、並讓多條 flows 平分頻寬？**

Proposal 原本問的是 learned controller 為什麼無法 generalize。第一輪實驗發現，失效不只發生在沒見過的網路，
在 training range **之內**也會發生，而且本質上是**無法收斂**。所以本專題改為研究收斂性。

我們把 convergence 視為部署 congestion controller 的**必要條件（necessary condition）**：最後停在哪裡取決於起點的 controller，
不能放心用在共享的網路上。它不是充分條件；運算成本、安全性、可解釋性也很重要。

專題分兩部分：

1. **重現**近期研究指出的 learned controller 問題（不公平、不穩定，尤其在 training range 之外 [12]），在同一個可控制的 simulator 中觀察。
2. **解釋**原因：用課程理論，也就是 AIMD 的收斂證明（Chiu & Jain [6]）和 Chiu–Jain phase plane。

我們不提出新的演算法。

## 2. 背景

### 2.1 名詞

| 名詞 | 意思 |
|---|---|
| **Bottleneck bandwidth** | 路徑上最慢那段鏈路的容量，所有經過的 flows 共用 |
| **RTT** / **base RTT** | 封包往返時間 / queue 為空時的往返時間 |
| **BDP**（bandwidth-delay product） | bottleneck bandwidth × base RTT，剛好填滿管線所需的資料量 |
| **Sending rate** / **throughput** | sender 送出封包的速度 / receiver 實際收到的速度 |
| **Queue** | bottleneck 前的緩衝區；**drop-tail** queue 滿了就丟掉新到的封包 |
| **Congestion loss** / **random loss** | queue 滿造成的丟包 / 和壅塞無關的丟包（例如無線網路） |

### 2.2 Congestion control 的目的

Sending rate 超過 bottleneck bandwidth 時，多出來的封包在 queue 裡排隊、RTT 變長；queue 滿了就丟包。
Sending rate 低於 bottleneck bandwidth 時，鏈路有空閒。

目標**不是**讓 queue 完全清空。小的 queue 能吸收流量波動，loss-based 演算法甚至需要塞滿 queue 才能偵測壅塞。
真正的目標是 **ideal operating point**（Kleinrock）：

> sending rate ≈ bottleneck bandwidth，且 queue 維持很小。

因此 congestion controller 有三個任務：

| 任務 | 意思 |
|---|---|
| **J1 Find**：找到 ideal operating point | 在不知道 bottleneck bandwidth 的情況下到達這個點 |
| **J2 Stay**：停在附近 | 網路條件變化時，仍維持高 utilization、小 queue |
| **J3 Share**：和其他 flows 平分 | 多條 flows 共用 bottleneck 時，每條拿到相同份額 |

**Convergence（收斂）**：**不論從哪個起點出發**，都能完成 J1 和 J3。

AIMD 在設計上就有這個性質。Additive increase 讓所有 flows 增加相同的量；multiplicative decrease 讓大的 flow 減得比小的多。
所以每次 loss，兩條 flows 都更靠近 fairness line（Chiu & Jain [6]）。

## 3. 演算法與選擇理由

TCP congestion control 依「對哪種訊號反應」分類。每一類各選代表，learned controllers 再依「收斂應該從哪裡來」挑選不同設計。

| 演算法 | 年份 | 類別 | 訊號 | 收斂機制 | 代表性 | 狀態 |
|---|---|---|---|---|---|---|
| **Reno** [1] | 1990 | Loss-based | Packet loss | AIMD，有數學證明 [6] | 理論基準 | 已實作 |
| **CUBIC** [2] | 2008 | Loss-based | Packet loss | Multiplicative decrease（×0.7） | Linux、Windows、macOS 預設 | 已實作 |
| **Vegas** [3] | 1995 | Delay-based | RTT 增加量 | 每條 flow 在 queue 維持 α–β 個封包 | Delay-based 的原型 | 已實作 |
| **BBR** [4] | 2016 / v3 2023 | Model-based | 估計的 bandwidth + min RTT | 週期性 probing 和 draining | 目前的 hand-designed 替代方案 | 已實作（BBRv3，依 IETF draft，不含 ECN） |
| **Aurora** [5] | 2019 | Learned，single-agent RL | Latency 與收送統計 | 沒有；reward 只看自己的 flow | 第一個 deep-RL controller | 已實作 |
| **Astraea** [10] | 2024 | Learned，multi-agent RL | Local observations | Fairness 和 stability **寫在 reward 裡** | 在 reward 層面修正 fairness | 已實作（我們的重現版本） |
| **Jury** [11] | 2025 | Learned + 固定規則 | Latency 與 loss | Model 輸出範圍，**固定規則**讓大的 flow 退讓 | 在結構層面修正 fairness | 未來工作 |

這組演算法可以把兩個問題分開：*是不是 learned？* 和 *有沒有明確的收斂機制？*

| | 沒有明確收斂機制 | 有明確收斂機制 |
|---|---|---|
| **Hand-designed** | — | Reno、CUBIC、Vegas、BBR |
| **Learned** | Aurora（沒有）、Astraea（只在 reward） | Jury |

**不納入**：Copa [18]（已由 Vegas 代表 delay-based）；Orca [8]（依賴 Linux kernel 的 CUBIC）；Sage [9]（需要大量離線資料）；
Mutant [19]（沒有公開程式碼）；L4S / TCP Prague [20]（需要 ECN，simulator 沒有模擬）；LLM-based controllers [13, 14]（2026 預印本，列為 future work）。

## 4. 評估架構

| 任務 | 指標 | 量測方式 |
|---|---|---|
| J1 Find | **Convergence**：終點是否取決於起點？ | 單一 flow 從 0.1–2× bottleneck bandwidth 起跑，比較終點 |
| J2 Stay | **Utilization** = throughput ÷ bottleneck bandwidth | 每次執行後段的平均 |
| J2 Stay | **Latency** = RTT ÷ base RTT；95th percentile RTT | Queueing delay |
| J2 Stay | **Loss rate** | 遺失 ÷ 送出 |
| J3 Share | **Jain's fairness index** J = (Σxᵢ)² / (n·Σxᵢ²) | 1 = 完全平分；1/n = 一條 flow 拿走全部 |
| J3 Share | **Chiu–Jain phase plane** | (flow 1, flow 2) throughput 的軌跡，對照 fairness line 和 efficiency line |

每個指標都分別在 learned controller 的 **training range**（bandwidth 100–500 pkt/s、one-way delay 50–500 ms、random loss 0–5 %）之內和之外量測。

## 5. 實驗

| | 問題 | 設定 |
|---|---|---|
| **E0** 驗證 | Simulator 能重現課本上的行為嗎？ | Reno 鋸齒；CUBIC 成長曲線；Reno 對照 Mathis 公式 [17]；Vegas 維持 α–β 個排隊封包；兩條同演算法的 flows 收斂 |
| **E1** Find（J1） | 終點是否取決於起點？ | 單一 flow，initial rate 0.1–2× bottleneck bandwidth，四條 training range 內外的鏈路 |
| **E2** Stay（J2） | 能適應不同鏈路嗎？ | 單一 flow；bandwidth 25–4,000 pkt/s；one-way delay 5 ms–1 s；三條真實 LTE trace [15]（原始與縮放） |
| **E3** Random loss（J2） | 非壅塞丟包會把它推離 operating point 嗎？ | 單一 flow；random loss 0–10 % |
| **E4** Share（J3） | 多條 flows 會收斂到平分嗎？ | 同演算法 2 條和 4 條 flows，錯開起跑；2× 和 4× RTT 的兩條 flows 同時起跑；在 0.5–5 BDP buffer 下和一條 CUBIC flow 競爭，兩種先後順序 |
| **E5** Phase plane（J1 + J3） | 兩條 flows 會往 fair point 移動嗎？ | 兩條 flows 從五組不同的 initial rate 起跑 |

單一 flow 的實驗跑 3 個 random seeds，多 flow 跑 5 個；learned controllers 各訓練 2 個 seeds。

**假設**：有明確收斂機制的 controllers（Reno、CUBIC、Vegas、BBR、Jury）在 training range 內外都會收斂；
fairness 只存在於 reward 裡的 controllers（Aurora、Astraea）即使會收斂，也只限於 range 之內。
這是**我們自己**的假設，受 [10, 11, 12] 啟發，但這些論文沒有直接提出。

## 6. 結果

所有數字都來自本 repository 在實驗室伺服器上的執行結果（`ccsim run` 再 `ccsim figures`；完整表格在 `results/summary.json`）。
「Aurora」欄位是兩個訓練 seeds 的範圍。

### E0 驗證：simulator 重現了課本行為

| 檢查 | 結果 |
|---|---|
| Reno cwnd 在 BDP + queue 處減半的 AIMD 鋸齒；CUBIC 在 W_max 附近先凹後凸 | 已重現：[`figures/validate_windows.png`](figures/validate_windows.png) |
| Reno 在 random loss 下的 throughput 對照 Mathis 公式 [17] | p = 0.2–5 % 時誤差 5–11 % |
| Vegas 維持 α–β 個排隊封包 | 4.0 個（α = 2、β = 4） |
| 同演算法兩條 flows，第二條晚 20 秒開始 | Jain's index：Reno 1.000、CUBIC 0.983、Vegas 0.977、BBR 0.997 |

### E1 Find：Aurora 的終點取決於起點

![E1](figures/e1_convergence.png)

| 鏈路 | 在 training range 內？ | Reno、CUBIC、Vegas、BBR | Aurora |
|---|---|---|---|
| 50 pkt/s、50 ms | 否 | 每個起點都 0.98–1.00 utilization | 每個起點都 0.47：會收斂，但收斂到錯的點 |
| 300 pkt/s、50 ms | **是** | 每個起點都 0.98–1.00 | 起點 ≤ 0.25–0.5× 容量時只有 0.09；其他 ≈ 1.00 |
| 300 pkt/s、250 ms | **是** | 每個起點都 0.91–1.00 | 起點 0.1× 時 0.04–0.09、0.25× 時 0.45–0.79、0.5× 時 0.93–0.99、≥ 1× 時 ≈ 1.00 |
| 2,000 pkt/s、50 ms | 否 | 每個起點都 0.97–1.00 | seed 0：起點 0.1× 時 0.02，其他 1.00；seed 1：0.99–1.00 |

起點高於容量（1.5–2×）時，Aurora 能用滿鏈路，但在每條鏈路上整段時間都維持 **5.1–12.2 % 的 loss**；hand-designed 演算法約 1 % 或更低。
起點太低時，它就一直停在下面。不同起點之間最終 utilization 的差距：所有 hand-designed 演算法都 ≤ 0.001，Aurora 最大到 **0.98**。

### E2 Stay：Aurora 在自己的 training range 內也用不滿鏈路

![E2](figures/e2_link_sweep.png)

| Bandwidth（pkt/s） | 25 | 50 | 100 | 200 | 300 | 500 | 1,000–4,000 |
|---|---|---|---|---|---|---|---|
| 在 training range 內？ | 否 | 否 | 是 | 是 | 是 | 是 | 否 |
| Reno / CUBIC / Vegas | 0.69 / 0.84 / 0.90 | 0.99 / 1.00 / 1.00 | ≥ 0.99 | ≥ 0.99 | ≥ 0.99 | ≥ 0.99 | 1.00 |
| BBR | 0.98 | 0.99 | 0.98 | 0.98 | 0.97 | 0.97 | 0.97 |
| Aurora | 0.80–0.81 | 0.47 | 0.25–0.75 | 0.71 | 0.70 | 0.99–1.00 | 1.00 |

在高速鏈路上 Aurora 能用滿，但維持 2.3–2.8 % 的 loss；CUBIC 低於 0.1 %，BBR 和 Vegas 是 0。
在真實 LTE trace 上（[`figures/e2_traces.png`](figures/e2_traces.png)），所有 hand-designed 演算法都達到 0.89–1.00；
Aurora 在原始 trace 上是 0.65–0.94，把 trace 縮放到平均 300 pkt/s（在 training range 內）後只剩 **0.13–0.93**。

### E3 Random loss：Aurora 能承受一定程度，但起點只有 70 %

![E3](figures/e3_random_loss.png)

| Random loss | 0 % | 1 % | 2 % | 3 % | 5 % | 10 % |
|---|---|---|---|---|---|---|
| Reno | 1.00 | 0.41 | 0.29 | 0.24 | 0.18 | 0.12 |
| CUBIC | 1.00 | 0.44 | 0.32 | 0.26 | 0.19 | 0.12 |
| Vegas | 1.00 | 0.63 | 0.45 | 0.37 | 0.30 | 0.21 |
| BBR（簡化 v3） | 0.97 | 0.99 | 0.95 | 0.87 | 0.59 | 0.20 |
| BBR（v1 行為） | 0.97 | 0.99 | 0.98 | 0.97 | 0.96 | 0.91 |
| Aurora | 0.70 | 0.70 | 0.70 | 0.53–0.69 | 0.12–0.68 | 0.08 |

Loss-based 演算法照 Mathis 公式的預測崩落。兩個 Aurora 模型在 0–2 % loss 下都不受影響，所以在那一段贏過 CUBIC；
其中一個撐到 5 %，另一個在 3 % 就開始下降。兩者在這條鏈路上本來就只用到 70 %。這部分重現了 [12]。

### E4 Share：Aurora 的 flows 不會平分

![E4](figures/e4_fairness.png)

| Jain's index | Reno | CUBIC | Vegas | BBR | Aurora |
|---|---|---|---|---|---|
| 2 條 flows，錯開起跑 | 1.000 | 0.999 | 0.976 | 1.000 | 0.57–0.63 |
| 4 條 flows，錯開起跑 | 1.000 | 0.991 | 0.715 | 0.973 | 0.46–0.54 |

RTT 為 2× 和 4× 的兩條 flows **同時**起跑時（舊版測試把 RTT 和先後順序混在一起），長 RTT flow 拿到的份額：
Reno 0.24–0.39（經典的 RTT bias）、CUBIC 0.44–0.45（設計上就 RTT-fair）、BBR 0.82–0.90（偏好長 RTT，和文獻一致）、Aurora **0.98**。
和一條 CUBIC flow 競爭時，Aurora 拿到 37–51 %；BBR 在小 buffer 時拿到 84–88 %、大 buffer 時 47–49 %，和 [7] 一致。

### E5 Phase plane：hand-designed 走到公平點，Aurora 停在原地

![E5](figures/e5_phase_plane.png)

| 起點（× 容量） | Reno | CUBIC | BBR | Vegas | Aurora seed 0 | Aurora seed 1 |
|---|---|---|---|---|---|---|
| (0.8, 0.2) | (150, 150) | (164, 136) | (149, 145) | (41, 259) | (276, 24) | (274, 25) |
| (0.5, 0.5) | (150, 150) | (134, 166) | (155, 138) | (61, 239) | (27, 27) | **(25, 274)** |
| (0.3, 0.1) | (150, 150) | (143, 157) | (146, 147) | (89, 211) | (27, 27) | (27, 27) |

終點單位是 pkt/s，鏈路容量 300 pkt/s。Reno 從每個起點都精準落在公平點，CUBIC 和 BBR 接近公平點。
Aurora 停在起點附近：大的 flow 一直比較大；兩條都從低速起跑時，兩條都停在鏈路的 9 %；
有一次兩條 flows 從**完全相同**的速率起跑，最後卻分別停在 25 和 274 pkt/s。

### 討論

**目前的解釋。** AIMD 在設計上就消除了對起點的依賴：multiplicative decrease 讓大的 flow 減得比較多，所以每次 loss 都把兩條 flows 推向 fairness line。
Aurora 的 reward 只看自己的 throughput、latency、loss，沒有任何項目獎勵「往公平份額移動」。
對 policy 來說，維持目前速率是局部安全的選擇：queueing delay 和 loss 穩定後，它的 observations 不再變化，action 也就不再變化。
單一 flow 的失效（E1、E2）和多 flow 的失效（E4、E5），是同一個「缺少收斂性」的兩種表現。

**不只發生在 training range 之外。** Proposal 預期失效發生在 range 之外。但在我們的實驗中，Aurora 在 range **之內**也失效（100–300 pkt/s、50–250 ms）；
在 range 之外的 50 pkt/s 反而穩定收斂，只是收斂到錯的點。所以「fail to generalize」更精確的說法是「fail to converge」。

**明確的收斂機制是必要的，但不充分。** Vegas 有收斂規則（每條 flow 維持 α–β 個排隊封包），卻是這裡最不公平的 hand-designed 演算法
（4 條 flows 的 Jain 0.715；E5 中第二條 flow 總是拿到鏈路的 70–87 %）。它的規則依賴準確的 base RTT 估計；
在 queue 已經有封包時才開始的 flow 會高估 base RTT，因而拿走更多頻寬。這是 Vegas 已知的弱點，也修正了我們的假設：
收斂機制只有在它依賴的訊號量測正確時才有用。Jury 的固定規則依賴「每條 flow 佔多少頻寬」的估計，實作時要特別檢查這一點。

**同樣的程式，不同的電腦。** 我們把整套流程跑了兩次：一次在開發環境，一次在實驗室伺服器；伺服器上的 Aurora 用相同 seeds 重新訓練，
但 PyTorch 版本和 CPU 不同。所有 hand-designed 演算法的結果到最後一位數都相同。Aurora 的定性行為相同，但個別數字有變化：
100 pkt/s 的 utilization 第一次是 0.52、在實驗室伺服器上是 0.25；2,000 pkt/s 鏈路從 0.1× 起跑時分別是 0.94 和 0.02。
對要實際部署的 controller 來說，行為會隨訓練過程的偶然細節改變，本身就是可靠性問題。

**和先前研究的比較。**

| [12] 的發現 | 我們的結果 |
|---|---|
| Learned controllers 在 training range 外失去 fairness | 有重現，而且在 range 之內也觀察到 |
| Learned controllers 對 random loss 比 CUBIC 和 BBRv3 耐受 | 對 CUBIC 在 2 % loss 以下有重現（其中一個模型到 5 %）；對我們的簡化版 BBR 只有一個模型在 5 % 時成立 |

其他也和文獻一致的：Reno 不利於長 RTT flow、BBR 偏好長 RTT flow、小 buffer 時 BBR 壓過 CUBIC [7]、Vegas 在所有 buffer 大小下都輸給 CUBIC。

**尚未解決的問題。** 這些結果來自我們自己重新訓練的 Aurora。四個訓練出的模型（兩個 seeds × 兩台電腦）行為相同，但原作者的模型仍可能不同。

## 7. 快速開始（Ubuntu）

需要 Python 3.10 以上，全部只用 CPU。從全新的 Ubuntu 電腦到 GitHub Pages 的詳細步驟見 [docs/SETUP.zh-TW.md](docs/SETUP.zh-TW.md)。

```bash
git clone https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence.git
cd uc_cs6043_learned-cc-convergence
make install                 # 建立 .venv，安裝 CPU PyTorch、Stable-Baselines3、pytest、ruff
source .venv/bin/activate

make test                    # 測試（約 10 秒）
make traces                  # 下載 Mahimahi LTE traces（13 MB）
ccsim validate               # E0
ccsim run --procs 4          # E1–E5，使用 models/ 裡訓練好的 policies（約 5 分鐘）
ccsim figures                # figures/*.png 和 results/summary.json
```

重新訓練 Aurora（每個 seed 約 20–60 分鐘，視 CPU 而定）：

```bash
ccsim train --seed 0 --steps 4000000
ccsim train --seed 1 --steps 4000000
```

手動跑一個情境：

```bash
ccsim sim --cc cubic aurora --bw 300 --delay 0.05 --duration 120 --stagger 30
```

## 8. 工程面

| 面向 | 內容 |
|---|---|
| **Simulation** | Discrete-event、packet-level simulator（heap-based event queue）；drop-tail queue、random loss、per-flow RTT；可依真實 trace 變化的容量，用累積容量曲線計算離開時間，封包會正確等過斷線 |
| **Protocols** | 依 RFC 與論文實作 Reno、CUBIC（RFC 9438）、Vegas、BBR（v1 state machine + v3 loss bound） |
| **Reinforcement learning** | 重現 Aurora observation、action、reward 的 Gymnasium 環境；Stable-Baselines3 PPO 訓練；訓練好的 policy 匯出成不需框架的 numpy JSON |
| **Experiment design** | 六組實驗對應明確的研究問題；多個 seeds；`multiprocessing` 平行執行；CI 用的 `--quick` 模式 |
| **Testing** | 27 個 pytest 測試：鏈路模型、trace 斷線、各演算法的課本行為、RL 環境介面、policy 存取、端到端流程，以及一個開發中發現的 CUBIC bug 的 regression test |
| **Code quality** | `src/` layout、type hints、`ruff` lint 與 format、可安裝的套件與 `ccsim` CLI |
| **CI/CD** | GitHub Actions：Python 3.10 和 3.12 上跑 lint 和測試，再跑 quick 實驗並上傳圖；另一個 workflow 把 demo 部署到 GitHub Pages |
| **Reproducibility** | 固定 seeds（hand-designed 結果跨電腦完全相同；同一台電腦重新訓練得到逐位元相同的 policy）、Makefile、Dockerfile、附上訓練好的 policies 和訓練曲線 |
| **Visualization** | 每組實驗的 Matplotlib 圖；播放模擬紀錄的互動式網頁 demo（Canvas） |

## 9. 進度

| 日期 | 工作 | 狀態 |
|---|---|---|
| 11/16–21 | Simulator、Reno、CUBIC、簡化版 BBR、Aurora；第一輪實驗；demo | 完成 |
| 11/22 | 重建成可安裝的套件，加上測試與 CI；Vegas；E1 收斂實驗；排除先後順序干擾的 E4 RTT 測試；五個演算法的結果 | 完成 |
| 11/23–25 | 照 IETF draft 實作 BBRv3（不含 ECN） | 完成 |
| 11/24–29 | Astraea（移植與訓練）；Jury（照論文實作與訓練） | Astraea 完成；Jury 改為未來工作 |
| 11/30–12/2 | 全部演算法重跑 E0–E5；更新圖和 demo | 完成 |
| 12/2–5 | 英文書面報告和簡報 | 進行中 |
| 12/6 | 繳交與報告 | |

若 Astraea 或 Jury 做不完，就列為 future work，結論只涵蓋實際測過的 controllers。

## 10. 未來方向

1. **讓 learned control 有明確的收斂機制**：像 Jury 的結構性機制，或保留 AIMD、只學習參數的 hybrid（Orca [8]）。
2. **LLM-based congestion control** [13, 14]：仍在早期，收斂性尚未被研究。
3. **在 testbed 上驗證**：Mininet 或真實主機。

## 11. 限制

- 結果來自單一 bottleneck 的 simulator，不是 testbed。
- Loss 偵測經過理想化：sender 在送出一個 RTT 後就知道封包遺失；沒有 timeout、沒有 SACK。
- Learned controllers 由我們重新訓練或重新實作，可能和原作者的模型不同。
- BBR 是簡化版（v1 state machine + v3 loss bound）；CUBIC 沒有 HyStart；Vegas 的 slow start 經過簡化。
- 為了讓 Python simulator 夠快，速率設得較低（每秒數百個封包），和 Aurora 自己的 simulator 相同。

## 12. 參考文獻

參考文獻清單與英文版相同，見 [README.md 第 12 節](README.md#12-references)。

## 致謝

鏈路模型以及 Aurora 的 observation 和 reward 定義，參照 [5] 公開的程式碼（Apache-2.0），見 [NOTICE](NOTICE)。
LTE traces 來自 Mahimahi [15]（GPL-3.0），執行時才下載，不在本 repository 中重新散布。
