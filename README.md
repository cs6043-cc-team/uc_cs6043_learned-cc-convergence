# Why Do Learned Congestion Controllers Fail to Generalize?

**A Convergence Analysis Through AIMD Theory**

[![CI](https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence/actions/workflows/ci.yml/badge.svg)](https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CS 6043 Computer Networking (Fall 2026), University of Cincinnati — term project, programming track
Team: Yu-Wen Chen, Yu-Chih Chen · Final report and presentation: **2026-12-06**

[Live demo](https://cs6043-cc-team.github.io/uc_cs6043_learned-cc-convergence/) · [Setup guide](docs/SETUP.md)

A packet-level network simulator, five congestion control algorithms (one of them learned with
reinforcement learning), and a set of experiments asking one question: **does a learned congestion
controller converge the way AIMD does?**

<p align="center"><img src="figures/e5_phase_plane.png" alt="Chiu-Jain phase plane: Reno, CUBIC and BBR converge to the fair point; Vegas favours the second flow; Aurora stays near where it started" width="100%"></p>

---

## Contents

1. [Research question](#1-research-question)
2. [Background](#2-background)
3. [Algorithms and why we chose them](#3-algorithms-and-why-we-chose-them)
4. [Evaluation framework](#4-evaluation-framework)
5. [Experiments](#5-experiments)
6. [Results and discussion](#6-results)
7. [Quick start (Ubuntu)](#7-quick-start-ubuntu)
8. [Engineering](#8-engineering)
9. [Plan and status](#9-plan-and-status)
10. [Future directions](#10-future-directions)
11. [Limitations](#11-limitations)
12. [References](#12-references)

---

## 1. Research question

> **Can a learned congestion controller converge the way AIMD does — to full use of the bottleneck
> and to a fair share among flows — from any starting point?**

The proposal asked why learned controllers fail to generalize. The first round of experiments
showed that the failure is not limited to unseen networks: it appears inside the training range
too, and it looks like a failure to **converge**. That is the question this project now studies.

We treat convergence as a **necessary condition** for deploying a congestion controller: a
controller that ends up wherever it happens to start cannot be trusted on a shared network. It is
not a sufficient condition; computational cost, safety and interpretability also matter.

The project has two parts:

1. **Reproduce** the problems recent studies report for learned controllers — unfairness and
   instability, especially outside the training range [12] — in one controlled simulator.
2. **Explain** them with course theory: AIMD's convergence proof (Chiu & Jain [6]) and the
   Chiu–Jain phase plane.

We do not propose a new algorithm.

## 2. Background

### 2.1 Terms

| Term | Meaning |
|---|---|
| **Bottleneck bandwidth** | Capacity of the slowest link on the path, shared by every flow crossing it |
| **RTT** / **base RTT** | Round-trip time / round-trip time with empty queues |
| **BDP** (bandwidth-delay product) | Bottleneck bandwidth × base RTT: data needed to keep the path exactly full |
| **Sending rate** / **throughput** | How fast the sender injects packets / how fast they arrive at the receiver |
| **Queue** | Buffer in front of the bottleneck. A **drop-tail** queue discards arrivals when full |
| **Congestion loss** / **random loss** | Drop caused by a full queue / drop unrelated to congestion (e.g. wireless) |

### 2.2 What congestion control is for

When the sending rate exceeds the bottleneck bandwidth, the excess waits in the queue and the RTT
grows; when the queue is full, packets are dropped. When the sending rate is below the bottleneck
bandwidth, the link sits idle.

The goal is not an empty queue. A small queue absorbs bursts, and loss-based algorithms even need
to fill it to detect congestion. The goal is the **ideal operating point** (Kleinrock):

> sending rate ≈ bottleneck bandwidth, and the queue stays small.

A congestion controller therefore has three jobs:

| Job | Meaning |
|---|---|
| **J1 Find** the ideal operating point | Reach it without knowing the bottleneck bandwidth |
| **J2 Stay** near it | Keep utilization high and the queue small as conditions change |
| **J3 Share** it | When many flows share the bottleneck, each gets an equal part |

**Convergence** means doing J1 and J3 **from any starting point**.

AIMD has this property by construction. Additive increase raises all flows by the same amount;
multiplicative decrease cuts the larger flow by more than the smaller one. Every loss event
therefore moves two flows closer to the fairness line (Chiu & Jain [6]).

## 3. Algorithms and why we chose them

Congestion control algorithms are grouped by the signal they react to. We pick a representative of
each group, plus learned controllers that differ in **where convergence is supposed to come from**.

| Algorithm | Year | Family | Signal | Convergence mechanism | Why it represents the field | Status |
|---|---|---|---|---|---|---|
| **Reno** [1] | 1990 | Loss-based | Packet loss | AIMD, proven [6] | Theoretical reference | Implemented |
| **CUBIC** [2] | 2008 | Loss-based | Packet loss | Multiplicative decrease (×0.7) | Default in Linux, Windows, macOS | Implemented |
| **Vegas** [3] | 1995 | Delay-based | RTT increase | Keeps α–β packets queued per flow | Original delay-based design | Implemented |
| **BBR** [4] | 2016 / v3 2023 | Model-based | Estimated bandwidth + min RTT | Periodic probing and draining | Current hand-designed alternative | Implemented (BBRv3, IETF draft, no ECN) |
| **Aurora** [5] | 2019 | Learned, single-agent RL | Latency and send/receive statistics | None; reward covers only its own flow | First deep-RL controller; baseline for later learned work | Implemented |
| **Astraea** [10] | 2024 | Learned, multi-agent RL | Local observations | Fairness and stability **in the reward** | Fixes fairness at the reward level | Implemented (our re-implementation) |
| **Jury** [11] | 2025 | Learned + fixed rule | Latency and loss | Model outputs a range; a **fixed rule** backs off large flows | Fixes fairness at the structure level | Future work |

This set separates two questions — *is it learned?* and *does it have an explicit convergence mechanism?*

| | No explicit convergence mechanism | Explicit convergence mechanism |
|---|---|---|
| **Hand-designed** | — | Reno, CUBIC, Vegas, BBR |
| **Learned** | Aurora (none), Astraea (reward only) | Jury |

**Not included:** Copa [18] (Vegas already represents delay-based control); Orca [8] (depends on the
Linux kernel's CUBIC); Sage [9] (needs a large offline dataset); Mutant [19] (no public code);
L4S / TCP Prague [20] (needs ECN, which the simulator does not model); LLM-based controllers
[13, 14] (2026 preprints, future work).

## 4. Evaluation framework

| Job | Metric | How measured |
|---|---|---|
| J1 Find | **Convergence**: does the end point depend on the starting point? | Start one flow at 0.1–2× the bottleneck bandwidth; compare end points |
| J2 Stay | **Utilization** = throughput ÷ bottleneck bandwidth | Mean over the second part of each run |
| J2 Stay | **Latency** = RTT ÷ base RTT; 95th-percentile RTT | Queueing delay |
| J2 Stay | **Loss rate** | Lost ÷ sent |
| J3 Share | **Jain's fairness index** J = (Σxᵢ)² / (n·Σxᵢ²) | 1 = equal shares; 1/n = one flow takes all |
| J3 Share | **Chiu–Jain phase plane** | Trajectory of (flow 1, flow 2) throughput against the fairness and efficiency lines |

Every metric is reported inside and outside the learned controller's **training range**
(bandwidth 100–500 pkt/s, one-way delay 50–500 ms, random loss 0–5 %).

## 5. Experiments

| | Question | Setup |
|---|---|---|
| **E0** Validation | Does the simulator reproduce textbook behaviour? | Reno sawtooth; CUBIC growth curve; Reno vs. the Mathis formula [17]; Vegas holds α–β queued packets; two flows of each classic algorithm converge |
| **E1** Find (J1) | Does the end point depend on the start? | One flow, initial rate 0.1–2× bottleneck bandwidth, on four links inside and outside the training range |
| **E2** Stay (J2) | Does it adapt to different links? | One flow; bandwidth 25–4,000 pkt/s; one-way delay 5 ms–1 s; three real LTE traces [15], raw and rescaled |
| **E3** Random loss (J2) | Does non-congestion loss push it off the point? | One flow; random loss 0–10 % |
| **E4** Share (J3) | Do flows converge to equal shares? | 2 and 4 flows of one algorithm with staggered starts; two flows with 2× and 4× RTT starting together; one flow vs. one CUBIC flow at 0.5–5 BDP of buffer, both start orders |
| **E5** Phase plane (J1 + J3) | Do two flows move toward the fair point? | Two flows from five unequal starting rates |

Single-flow runs use 3 random seeds and multi-flow runs 5; learned controllers are trained with 2 seeds.

**Hypothesis.** Controllers with an explicit convergence mechanism (Reno, CUBIC, Vegas, BBR, Jury)
converge inside and outside the training range; controllers whose fairness exists only in the
reward (Aurora, Astraea) converge, if at all, only inside it. This hypothesis is ours: it is
motivated by [10, 11, 12] but not stated in any of them.

## 6. Results

All numbers come from the runs in this repository on the lab server (`ccsim run`, then `ccsim figures`;
full table in `results/summary.json`). "Aurora" gives the range over the two trained seeds.

### E0 Validation — the simulator reproduces textbook behaviour

| Check | Result |
|---|---|
| Reno cwnd: AIMD sawtooth halving at BDP + queue; CUBIC: concave/convex growth around W_max | Reproduced: [`figures/validate_windows.png`](figures/validate_windows.png) |
| Reno throughput under random loss vs. the Mathis formula [17] | within 5–11 % for p = 0.2–5 % |
| Vegas keeps α–β packets queued | 4.0 packets (α = 2, β = 4) |
| Two flows of each classic algorithm, second starts 20 s later | Jain's index: Reno 1.000, CUBIC 0.983, Vegas 0.977, BBR 0.997 |

### E1 Find — Aurora's end point depends on where it starts

![E1](figures/e1_convergence.png)

| Link | In training range? | Reno, CUBIC, Vegas, BBR | Aurora |
|---|---|---|---|
| 50 pkt/s, 50 ms | No | 0.98–1.00 utilization from every start | 0.47 from every start: converges, but to the wrong point |
| 300 pkt/s, 50 ms | **Yes** | 0.98–1.00 from every start | 0.09 when started at ≤ 0.25–0.5× capacity; ≈ 1.00 otherwise |
| 300 pkt/s, 250 ms | **Yes** | 0.91–1.00 from every start | 0.04–0.09 from 0.1×, 0.45–0.79 from 0.25×, 0.93–0.99 from 0.5×, ≈ 1.00 from ≥ 1× |
| 2,000 pkt/s, 50 ms | No | 0.97–1.00 from every start | seed 0: 0.02 from 0.1×, 1.00 otherwise; seed 1: 0.99–1.00 |

Started above capacity (1.5–2×), Aurora fills the link but keeps **5.1–12.2 % loss** for the whole run on
every link; the hand-designed algorithms stay at about 1 % or less. Started well below capacity, it stays
there. The spread of final utilization across starting points is ≤ 0.001 for every hand-designed
algorithm and up to **0.98** for Aurora.

### E2 Stay — Aurora underuses links inside its own training range

![E2](figures/e2_link_sweep.png)

| Bandwidth (pkt/s) | 25 | 50 | 100 | 200 | 300 | 500 | 1,000–4,000 |
|---|---|---|---|---|---|---|---|
| In training range? | No | No | Yes | Yes | Yes | Yes | No |
| Reno / CUBIC / Vegas | 0.69 / 0.84 / 0.90 | 0.99 / 1.00 / 1.00 | ≥ 0.99 | ≥ 0.99 | ≥ 0.99 | ≥ 0.99 | 1.00 |
| BBR | 0.98 | 0.99 | 0.98 | 0.98 | 0.97 | 0.97 | 0.97 |
| Aurora | 0.80–0.81 | 0.47 | 0.25–0.75 | 0.71 | 0.70 | 0.99–1.00 | 1.00 |

On fast links Aurora fills the pipe but keeps 2.3–2.8 % loss, where CUBIC stays below 0.1 % and BBR and Vegas at 0.
On real LTE traces ([`figures/e2_traces.png`](figures/e2_traces.png)) every hand-designed algorithm reaches
0.89–1.00 utilization; Aurora reaches 0.65–0.94 on the raw traces and **0.13–0.93** when they are rescaled to a
300 pkt/s mean, which is inside its training range.

### E3 Random loss — Aurora tolerates it up to a point, starting from 70 %

![E3](figures/e3_random_loss.png)

| Random loss | 0 % | 1 % | 2 % | 3 % | 5 % | 10 % |
|---|---|---|---|---|---|---|
| Reno | 1.00 | 0.41 | 0.29 | 0.24 | 0.18 | 0.12 |
| CUBIC | 1.00 | 0.44 | 0.32 | 0.26 | 0.19 | 0.12 |
| Vegas | 1.00 | 0.63 | 0.45 | 0.37 | 0.30 | 0.21 |
| BBR (simplified v3) | 0.97 | 0.99 | 0.95 | 0.87 | 0.59 | 0.20 |
| BBR (v1 behaviour) | 0.97 | 0.99 | 0.98 | 0.97 | 0.96 | 0.91 |
| Aurora | 0.70 | 0.70 | 0.70 | 0.53–0.69 | 0.12–0.68 | 0.08 |

Loss-based algorithms collapse as the Mathis formula predicts. Both Aurora models ignore 0–2 % loss, so
they beat CUBIC there; one model holds up to 5 %, the other drops at 3 %. Neither uses more than 70 % of
this link to begin with. This partly reproduces [12].

### E4 Share — Aurora flows do not share

![E4](figures/e4_fairness.png)

| Jain's index | Reno | CUBIC | Vegas | BBR | Aurora |
|---|---|---|---|---|---|
| 2 flows, staggered starts | 1.000 | 0.999 | 0.976 | 1.000 | 0.57–0.63 |
| 4 flows, staggered starts | 1.000 | 0.991 | 0.715 | 0.973 | 0.46–0.54 |

With two flows starting **together** at 2× and 4× RTT (the earlier version of this test confounded RTT
with start order), the long-RTT flow's share is 0.24–0.39 for Reno (the classic RTT bias), 0.44–0.45 for
CUBIC (RTT-fair by design), 0.82–0.90 for BBR (bias toward long RTT, as reported in the literature) and
**0.98** for Aurora. Against one CUBIC flow, Aurora takes 37–51 % of the link; BBR takes 84–88 % with shallow
buffers and 47–49 % with deep ones, consistent with [7].

### E5 Phase plane — hand-designed flows move to the fair point, Aurora stays put

![E5](figures/e5_phase_plane.png)

| Start (× capacity) | Reno | CUBIC | BBR | Vegas | Aurora seed 0 | Aurora seed 1 |
|---|---|---|---|---|---|---|
| (0.8, 0.2) | (150, 150) | (164, 136) | (149, 145) | (41, 259) | (276, 24) | (274, 25) |
| (0.5, 0.5) | (150, 150) | (134, 166) | (155, 138) | (61, 239) | (27, 27) | **(25, 274)** |
| (0.3, 0.1) | (150, 150) | (143, 157) | (146, 147) | (89, 211) | (27, 27) | (27, 27) |

End points in pkt/s on a 300 pkt/s link. Reno lands exactly on the fair point from every start, CUBIC and BBR
close to it. Aurora ends where it started: the larger flow stays larger, two flows started low both stay at
9 % of the link, and in one case two flows started at **identical** rates end at 25 and 274 pkt/s.

### Discussion

**The working explanation.** AIMD removes the dependence on the starting point by construction:
multiplicative decrease cuts the larger flow by more, so each loss event moves two flows toward the fairness
line. Aurora's reward scores only its own throughput, latency and loss. Nothing in it rewards moving toward
a fair share, and from the policy's point of view holding the current rate is a locally safe choice:
once queueing delay and loss are stable, its observations no longer change, and neither does its action.
The single-flow failures (E1, E2) and the multi-flow failures (E4, E5) are two faces of the same missing
convergence property.

**Not only outside the training range.** The proposal expected failures outside the training range. In our
runs Aurora fails *inside* it as well (100–300 pkt/s, 50–250 ms), and outside it at 50 pkt/s it converges
reliably — to the wrong point. "Fail to generalize" is therefore better described as "fail to converge".

**An explicit mechanism is necessary but not sufficient.** Vegas has a convergence rule — each flow keeps
α–β packets queued — yet it is the least fair hand-designed algorithm here (Jain 0.715 with 4 flows; in E5
the second flow always ends with 70–87 % of the link). Its rule depends on an accurate estimate of the base
RTT, and a flow that starts while the queue is already occupied overestimates it and claims more. This is a
known Vegas weakness, and it refines our hypothesis: a convergence mechanism helps only when the signal it
relies on is measured correctly. Jury's fixed rule, which relies on an estimate of each flow's bandwidth
share, should be examined with this in mind.

**Same code, different machine.** We ran the whole pipeline twice: once in a development environment and
once on the lab server, where Aurora was retrained from scratch with the same seeds but different PyTorch
builds and CPUs. Every hand-designed result was identical to the last digit. Aurora's qualitative behaviour
was the same, but individual numbers moved: utilization at 100 pkt/s was 0.52 in the first run and 0.25 on the
lab server; from 0.1× capacity on the 2,000 pkt/s link it was 0.94 and 0.02. For a deployed controller, a
policy whose behaviour depends on incidental details of its training run is itself a reliability problem.

**Agreement with prior work.**

| Finding in [12] | Our result |
|---|---|
| Learned controllers lose fairness outside the training range | Reproduced, and also observed inside the training range |
| Learned controllers resist random loss better than CUBIC and BBRv3 | Reproduced against CUBIC up to 2 % loss (one model up to 5 %); against our simplified BBR only by one model at 5 % |

Also consistent with the literature: Reno's bias against long-RTT flows, BBR's bias toward them, BBR's
dominance over CUBIC in shallow buffers [7], and Vegas losing to CUBIC in every buffer size.

**Open question.** These results come from Aurora retrained by us. Four trained models (two seeds on two
machines) show the same behaviour, but the authors' original model may differ.

## 7. Quick start (Ubuntu)

Requires Python 3.10+. Everything runs on a CPU; the policy network is a 32-16 MLP.
A step-by-step setup guide, from a fresh Ubuntu machine to GitHub Pages, is in [docs/SETUP.md](docs/SETUP.md).

```bash
git clone https://github.com/cs6043-cc-team/uc_cs6043_learned-cc-convergence.git
cd uc_cs6043_learned-cc-convergence
make install                 # .venv with CPU PyTorch, Stable-Baselines3, pytest, ruff
source .venv/bin/activate

make test                    # unit + integration tests (about 10 s)
make traces                  # download the Mahimahi LTE traces (13 MB)
ccsim validate               # E0: textbook checks, writes figures/validate_*.png
ccsim run --procs 4          # E1-E5 with the trained policies in models/ (about 5 min)
ccsim figures                # figures/*.png and results/summary.json
```

Retrain Aurora instead of using the shipped policies (about 20–60 min per seed on one core, depending on the CPU; on the same machine and software versions, the same seed gives a bit-for-bit identical policy):

```bash
ccsim train --seed 0 --steps 4000000     # -> models/aurora_s0_policy.json
ccsim train --seed 1 --steps 4000000
```

Try one scenario by hand:

```bash
ccsim sim --cc cubic aurora --bw 300 --delay 0.05 --duration 120 --stagger 30
ccsim sim --cc vegas --bw 1000 --loss 0.01
```

With Docker instead of a virtual environment:

```bash
docker build -t ccsim .
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" \
    -v "$PWD/traces:/app/traces" ccsim run --procs 4
```

Regenerate the demo data and view it locally:

```bash
ccsim demo --policy models/aurora_s0_policy.json
python -m http.server -d demo 8000      # open http://localhost:8000
```

## 8. Engineering

| Area | What is in the repository |
|---|---|
| **Simulation** | Discrete-event, packet-level simulator with a heap-based event queue; drop-tail queue, random loss, per-flow RTT offsets; time-varying capacity from real traces, with departure times solved on the cumulative-capacity curve so packets wait through outages |
| **Protocols** | Reno, CUBIC (RFC 9438), Vegas, BBR (v1 state machine + v3 loss bound), implemented from the RFCs and papers |
| **Reinforcement learning** | Gymnasium environment reproducing Aurora's observation, action and reward; PPO training with Stable-Baselines3; trained policies exported to framework-free numpy JSON for inference |
| **Experiment design** | Six experiments mapped to explicit research questions; multiple seeds; parallel execution with `multiprocessing`; a `--quick` mode for CI |
| **Testing** | 27 pytest tests: link model, trace outages, each algorithm's textbook behaviour, RL environment contract, policy round-trip, end-to-end pipeline, and a regression test for a CUBIC bug found during development |
| **Code quality** | `src/` layout, type hints, `ruff` lint and format, installable package with a `ccsim` CLI |
| **CI/CD** | GitHub Actions: lint and tests on Python 3.10 and 3.12, then a quick experiment run whose figures are uploaded as an artifact; a second workflow deploys the demo to GitHub Pages |
| **Reproducibility** | Seeded runs (hand-designed results identical across machines; retraining on the same machine reproduces a policy bit for bit), Makefile targets, Dockerfile, shipped trained policies and training curves |
| **Visualization** | Matplotlib figures per experiment; an interactive browser demo (Canvas) that replays logged runs |

Repository layout:

```
src/ccsim/
  network.py          simulator: link, queue, event loop, logging
  senders/classic.py  Reno, CUBIC, Vegas, BBR
  senders/aurora.py   Aurora sender and numpy policy
  env.py              Gymnasium training environment
  train.py            PPO training
  experiments.py      E1-E5
  validate.py         E0
  figures.py          plots and summary
  demo_export.py      data for the demo page
  cli.py              `ccsim` command
tests/                pytest suite
models/               trained Aurora policies and training curves
demo/                 interactive replay page (GitHub Pages)
figures/, results/    outputs
scripts/get_traces.sh trace download
```

## 9. Plan and status

| Dates | Work | Status |
|---|---|---|
| Nov 16–21 | Simulator, Reno, CUBIC, simplified BBR, Aurora; first experiments; demo | Done |
| Nov 22 | Repository rebuilt as an installable package with tests and CI; Vegas; E1 convergence experiment; E4 RTT test without the start-order confound; results for five algorithms | Done |
| Nov 23–25 | BBRv3 per the IETF draft (no ECN) | Done |
| Nov 24–29 | Astraea (port and train); Jury (implement from the paper and train) | Astraea done; Jury moved to future work |
| Nov 30–Dec 2 | Rerun E0–E5 with all algorithms; update figures and demo | Done |
| Dec 2–5 | Final report and slides (English) | In progress |
| Dec 6 | Submission and presentation | |

If Astraea or Jury cannot be finished, it becomes future work and the conclusions are limited to
the controllers actually tested.

## 10. Future directions

1. **Explicit convergence for learned control**: structural mechanisms like Jury's, or hybrids that
   keep AIMD and learn only its parameters (Orca [8]).
2. **LLM-based congestion control** [13, 14]: early work whose convergence has not been studied.
3. **Testbed validation** on Mininet or real hosts.

## 11. Limitations

- Results come from a simulator with one bottleneck, not a testbed.
- Loss detection is idealized: a sender learns of a lost packet one RTT after sending it; no timeouts, no SACK.
- Learned controllers are retrained or re-implemented by us and may differ from the authors' models.
- BBR is a simplified version (v1 state machine + v3 loss bound); CUBIC has no HyStart; Vegas uses a simplified slow start.
- Rates are low (hundreds of packets per second) to keep the Python simulator fast, as in Aurora's own simulator.

## 12. References

1. M. Allman, V. Paxson, E. Blanton. *TCP Congestion Control.* RFC 5681, 2009.
2. L. Xu, S. Ha, I. Rhee, V. Goel, L. Eggert. *CUBIC for Fast and Long-Distance Networks.* RFC 9438, 2023.
3. L. S. Brakmo, L. L. Peterson. *TCP Vegas: End to End Congestion Avoidance on a Global Internet.* IEEE JSAC 13(8), 1995.
4. N. Cardwell, Y. Cheng, C. S. Gunn, S. H. Yeganeh, V. Jacobson. *BBR: Congestion-Based Congestion Control.* ACM Queue 14(5), 2016; N. Cardwell, I. Swett, J. Beshay. *BBR Congestion Control.* IETF Internet-Draft draft-ietf-ccwg-bbr-06, 2026 (work in progress).
5. N. Jay, N. Rotman, B. Godfrey, M. Schapira, A. Tamar. *A Deep Reinforcement Learning Perspective on Internet Congestion Control.* ICML 2019. https://github.com/PCCproject/PCC-RL
6. D.-M. Chiu, R. Jain. *Analysis of the Increase and Decrease Algorithms for Congestion Avoidance in Computer Networks.* Computer Networks and ISDN Systems 17(1), 1989.
7. R. Ware, M. K. Mukerjee, S. Seshan, J. Sherry. *Modeling BBR's Interactions with Loss-Based Congestion Control.* IMC 2019.
8. S. Abbasloo, C.-Y. Yen, H. J. Chao. *Classic Meets Modern: A Pragmatic Learning-Based Congestion Control for the Internet.* SIGCOMM 2020.
9. C.-Y. Yen, S. Abbasloo, H. J. Chao. *Computers Can Learn from the Heuristic Designs and Master Internet Congestion Control.* SIGCOMM 2023.
10. X. Liao, H. Tian, C. Zeng, X. Wan, K. Chen. *Astraea: Towards Fair and Efficient Learning-based Congestion Control.* EuroSys 2024. arXiv:2403.01798.
11. H. Tian et al. *Achieving Fairness Generalizability for Learning-based Congestion Control with Jury.* EuroSys 2025.
12. M. Mazilu, L. Giacomoni, G. Parisis. *Learning-Based vs Human-Derived Congestion Control: An In-Depth Experimental Study.* arXiv:2510.25105, 2025. Extends L. Giacomoni, G. Parisis, *Reinforcement Learning-based Congestion Control: A Systematic Evaluation of Fairness, Efficiency and Responsiveness*, IEEE INFOCOM 2024.
13. X. Qin, Y. Wang, L. Shangguan. *CCA Reimagined: An Exploratory Study of Large Language Models for Congestion Control.* arXiv:2604.03857, 2026.
14. N. Rozen-Schiff, L. Schiff, S. Schmid. *Utility Function is All You Need: LLM-based Congestion Control.* arXiv:2603.10357, 2026.
15. R. Netravali et al. *Mahimahi: Accurate Record-and-Replay for HTTP.* USENIX ATC 2015. https://github.com/ravinet/mahimahi
16. S. Floyd, V. Jacobson. *On Traffic Phase Effects in Packet-Switched Gateways.* Internetworking: Research and Experience 3(3), 1992.
17. M. Mathis, J. Semke, J. Mahdavi, T. Ott. *The Macroscopic Behavior of the TCP Congestion Avoidance Algorithm.* ACM SIGCOMM CCR 27(3), 1997.
18. V. Arun, H. Balakrishnan. *Copa: Practical Delay-Based Congestion Control for the Internet.* NSDI 2018.
19. L. Pappone, A. Sacco, F. Esposito. *Mutant: Learning Congestion Control from Existing Protocols via Online Reinforcement Learning.* NSDI 2025.
20. B. Briscoe, K. De Schepper, M. Bagnulo, G. White. *Low Latency, Low Loss, and Scalable Throughput (L4S) Internet Service: Architecture.* RFC 9330, 2023.

## Acknowledgements

The link model and Aurora's observation and reward definitions follow the code released with [5]
(Apache-2.0); see [NOTICE](NOTICE). LTE traces come from Mahimahi [15] (GPL-3.0) and are downloaded
at run time, not redistributed.
