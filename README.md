<div align="center">

<a href="https://dorl.ca/robotics">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/dorl-logo-dark.png" />
    <img src="docs/media/dorl-logo.png" height="42" alt="DORL Robotics Lab" />
  </picture>
</a>

# HomeLoop

**A Simulation Framework and Benchmark for Robot–IoT Coordination in Everyday Domestic Assistance and Safety**

[Ramy ElMallah](https://ramye.com) · Marc Bishara · Hyegang Kim · Yuxi Zhang · Chongyu Zhu · Chi-Guhn Lee<br/>
[DORL Robotics Lab](https://dorl.ca/robotics) · University of Toronto

<p align="center">
  <a href="https://arxiv.org/abs/2611.08914"><img src="https://img.shields.io/badge/arXiv-2611.08914-b31b1b.svg" alt="arXiv" /></a>
  <a href="https://arxiv.org/pdf/2611.08914"><img src="https://img.shields.io/badge/Paper-PDF-1b5e4a.svg" alt="Paper PDF" /></a>
  <a href="https://ramye.com/homeloop"><img src="https://img.shields.io/badge/Website-Interactive%20Rollouts-23577a.svg" alt="Website" /></a>
  <a href="https://huggingface.co/datasets/DORLR/homeloop-data"><img src="https://img.shields.io/badge/Hugging%20Face-homeloop--data-ffd21e.svg?logo=huggingface&logoColor=black" alt="Dataset" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-4c566a.svg" alt="License" /></a>
</p>

<img src="docs/media/teaser.gif" width="100%" alt="HomeLoop 3D smart-home simulation" />

</div>

**HomeLoop** brings mobile manipulators, networked smart-home sensors and actuators, fixed house cameras, wearables, residents, and evolving physical hazards into one 3D home in **NVIDIA Isaac Sim 5.1**. Agents wake on ambiguous household events (a smoke or leak alarm, a fall-watch alert, a doorbell, an appliance finishing, or a resident message) and act exclusively through seven standalone Python services that mirror a physical Home Assistant + robot SDK deployment.

## Highlights

<img src="docs/media/robots.jpg" width="100%" alt="Five supported robot bodies in HomeLoop" />
<p align="center"><sub><b>Five robot bodies sharing one skill interface:</b> Unitree G1-D (<code>g1_d</code>) · Unitree G1 EDU (<code>g1</code>) · Boston Dynamics Spot + Arm (<code>spot</code>) · PAL TIAGo (<code>tiago</code>) · Hello Robot Stretch 4 (<code>stretch</code>)</sub></p>

<img src="docs/media/homes.jpg" width="100%" alt="Furnished 3D homes generated from real floor plans" />

- **2,000+ Furnished 3D Homes**: Over 2,000 apartments generated from real Swiss Dwellings architectural floor plans with articulated appliances, fixtures, switches, sensors, and dome cameras, plus a 14-camera single-story benchmark `house`.
- **20 Networked Device Types & 30 Hz Dynamics**: Smoke, leak, contact, doorbell, and soil sensors; stoves, water valves, locks, garage doors, blinds, curtains, thermostats, plugs, switches, lights, washers, dryers, IR dome cameras (`none`, `mask_people`, or `block` privacy), smart watches, and help buttons, paired with continuous thermal/smoke/fire, water-leak, lighting, and resident activity models.
- **7 Modular Python Services (26 Skills)**: `hub`, `cameras`, `robot`, `perception` (visibility-gated by pixel area, occlusion, and illumination), `wearables`, `messaging`, and `clock`.
- **24 Tasks & Runtime Temporal-Logic Scoring**: 20 core tasks across five household categories (`hazards`, `requests`, `entry`, `wellbeing`, `chores`) plus 4 competing-priority and multi-resident tasks, evaluated from simulated world state using finite-trace LTL (`G`, `F`, `¬F`) with per-skill action costs.

## Installation

Requires **NVIDIA Isaac Sim 5.1** (Python 3.11):

```bash
# 1. Fetch redistributable 3D assets from Hugging Face (pinned in assets.lock)
python -m pip install -r scripts/requirements-assets.txt
python scripts/fetch_assets.py

# 2. Fetch and assemble NVIDIA Omniverse props, character rigs, and Spot locally
scripts/start.sh scripts/fetch_nvidia_assets.py
```

For VLM agents, install `scripts/requirements-models.txt` and configure API keys in `.env` (see `.env.example`). For W&B logging, install `scripts/requirements-wandb.txt`.

## Quickstart

**Run an episode** (scripted baseline or any configured VLM in `configs/agents/`):

```bash
scripts/start.sh scripts/run.py --agent scripted --videos \
  --episode house handle_smoke_alarm g1_d 0

# Evaluate a VLM agent (supports --cost-aware, --no-images, --withhold hub cameras ...)
scripts/start.sh scripts/run.py --agent gemma --videos robot \
  --episode house smoke_while_cooking g1_d 0
```

**Interactive live console** (viewport / WebRTC stream + HTTP camera feed viewer):

```bash
scripts/start.sh scripts/console.py
```

```python
load("house", "handle_smoke_alarm", "g1_d")
vms(8080)                                             # live camera feeds on http://localhost:8080
call("hub.list_devices")
call("hub.set_state", device="stove", state={"on": False})
play(); pause(); step(5); events(); check()
```

**Re-furnish apartments at new random seeds** (from Swiss Dwellings `geometries.csv`):

```bash
python asset_pipeline/build_homes.py /path/to/geometries.csv \
  --count 3400 --keep 2100 --seed 1 --corpus configs/homes/sd_v1
```

## Repository Structure

```text
homeloop/         episode loop, runtime LTLf monitor, skill pricing, 7 services, agents, and Isaac Sim entities
configs/          catalog, 2,000+ homes, scenarios, 24 tasks, skill costs, models, and prompts
asset_pipeline/   local NVIDIA asset assembly and multi-seed Swiss Dwellings home furnisher
scripts/          CLI entry points (run, console, fetch_assets, fetch_nvidia_assets, applicable, cutaways, smoke, grid)
docs/             offline applicability rules (applicability.md) and parameter/asset sources (citations.md)
```

## Licenses

- **Code**: [Apache License 2.0](LICENSE).
- **Redistributed 3D Assets ([`DORLR/homeloop-data`](https://huggingface.co/datasets/DORLR/homeloop-data))**: **CC BY-NC 4.0** for non-commercial research (Swiss Dwellings CC BY 4.0, ABO CC BY 4.0, HSSD CC BY-NC 4.0, ArtVIP Apache-2.0, ambientCG / Poly Haven CC0, and open-source robot descriptions; see [docs/citations.md](docs/citations.md)).
- **NVIDIA Assets**: Assembled locally from NVIDIA's public content server via `scripts/fetch_nvidia_assets.py` under NVIDIA's Omniverse License Agreement and never redistributed.

## Citation

```bibtex
@article{elmallah2026homeloop,
  title   = {HomeLoop: A Simulation Framework and Benchmark for
             Robot--IoT Coordination in Everyday Domestic
             Assistance and Safety},
  author  = {ElMallah, Ramy and Bishara, Marc and Kim, Hyegang and
             Zhang, Yuxi and Zhu, Chongyu and Lee, Chi-Guhn},
  journal = {arXiv preprint arXiv:2611.08914},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.08914}
}
```
