# Python ASCII Animations

A collection of real-time procedural ASCII animations built with **Python**, **NumPy**, and **Pygame**.

## Included Scenes

| Script | Style | Description |
| --- | --- | --- |
| `christmas_tree.py` | 3D ASCII Point Cloud | Rotating 3D Christmas tree with snow disc, spiral garland, gift boxes, glossy ornaments, twinkling fairy lights, and falling snow. |
| `snow_couple.py` | 2D ASCII Animation | Animated snowman & snowgirl under an aurora sky with shooting stars, fireworks, snow impact bursts, and a glowing heart. |

## Prerequisites

- **Python 3.10+**
- `numpy`
- `pygame-ce` (or `pygame`)

## Quick Start

1. **Clone this repository**

   ```bash
   git clone https://github.com/chwonghao/python-ascii.git
   cd python-ascii
   ```

2. **(Optional) Create and activate a virtual environment**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run an animation**

   ```bash
   python christmas_tree.py
   python snow_couple.py
   ```

## Keyboard Controls

| Key | Action |
| --- | --- |
| `Space` | Pause / Resume animation |
| `R` | Restart animation from `0.0s` |
| `Esc` | Quit |
