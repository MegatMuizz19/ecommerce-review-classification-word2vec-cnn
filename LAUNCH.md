# Running the App — Full Setup Guide

This walks through launching the Streamlit prototype from a completely fresh machine, with an explanation of *why* each step exists — not just the command to type. Written for Anaconda on Windows, since that's the most common setup, with notes for Mac/Linux where it differs.

If you just need the quick version for a machine that's already set up, see [Quick Relaunch](#quick-relaunch-after-first-setup) at the bottom.

---

## Step 1: Unzip the project somewhere sensible

Extract the project folder to a location without unusual characters if you can avoid it (e.g. `E:\Projects\shopee-review-classifier` rather than a path with spaces). Spaces in the path aren't fatal, but they mean every path reference later needs to be wrapped in quotes — easy to forget and a common source of confusing errors.

## Step 2: Open Anaconda Prompt (not a regular terminal)

**Why Anaconda specifically:** this project depends on TensorFlow, which needs a specific, fairly narrow range of Python versions to install correctly (currently Python 3.9–3.12; **not** the newest Python releases). Most systems' default/global Python is whatever the latest version installed happens to be — on a fresh Windows machine today that might be Python 3.13 or 3.14, which TensorFlow doesn't support yet. Using your system's default Python directly is what caused the earlier `ERROR: No matching distribution found for tensorflow` error.

Anaconda solves this by letting you create **isolated environments**, each with its own chosen Python version, independent of what's installed system-wide.

- Windows: search "Anaconda Prompt" in the Start Menu and open it.
- Mac/Linux: open Terminal (if `conda init` was run during install, `conda` commands should just work).

## Step 3: Navigate into the project folder

```powershell
cd /d "E:\Path\To\shopee-review-classifier\repo"
```

**Why `cd`:** your terminal always starts in some default location (usually your user home folder), not wherever you unzipped the project. `cd` ("change directory") moves your terminal's working location into the project folder, so that commands like `pip install -r requirements.txt` can actually find `requirements.txt` — which only exists inside that folder.

**Why `/d`:** on Windows, plain `cd` won't switch drives (e.g. from `C:` to `E:`) by itself — the `/d` flag tells it to do both (switch drive *and* change folder) in one command.

**Why quotes:** because the path contains a space (e.g. "FYP Project"), the terminal would otherwise interpret it as two separate arguments. Quotes keep it as one.

**Sanity check:** run `dir` (Windows) or `ls` (Mac/Linux) afterward — you should see `app`, `src`, `data`, `models`, `requirements.txt` listed directly. If you instead see a single folder like `repo`, you're one level too high — `cd` into that first.

## Step 4: Create an isolated environment with a compatible Python version

```powershell
conda create -n shopee-app python=3.10 -y
```

**Why this step:** this creates a self-contained Python 3.10 installation, walled off from your system's default Python and from any other projects you might have. `-n shopee-app` just names it; you could call it anything. `-y` auto-confirms the prompts so it doesn't stop and ask you to type `y` partway through.

**Why Python 3.10 specifically:** it's a version TensorFlow reliably supports, avoiding the version-mismatch error from Step 2's explanation. You only need to do this once — the environment persists on disk after you close the terminal.

## Step 5: Activate the environment

```powershell
conda activate shopee-app
```

**Why this matters, and matters every time:** creating an environment doesn't automatically "switch into" it — you have to explicitly activate it in each new terminal session. This is the step that's easy to forget after closing and reopening Anaconda Prompt, and it's exactly what caused the earlier numpy build error — packages were being installed into the wrong (base) environment, which still pointed at an incompatible Python version.

**How to confirm it worked:** your prompt should now show `(shopee-app)` at the very start of the line, e.g.:
```
(shopee-app) E:\Path\To\shopee-review-classifier\repo>
```
If it still says `(base)`, the activation didn't take — run the command again.

## Step 6: Install the project's dependencies

```powershell
pip install -r requirements.txt
```

**What this does:** `requirements.txt` lists every Python package the project needs (TensorFlow, Streamlit, pandas, etc.) along with version constraints, so `pip` installs compatible versions of each rather than you installing them one by one and guessing at compatible combinations.

**Why it can take a few minutes:** TensorFlow alone is a large package (several hundred MB), so don't worry if it looks like it's paused — as long as there's no error, it's working.

**This step only needs to run once per environment.** The packages are written to disk inside the `shopee-app` environment; closing the terminal doesn't remove them.

## Step 7: Launch the app

```powershell
streamlit run app/app.py
```

**What this does:** starts a small local web server on your machine and opens the app in your browser, usually at `http://localhost:8501`. "localhost" means it's only accessible on your own computer — nothing is exposed to the internet.

**Why `app/app.py` and not just `app.py`:** this has to be run from the project's root folder (where `requirements.txt` lives), and the app file itself lives inside the `app/` subfolder — so the path tells Streamlit exactly where to find it.

## Step 8: Use the app

In the browser tab that opens:
1. Pick a product from the sidebar dropdown.
2. Adjust the "Reviews to classify" slider if you want a bigger/smaller sample (smaller = faster, since the model runs on CPU with no GPU acceleration in this setup).
3. Click **Submit**.
4. Wait for the spinner — the model runs a genuine prediction pass over the sampled reviews, so a few seconds to ~1 minute is normal depending on sample size.
5. Browse the Relevant / Irrelevant columns that appear.

To stop the app, go back to the terminal and press `Ctrl+C`.

---

## Quick relaunch (after first-time setup)

Once Steps 4 and 6 (creating the environment and installing packages) have been done once, you never need to repeat them. Every future launch is just:

```powershell
conda activate shopee-app
cd /d "E:\Path\To\shopee-review-classifier\repo"
streamlit run app/app.py
```

Three commands, in that order, every time. If you want a one-click version of this, see below.

## Optional: one-click launcher

Save the following as `launch_app.bat` inside the `repo` folder, then just double-click it whenever you want to run the app (no manual terminal typing required):

```bat
@echo off
call conda activate shopee-app
cd /d "%~dp0"
streamlit run app/app.py
pause
```

`%~dp0` automatically resolves to whatever folder the `.bat` file itself is sitting in, so it works regardless of where you eventually move the project.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Could not open requirements file: No such file or directory` | You're one folder above where `requirements.txt` actually lives | Run `dir`/`ls`, and `cd` into the correct subfolder |
| `No matching distribution found for tensorflow` | Your active Python version is too new (e.g. 3.13+) for TensorFlow | Make sure `(shopee-app)` is active and `python --version` shows 3.10.x |
| numpy fails to build from source with a `meson`/compiler error | Packages are installing into the wrong (base) environment instead of `shopee-app` | Run `conda activate shopee-app` again and confirm the prompt shows it before reinstalling |
| App feels "unresponsive" after changing the product dropdown | Streamlit only reclassifies when you click **Submit**, not on dropdown change alone | Click Submit again after changing the selection |
| Classification takes a long time | Running a CNN prediction pass on CPU over thousands of reviews | Lower the sample size slider, or be patient — it's not frozen |
