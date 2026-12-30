# DubVibe Studio

DubVibe is a local-first AI video dubbing studio for Windows. It combines a dark timeline video editor UI, a FastAPI backend for orchestration, and a modular AI provider layer for transcription, translation, and speech synthesis — built around smart chunk processing so long movies dub fast, reliably, and with the original sound intact.


![alt text](image.png)

## Architecture

- Frontend: React + TypeScript + Vite + Tailwind CSS (Zustand state)
- Backend: FastAPI with WebSocket live progress and SQLite project storage
- Media engine: FFmpeg/FFprobe (staged audio mixing, per-part renders, sidechain ducking)
- Desktop shell: Tauri (NSIS installer, bundled Python backend sidecar + FFmpeg)
- AI layer: interchangeable providers with automatic fallback —
  Faster-Whisper (local) → Qwen3 4B (local translation) → Argos Translate (offline) → Google Translate (online, rate-limit aware) → Gemini / OpenAI / CodeCraft / Custom OpenAI-compatible API (online translation, keyed; CodeCraft has a free monthly tier) → Gemini TTS / OpenAI TTS (online, keyed) → Edge TTS (online, retried) → VoxCPM2 (offline, English, optional).
  API keys live in Windows Credential Manager (never in the browser); AI acting analysis reads the scene and steers supported TTS engines; paid TTS results are cached.

## Quick start (development)

Requirements: Node.js, Python 3.12 (`py -3.12`), and FFmpeg/FFprobe on `PATH`. Translation and Edge TTS need internet; Faster-Whisper downloads its model on first transcription.

1. Install dependencies:
   `npm install` and `npm --prefix frontend install`
2. Create DubVibe's isolated Python environment:
   `npm run setup:backend`
3. Run the dev stack:
   `npm run dev`
4. Open the studio at http://localhost:5173 (API docs at http://localhost:8001/docs).

# Terminal 1
cd C:\dub-vibe
npm.cmd run backend

# Terminal 2
cd C:\dub-vibe
npm.cmd run frontend

## Dev pre-flight check (2026-12-04)

Ran a readiness check for `npm run dev` on this machine (checkout: `D:\dub-vibe`) before starting it, then fixed the failures. **Verdict: ready** — open a new terminal, run `npm.cmd run dev`, and the backend boots on port 8001 before Vite starts on 5173.

| Check | Result | Detail |
| --- | --- | --- |
| Node.js | OK | `v26.14.0` |
| npm | OK (with a caveat) | `11.21.3` via `npm.cmd`. In PowerShell, plain `npm` is blocked by the execution policy (`npm.ps1 cannot be loaded`) — use `npm.cmd`, or allow scripts for the current process. |
| Frontend / root deps | OK (fixed 2026-12-04) | `node_modules` was present, but `frontend\node_modules\@esbuild\win32-x64` was missing its native `esbuild.exe`, so Vite could not load `vite.config.ts`. Reinstalled with `npm ci --prefix frontend`. A later start hit `spawn EBUSY` because the IDE (`Antigravity IDE.exe`) held an exclusive handle to that binary; a working copy now lives in `tools\esbuild\esbuild.exe` (gitignored), and `scripts\dev-with-backend.mjs` sets `ESBUILD_BINARY_PATH` to it before starting Vite — so no terminal environment variable is needed. |
| Python launcher | OK (fixed 2026-12-04) | `py -3.10` was unavailable; only Python **3.12.10** is installed. `setup:backend` now uses `py -3.12`, which is verified working. |
| `.venv` interpreter | OK (fixed 2026-12-04) | All 319 packages were intact (FastAPI, uvicorn, torch 2.14.1+cu126, faster-whisper, demucs, playwright, llama-cpp, …), but `python.exe`/`pythonw.exe` were missing from `.venv\Scripts` and `pyvenv.cfg` pointed at a stale path from another user profile. Restored both executables from the Python 3.12 install and corrected `pyvenv.cfg`. Verified: imports resolve and `GET /health` returns 200. |
| FFmpeg / FFprobe | OK (fixed 2026-12-04) | Installed via `winget install --id BtbN.FFmpeg.GPL.8.1 -e` (version 8.1.3, static GPL build). The `bin` folder was added to the user `PATH` and `shutil.which` finds both binaries. Because a process already running does not see `PATH` changes, copies also live in `tools\ffmpeg\bin` (gitignored); `find_media_tool` searches that folder, so a dev backend started before the install still finds them. Verified with a `PATH` that does **not** include the winget folder. |
| Vite proxy / health gate | OK | `frontend\vite.config.ts` proxies `/api` and `/ws` to `localhost:8001`; `scripts\dev-with-backend.mjs` waits for `GET /health` (returns `{"status":"ok","service":"dubvibe-api"}`) up to 90 s, then starts Vite **anyway** if the backend never answers. |

**Verified after the fixes (end-to-end):** started `npm.cmd run dev` in a fresh shell, confirmed `GET http://127.0.0.1:8001/health` → `{"status":"ok","service":"dubvibe-api"}` and `GET http://127.0.0.1:5173/` → HTTP 200, then stopped the processes. The health gate passed immediately (no 90 s timeout), and no orphan processes remained. `shutil.which` also finds both FFmpeg binaries.

**To run dev on this machine:**

1. Stop any running dev session (`Ctrl+C`) and open a **new** terminal so the updated `PATH` (FFmpeg) is visible. The esbuild path is set by `scripts\dev-with-backend.mjs` itself, so an IDE-launched terminal with a stale environment works too.
2. From `D:\dub-vibe`, run `npm.cmd run dev` — plain `npm` is blocked by the PowerShell execution policy; alternatively set `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
3. Open http://localhost:5173 (API docs at http://localhost:8001/docs).

If the app was already running when FFmpeg was installed and an export failed with "FFmpeg and ffprobe must be installed and available on PATH", just retry the export — no restart is needed, since `find_media_tool` now finds the copies in `tools\ffmpeg\bin`. Restarting from a fresh terminal is still recommended for new sessions.

The path examples elsewhere in this README use `C:\dub-vibe`; substitute `D:\dub-vibe` on this machine.

## Building the Windows app
cd D:\dub-vibe
npm.cmd run build:installer

```bat
cd C:\dub-vibe
npm run build:sidecar
npm run tauri:build
```

`build:sidecar` packages the whole Python backend plus FFmpeg into a single exe; `tauri:build` compiles the frontend and shell and produces the installer at `src-tauri\target\release\bundle\nsis\DubVibe Studio_0.1.0_x64-setup.exe`. The installed app needs no Python, Node, or separately installed FFmpeg.

## Dubbing workflow

- **Import** uploads the video into the local project and reads its duration/resolution with FFprobe.
- **Chunk** (optional) splits long videos into fixed-length parts (1–15 minutes) with a fast FFmpeg stream copy. Pick the part length in the Inspector, or just press START DUBBING and it splits automatically. Part chips show which parts are already dubbed, and part markers appear on the timeline. Transcription runs part by part while every timestamp stays on the original timeline.
- **Audio separation** (mandatory before Transcribe, CapCut-style): splits the original audio into dialogue, music, and SFX/ambience stems (Demucs, runs locally). It appears in the workflow panel as the **Audio separation** card between **Chunk video** and **Transcribe**, with a manual **Re-extract voice & effects** button to re-run it. Whenever START DUBBING or Transcribe runs, the backend extracts the **Original voice** stem automatically first (no opt-in checkbox) and passes that stem directly into STT. After separation, exports replace the original voices with the dub while the effects and music bed stays intact — and the auto-duck dips the bed under dub lines. Speaker Detection and the per-line gender detection also listen to the separated dialogue stem, so background music no longer skews the male/female calls. Bundled into the desktop build.
- **Transcribe** runs Faster-Whisper locally (`base` model by default) on the separated Original voice stem and stores speech segments with timestamps.
- **Translate** uses offline Argos Translate when the language pair is available, otherwise the Google Translate endpoint. Lines run one at a time on free/local engines (parallel requests are what earns Google's HTTP 429), transient network drops are retried with backoff, and a 429 parks Google for a minute with a clear message instead of spending ~100 seconds per line on doomed retries. Finished translations are saved as they complete, so a failed run resumes where it stopped instead of starting over. Online engines verify every line actually came back in the target script (e.g. Khmer) at subtitle length — **one API call per unique line, as usual**: identical lines are translated once and reused, the Argos package catalogue and the model catalog are cached instead of re-fetched per line, a language pair Argos does not have is remembered instead of re-probed for every line, and a key whose whole model sweep already failed is parked so the fallback engine handles the next lines instead of re-probing. A reasoning/analysis dump, a `<think>` block, or a doubled line is cleaned and the real sentence salvaged locally at no extra cost; an unrecoverable answer fails over to the next engine, so a Khmer project is never dubbed from English text or an analysis essay. Short Chinese/Japanese/Korean character names, which no engine can render in Khmer, are kept as a romanization (蕭顏 → Xiao Yan) instead of failing the whole run.
- **Dub** synthesizes each translated segment with Edge TTS (online, retried; VoxCPM2 is the offline fallback), also resumable, with progress reported per segment and per part.
- **Export** renders the final deliverables:
  - *One combined video*, *separate parts* (Part 1…N, each a standalone dubbed MP4), or both.
  - Files are written **directly into a selected folder** — default `Videos\DubVibe\<project name>` — no zip, no browser downloads. A folder picker button makes choosing effortless.
  - **Auto-duck (movie feel):** the original audio plays at full volume everywhere except while a dubbed line is speaking, where it dips to the slider level and fades back — action scenes keep their punch, dialogue stays clear. Turn it off for the classic constant-level mix.
  - Optional WebVTT subtitles, optionally burned into the MP4.

While a workflow runs, progress streams live over WebSocket into the workflow panel and the processing log (timestamps, per-part/per-segment messages, errors). The preview player plays the dubbed segments in sync with the video, and once exported, the dubbed MP4 plays in the Dubbed preview card.

## Projects

Projects (media, transcripts, translations, dub audio, chunk and export state) persist in a local SQLite database and restore when the app reopens. The sidebar lists every project — click to switch, trash to delete (media and exports included). Each export's destination folder is remembered.

## Edge TTS (WARP) engine

**Edge TTS (WARP)** (`edge_warp`) is a separate, optional voice engine that routes Edge TTS requests through the Cloudflare One Client (WARP) app's **Local proxy** SOCKS5 endpoint (`socks5://127.0.0.1:40000`, remote DNS). The existing **Edge TTS (free · Fast)** engine is untouched and remains the Auto default; nothing switches to WARP unless you pick it.

1. Open **Cloudflare One Client** (WARP) → **Connected**, and set **Mode = Local proxy**. Keep it running.
2. In the app, open **Inspector → Voice engine** and choose **Edge TTS (WARP · via Cloudflare local proxy)** (`edge_warp`). It offers the same per-language Edge voices as the direct engine (Khmer: `km-KH-PisethNeural` male, `km-KH-SreymomNeural` female).
3. If the local proxy port is closed, synthesis stops with a clear message telling you to open Cloudflare One Client → Connected → Mode = Local proxy. The engine never silently falls back to direct mode unless you pass `--no-proxy` / `EdgeWarpProvider(direct=True)`.

```powershell
# self-test: local proxy + Cloudflare trace (warp=on), prints loc/colo/ip + edge-tts version
.venv\Scripts\python.exe -m backend.app.edge_warp --check

# Khmer examples (UTF-8 text/files supported on Windows)
.venv\Scripts\python.exe -m backend.app.edge_warp "សួស្តី" -v km-KH-PisethNeural -o khmer_m.mp3
.venv\Scripts\python.exe -m backend.app.edge_warp "សួស្តី" -v km-KH-SreymomNeural -o khmer_f.mp3
.venv\Scripts\python.exe -m backend.app.edge_warp --file book.txt -v km-KH-SreymomNeural -o book.mp3

# list voices through the proxy (optional substring filter)
.venv\Scripts\python.exe -m backend.app.edge_warp --list-voices km-KH
```

- **Proxy override:** `--proxy socks5://host:port`, the `WARP_PROXY` environment variable, or `data/edge_warp.json` (`{"proxy": "...", "concurrency": 4, "cache_dir": "..."}`). `--no-proxy` connects directly (fallback mode).
- **Chunking & concurrency:** sentence-aware chunks up to 1200 characters; bounded concurrency default 4 (max 8); one shared `aiohttp_socks.ProxyConnector` per run passed as `connector=` to `edge_tts.Communicate` (`connect_timeout=15`, `receive_timeout=90`, `max_retries=0`).
- **Retries:** 5 attempts per chunk with exponential backoff (base 1.5 s, cap 30 s, jitter 0.7–1.3) and `Retry-After` respected on HTTP 429. After persistent 403 / 1006 / no-audio errors in proxy mode, WARP is reconnected via `warp-cli` (serialized, ~45 s cooldown, max 2 per run, leaves WARP connected).
- **Disk cache:** each chunk is cached at `.tts_cache/<sha256(voice|rate|pitch|volume|text)>.mp3` (atomic writes); reruns reuse chunks with no network request. Disable with `--no-cache` or `EdgeWarpProvider(use_cache=False)`.
- **UI status:** the **Voice engine** panel and the **Provider health** list show a live **WARP: ON / OFF** badge for Edge TTS (WARP), with loc/colo/ip when on and the proxy/setup error when off. The status is polled from `GET /api/tts/edge-warp/status` (also refreshed by the Refresh button).
- **API:** `GET /api/tts/capabilities`, `GET /api/tts/edge-warp/status`, `GET /api/tts/edge-warp/check`, and `GET /api/tts/edge-warp/voices?filter=km-KH` expose the engine status, voices, and self-test.
- **Dependencies:** `edge-tts>=7.4.3` and `aiohttp-socks>=0.8` (see `backend/requirements.txt`). For the desktop sidecar rebuild, run `npm run build:backend-sidecar` after installing them into the build environment.

Note: this engine also uses Microsoft's consumer Edge "Read Aloud" endpoint through Cloudflare egress — it is unofficial, has no SLA, and Microsoft can change the endpoint/token at any time. Default concurrency stays at 4.

## VoxCPM Voice Clone (DUB mode)

Choose **VoxCPM2 Voice Clone (English, own voice)** in the DUB mode voice engine list to dub a project in each speaker's own voice. For each speaker, the app cuts a short reference clip from that speaker's longest clean line in the source video, then speaks every translated line with VoxCPM2 in clone mode. The output uses the normal dub timeline, so overlap fitting and export work as they do for other engines.

- Works only for English targets. Other languages are refused with a clear message instead of producing garbled audio.
- A line that fails stops the run rather than falling back to another voice, so the cloned voice never silently changes. Re-running resumes from the finished lines.
- Requires the VoxCPM2 model (download it in AI Models) and FFmpeg.
- Generation is verified for English. Speed on CPU is roughly 40–80 seconds per short line; an NVIDIA GPU with a CUDA build of torch is much faster.

**GPU Acceleration Pack (NVIDIA CUDA 12):** on a machine with an NVIDIA GPU the pack speeds up Faster-Whisper transcription and adds the CUDA build of llama.cpp, so Qwen3 4B translation runs on the GPU too. VoxCPM uses the GPU when a CUDA build of torch is installed. NLLB and Demucs run on CPU.

**Qwen3 4B on any laptop:** the app ships a **CPU-only** llama.cpp build, so Qwen3 4B starts and translates on machines without an NVIDIA GPU (roughly 3–8 s per subtitle line on a 4-core laptop; lines run one at a time with below-normal thread priority, and the model is unloaded five minutes after the last line so it does not sit in RAM). On an NVIDIA machine the GPU Acceleration Pack adds the matching CUDA build and the same app uses it automatically; if that backend cannot load, the app falls back to the CPU build and says why in AI Models. The model card shows which backend will run (CPU or NVIDIA GPU).

**Translation engine choice:** Auto tries Qwen3 4B locally, then Argos, then Google Translate. Choosing a local engine explicitly (Qwen3 4B, NLLB-200, Argos) keeps the run local — it never sends a line to Google or a keyed API. If Qwen3 4B cannot start (its llama.cpp build needs a CUDA runtime/driver that is not installed), Auto skips it and reports the engine that actually runs, and an explicit Qwen-only choice stops with the reason instead of translating the video through Google.

**Custom OpenAI-compatible API:** in **API Keys → Custom API** you can enter a base URL, a model name, and (optionally) an API key. Any endpoint that implements `POST {base_url}/chat/completions` works — OpenRouter, DeepSeek, Groq, Together, a company gateway, or a local LM Studio / vLLM / Ollama `/v1` server. A bare host gets `/v1` appended. The key (if any) is stored in Windows Credential Manager; the base URL and model are ordinary settings. The model field takes a comma- or newline-separated **fallback chain** (`mistralai/mistral-large-2512, qwen/qwen3.8-omni-flash:free`): the first model is tried first, and a busy or unavailable one (`429`, `5xx`) hands the line to the next. The model that answered is reused for the following lines, so a congested primary is not retried on every segment. The engine appears in the Translation engine list and is used only when selected (Auto stays local/free). It is translation-only: it never appears in the voice/TTS list. Local and LAN endpoints translate serially; hosted ones use four parallel workers. **Test connection** lists the endpoint's models and asks for one tiny reply, so a wrong model name is caught immediately; it reports which model in the chain answered.

## AI Model Manager

All downloaded AI models live in one shared store — `%LOCALAPPDATA%\DubVibe Studio\models` — used identically by the local web UI and the packaged Windows app. The backend is the single source of truth: it discovers, downloads (with live progress), validates, loads, unloads, and deletes models; the browser never touches the filesystem.

Open **AI Models** in the header to manage Faster-Whisper transcription models — Tiny, Base, Small, **Medium**, Large-v3, and Large-v3-Turbo. Each model shows its status (Not installed / Downloading / Installed / Loaded / Error) with controls matching the state, and a radio selects the model used for transcription. The panel also shows detected hardware (CPU/RAM/GPU with CUDA), disk usage, and transcription settings (language, beam size). Selected model, device, and compute persist in the app settings and are used by both interfaces. Transcriptions can be cancelled mid-run, keeping the segments found so far. After the first download, transcription runs fully offline.

**Voice Gender Classifier (optional, ~60 MB):** the `JaesungHuh/voice-gender-classifier` model (ECAPA-TDNN, MIT, ~60 MB) powers male/female detection during Detect Speakers, so Mixed voice and Character voices pick the correct dub voice from what each speaker actually sounds like (the median-pitch F0 heuristic stays as the fallback). It downloads automatically on the first Detect Speakers run and is also installable/deletable from the AI Models panel.

**VoxCPM2 offline voice (optional, English):** the `openbmb/VoxCPM2` model (2B parameters, Apache-2.0, about 4.7 GB) is stored under `models\voxcpm\VoxCPM2`. It is chosen explicitly in the TTS provider list and runs fully offline. Only English has been verified to produce intelligible speech here; Khmer and Thai came out garbled in testing, so VoxCPM2 is not offered for those languages. It runs on CPU but is slow (about 40 s per short line on a CPU-only machine); an NVIDIA GPU is recommended. Install its runtime with `npm run setup:backend`, which installs `voxcpm` without upgrading the pinned stack.

## Chrome profiles (Gemini web)

**API Keys → Chrome Profiles** lists the Chrome profiles on this PC and lets the tool open Gemini in the one you already signed in to.

- **What is read** — only Chrome's own metadata: `Local State` (profile names and the signed-in account) and each profile's `Preferences` (`account_info`). No cookie, password, `Login Data`, `Web Data` or token file is opened, nothing is decrypted, and nothing is uploaded. Profiles are found under `%LOCALAPPDATA%\Google\Chrome\User Data` (plus Chrome Beta / Chrome SxS when present).
- **Status** — *Ready* (signed in), *Login required* (Gemini shows its signed-out header), *Window open* (the **tool's own** Chrome window for that profile is open — close it), *Unknown* (not checked yet). Your own Chrome having the profile open is *not* a problem: the tool works on its own copy, and `psutil` only uses `chrome.exe` command lines to say which window is which.
- **What it does not do** — no automated login, no account creation, no CAPTCHA handling. When Gemini asks for a sign-in the panel says so; **Open manual login** opens the profile in normal Chrome on Gemini so you can sign in yourself, and **Validate Gemini** then re-checks it.
- **Choose account** — opens Google's own account picker in the tool's profile; it lists the accounts that profile knows, plus "Use another account". You pick the account; the tool never types a credential, reads a password or bypasses a challenge.
- **Shared window** — one visible Chrome stays open; Validate and Translate attach to it over CDP and work in a tab of their own, so you can browse in yours at the same time. It uses the tool's own profile (Chrome refuses debugging on the default one), the port listens on 127.0.0.1 only, and closing the tool's tab ends that run — not your browsing. Off by default; toggle it in the panel or with `--shared-window on|off`.
- **Launching** — the profile is opened with Playwright's persistent context on the *User Data root* plus `--profile-directory=<folder>`, never on `…\Profile 1` itself, so Chrome loads the real profile. Only one profile is open at a time and the previous context is closed first.
- **Chrome 136+** — Chrome refuses remote debugging on its default data directory, and a fresh copy of a profile is a *new device* for Google, so it lands signed out. The app therefore keeps **one profile of its own** per detected profile in `<app data>\chrome-profile-sessions` (seeded once from Chrome's metadata + cookie store, then reused). **Sign in once there** — *Open manual login* opens exactly that profile — and Validate / the Gemini prompt reuse the same browser afterwards. *Reset* throws it away and forces a new sign-in. Your normal Chrome profile is never written to, and this app never decrypts a cookie.
- **Config** — `data\chrome_profile_config.json` holds `selected_profile_id`, `last_selected_profile_folder`, `last_selected_root_path` and `headless`. Nothing else is stored.
- **Check it from a terminal** — `python test_chrome_profiles.py` lists the profiles, `--select "Profile 1"` saves a selection, and `--validate` opens that profile on Gemini and prints the login state.
- **Live tab** — follows that profile: one node, updated over the local socket, and **Test prompt** sends one tiny question through it so the node has traffic. API keys are not drawn there.
- **Subtitle translation** — pick *Gemini web (Chrome profile)* in the Translation engine list (it only appears once a profile is selected). Lines go out in one numbered message (up to 20 per batch), the reply is parsed back to the matching lines, a line the answer skipped is retried on its own, and the run stays serial because there is one browser. Auto never chooses it. Expect roughly 35–40 s per batch: that is Gemini answering, not Chrome starting.
- **SRT-shaped prompts** — a batch leaves as real SRT blocks (number, `00:00:02,000 --> 00:00:03,400`, text) using the project's own cue times, plus the previous few lines for context, so the model can see how long each line has to be spoken. Its answer is parsed back as SRT (a numbered list is accepted too); the timecodes it writes are ignored — your timings are the ones applied.

This needs `playwright` and `psutil` (`npm run setup:backend` installs them). Playwright drives your installed Chrome, so no browser download is required.

### Test it without the dev server

Two ways, neither needs Vite or a desktop window:

1. **Terminal only** — the whole profile → Gemini flow:

   ```bat
   REM list profiles
   .venv\Scripts\python.exe test_chrome_profiles.py
   REM pick the profile that is signed in to Gemini
   .venv\Scripts\python.exe test_chrome_profiles.py --select "Profile 2"
   REM keep one Chrome window open while the tool works in its own tab
   .venv\Scripts\python.exe test_chrome_profiles.py --shared-window on
   REM pick a Google account in the tool's own Chrome window
   .venv\Scripts\python.exe test_chrome_profiles.py --choose-account
   REM open the tool's window, wait for you to sign in there, then validate
   .venv\Scripts\python.exe test_chrome_profiles.py --signin
   REM translate one subtitle line through Gemini (chat answer)
   .venv\Scripts\python.exe test_chrome_profiles.py --ask "Where were you last night?"
   REM same line, as a subtitle translation (--to Khmer by default)
   .venv\Scripts\python.exe test_chrome_profiles.py --translate "Where were you last night?"
   REM open the tool's own Chrome window on Gemini (browse the chats it saved)
   .venv\Scripts\python.exe test_chrome_profiles.py --history
   REM ... or list those chats right here, newest first (no window stays open)
   .venv\Scripts\python.exe test_chrome_profiles.py --chats
   REM start over (forget the tool's Chrome profile)
   .venv\Scripts\python.exe test_chrome_profiles.py --reset-session
   ```

   `--ask` prints the answer Gemini returns for that one subtitle line (or the exact reason it stopped: locked, login required, prompt box not found).

2. **One process + your browser** — `npm run build` writes `frontend/dist`, and the backend serves it:
   ```bat
   npm run backend
   ```
   then open <http://127.0.0.1:8001> — same UI as the desktop app, no `npm run dev`, no Vite.


Translation memory (the wording reused for an identical line) lives in `<app data>\translation-cache.sqlite3`; `DUBVIBE_TRANSLATION_CACHE=0` switches it off.

## Dubbing quality pass (fit, loudness, QC)

Three things run automatically so an episode sounds finished without hand-editing:

- **Per-line fitting** — after a line is synthesized it is measured against its cue. If it overruns, it is time-compressed with `atempo` (pitch preserved) up to **1.2×**; past that the line is left as-is and reported, because the text itself must get shorter. Reused clips keep the fit they already had.
- **Loudness** — the final mix and every exported part end with `loudnorm=I=-16:TP=-1.5:LRA=11`. A test export measured **−16.0 LUFS** integrated, so episodes ship at the same level instead of drifting.
- **Quality check** — the button next to Transcribe/Translate/Dub (or `GET /api/projects/{id}/quality`) reports, before you export: lines whose audio **overruns** its cue, lines **too dense** for their cue (more than ~14 characters a second), **missing translations**, lines **without audio**, and **overlapping** timecodes.

Measured on a 4-line test project: one line fitted at 1.078× (1.395 s into a 1.4 s cue), one capped at 1.2× and still 0.3 s over (reported), QC summary `overruns: 1, long_lines: 2, missing: 0`, export loudness −16.0 LUFS.

## Translation memory (and forcing a fresh run)

Every translated line is remembered in `<app data>\translation-cache.sqlite3`, keyed by prompt version, model, language pair, glossary digest and the exact source line. A re-run of the same video therefore answers instantly and **does not call the engine at all** — no cost, identical wording, and (with the Gemini-web engine) no new chat.

Two ways to override that, both next to the Translation engine picker:

- **Clear cache** — forgets every remembered line. Measured: `removed: 75, entries: 0`. Also available as `GET /api/translation-cache` (entries/hits/enabled) and `POST /api/translation-cache/clear`, or by deleting the file / starting with `DUBVIBE_TRANSLATION_CACHE=0`.
- **Re-translate every line** (one-shot checkbox) — clears the project's saved translations and skips the memory for that run, so every line goes to the engine again. Measured on a 2-line project: first run 11.6 s, plain re-run 0.0 s (saved lines reused), re-translate run 10.2 s with new wording and a new Gemini chat.

## Settings

| Variable | Purpose |
| --- | --- |
| `DUBVIBE_MODELS_DIR` | Where Whisper/Argos models are stored (default `<AppRoot>\models`, falling back to `%LOCALAPPDATA%\DubVibe\models`) |
| `DUBVIBE_WHISPER_MODEL` | Whisper model size (`base` default) |
| `DUBVIBE_ALLOWED_ORIGINS` | Extra browser origins allowed to call the local API |
| `DUBVIBE_CA_BUNDLE` | Extra PEM file of trusted root CAs, added on top of the Windows store (for corporate TLS inspection) |
| `DUBVIBE_CHROME_PATH` | `chrome.exe` to drive when Chrome is installed in a non-standard place |

### Corporate networks and SSL inspection

If an online provider fails with `<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate>`,
a firewall (FortiGate, Zscaler, Palo Alto...) is re-signing HTTPS traffic with a private CA that Windows does not trust. Certificate
verification is never disabled. Fix it by one of:

1. Have IT install the inspection root CA in the Windows **Trusted Root Certification Authorities** store (machine or user).
2. Have IT exempt `codecraftapi.com` (or the affected host) from SSL inspection.
3. Point `DUBVIBE_CA_BUNDLE` at that CA exported as a PEM file and restart the app.

## Project goals

- Local-first media processing — nothing leaves the machine except translation/TTS calls
- Timeline-centric AI dubbing workflow
- Smart chunk processing for long videos ✅
- Resilient pipelines: retries, resume, and never-lose-work persistence ✅
- Movie-style audio: per-part exports, folder delivery, auto-ducking ✅
- Windows packaging via Tauri shell ✅

## Important note

DubVibe is designed as an extensible foundation for a professional desktop editor. The core architecture, UI shell, backend orchestration, and provider abstractions are in place; natural next steps include speaker diarization with per-actor voices, audio source separation for full movie-mode dubbing, and lip-sync alignment.

## Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- **Build system:** Official Windows installers are built exclusively from this public GitHub repository on GitHub-hosted runners via [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml).
- **Committers & reviewers:** Repository maintainers (`ThearaKhut01`).
- **Approvers:** Repository owners (`ThearaKhut01`).
- **Privacy:** This program does not transfer any user information to other networked systems unless specifically requested by the user (such as optional online translation, TTS, or AI model downloads).

## License

MIT — see [LICENSE](LICENSE).
