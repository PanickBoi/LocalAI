# Local Studio — Architecture & Developer Documentation

**Local Studio** is a local-first AI engineering workspace and agent runner built on **FastAPI**, **Ollama**, and a zero-build single-file **HTML/CSS/Vanilla JS** frontend. It organizes work into **Projects** containing nested **Sessions**, equips local LLMs with filesystem, shell, app-launching, and web research tools, enforces human-in-the-loop approval gates, tracks per-message speed and electricity cost, and includes a hardware fit calculator for evaluating local models before downloading them.

---

## 1. Directory & File Structure

```text
LocalStudio/
├── open.bat                  # Windows launcher: starts server.py and opens http://127.0.0.1:8765
├── server.py                 # FastAPI backend, agent loop, tools, SSE streaming, hardware/fit calc
├── index.html                # Single-page UI (Workspace, Fit Calc, Settings)
├── models.json               # Persistent global configuration, profiles, PC specs, and cost settings
├── README.md                 # This documentation file
├── projects/                 # Auto-created JSON files for each Project (proj_<id>.json)
├── sessions/                 # Auto-created JSON files for each nested Session (sess_<id>.json)
└── _uploads/                 # Temporary storage for uploaded files, images, video frames, and WAV audio
```

> **Note on filenames:** If you still have `models_2.json`, `server_2.py`, or `index_2.html` from an update bundle, rename them to `models.json`, `server.py`, and `index.html` respectively (`server.py` checks `index_2.html` first as a fallback, then `index.html`).

---

## 2. How Everything Fits Together (System Flow)

1. **Startup (`open.bat` → `server.py`)**
   * `server.py` loads `models.json` (merging defaults via `load_config()`).
   * `_migrate_projects_and_sessions()` runs automatically on startup: any legacy sessions in `sessions/` without a `project_id` are grouped into `projects/` by their `project_root` path.
   * Uvicorn serves the app on `http://127.0.0.1:8765`.
2. **State Synchronization (`GET /api/state`)**
   * Every UI action (switching projects/sessions, changing profiles, toggling approval, saving settings) returns the full serialized application state (`config`, `active_project`, `active_session`, `projects` tree, `active_capabilities`, `audio_services`).
   * `renderState(state)` in `index.html` re-renders the sidebar tree, top toolbar, profile pills, and message history from this single source of truth.
3. **Agent Execution Loop (`POST /api/chat`)**
   * Streams Server-Sent Events (`text/event-stream`) back to the browser (`status`, `token`, `tool`, `approval_required`, `notice`, `stopped`, `done`).
   * Combines prompts in strict priority order:
     1. `global_agent_prompt` (highest priority—enforces immediate tool usage)
     2. Active profile's `system_prompt` (or `default_system_prompt` if blank)
     3. Workspace context (`project_root`, rolling `project_brief.md`, and Grilling rule if enabled)
   * Trims older middle messages (`_fit_messages_to_context`) if conversation size approaches `num_ctx` so Ollama never silently drops the global system prompt or tool schemas.
   * If a model says *"I'll check..."* without emitting a tool call (`_DEFERRAL_RE`), the backend injects a one-time recovery prompt nudging it to invoke the tool immediately.

---

## 3. Core Features & Where to Modify Them

### A. Projects & Nested Sessions
* **Backend (`server.py`):**
  * Storage helpers: `_create_project`, `_load_project`, `_save_project`, `_create_session`, `_load_session`, `_save_session`, `_list_projects_with_sessions`.
  * Project JSON schema (`projects/proj_xxxxxxxxxx.json`):
    ```json
    {
      "id": "proj_a1b2c3d4e5",
      "name": "My App",
      "project_root": "C:\\path\\to\\project",
      "grilling_mode": "inherit",
      "collapsed": false,
      "created_at": "...",
      "updated_at": "..."
    }
    ```
  * Changing `project_root` on a project (`PATCH /api/projects/{project_id}`) automatically updates `project_root` on all sessions nested inside that project.
* **Frontend (`index.html`):**
  * Rendered inside `#projectsList` inside `renderState()`.
  * Inline rename uses `startRenameProject()` and `startRenameSession()`.

### B. 3-State Grilling & Rolling Project Brief
* **How it works:** Controls both the **Goal-Alignment Grilling** instruction (asking clarifying questions before sweeping edits) and the background **Project Brief Scribe** (`_update_project_brief`), which maintains `.local_studio/project_brief.md` inside the project's folder using a fast small model (e.g. `qwen3.5:4b`).
* **Precedence (`_is_grilling_enabled_for_project` in `server.py`):**
  1. Project `grilling_mode == "enabled"` → **ON**
  2. Project `grilling_mode == "disabled"` → **OFF**
  3. Project `grilling_mode == "inherit"` → Uses global `config["grilling_and_brief"]["enabled"]`

### C. Built-in Agent Tools & Human Approval Gates
All tools are plain Python functions registered in `TOOLS` and `TOOL_MAP` in `server.py`:

| Tool Name | Purpose | Mutating? | Approval Config Key |
| :--- | :--- | :--- | :--- |
| `list_dir` | Lists files/folders (supports `recursive`, respects `ignored_dirs`) | No | — |
| `read_file` | Reads UTF-8 text files with line offset & char cap | No | — |
| `search_files` | Case-insensitive substring search across files | No | — |
| `replace_in_file` | Exact single-block string replacement with unified diff | Yes (`edit`) | `approve_edit` |
| `write_file` | Creates or overwrites a file with unified diff | Yes (`write`) | `approve_write` |
| `delete_file` | Deletes a file or folder (blocks root/system paths) | Yes (`delete`) | `approve_delete` |
| `run_command` | Runs shell commands in `cwd` with timeout | Yes (`command`) | `approve_command` |
| `run_app` | Launches desktop apps, executables, or URLs detached | Yes (`app`) | `approve_app` |
| `web_search` | Searches public web via DuckDuckGo HTML | No | — |
| `web_fetch` | Fetches & extracts text from public `http/https` URLs (SSRF-protected) | No | — |

* **How to add a new tool:**
  1. Write a typed Python function with a clear docstring in `server.py`.
  2. If it modifies disk/system state, return a dict with `"_mutation": True, "kind": "...", "action": "...", "path": "...", "diff": "..."` and handle execution inside `_apply_mutation()`.
  3. Add the function to the `TOOLS = [...]` list in `server.py`.

### D. Stop Button & Cancellation
* **Frontend (`stopGeneration()` in `index.html`):**
  * Aborts the `fetch` `AbortController`, cancels any active browser/Ollama TTS speech (`stopSpeaking()`), removes all transient DOM nodes created during the active turn (`activeTurnElements`), and calls `POST /api/chat/stop`.
* **Backend (`POST /api/chat/stop` in `server.py`):**
  * Sets `cancel_event` in `active_generations[session_id]` and auto-rejects any pending `asyncio.Event` in `pending_approvals`.
  * Discards the partial assistant reply without saving it to `sessions/<id>.json`.

### E. Per-Message Speed & Electricity Cost Telemetry
* **Backend (`_compute_turn_stats` in `server.py`):**
  * Accumulates `eval_count`, `eval_duration`, `prompt_eval_count`, and `total_duration` from Ollama's final stream chunk (`chunk.done == True`).
  * Calculates:
    $$\text{tok/s} = \frac{\text{eval\_count}}{\text{eval\_duration (s)}}$$
    $$\text{cost} = \left(\frac{\text{pc\_watts}}{1000}\right) \times \left(\frac{\text{total\_duration (s)}}{3600}\right) \times \text{kwh\_price}$$
* **Frontend (`formatStatsBadge` in `index.html`):** Renders the pill in `.msg-head` with a detailed hover tooltip.

### F. Model vs. PC Fit Calculator (`Fit Calc` Tab)
* **Hardware Detection (`GET /api/hardware/detect`):** Probes CPU cores, system RAM (`psutil` / Windows `GlobalMemoryStatusEx` / `sysconf`), free disk space (`shutil.disk_usage`), and GPU VRAM (`nvidia-smi` or Windows `Win32_VideoController`).
* **Model Inspection (`POST /api/calculator/inspect-model`):** Parses parameter counts (including MoE `30b-a3b` patterns) and quantization from a model tag, and enriches with exact layer counts/context length if the model is already pulled in Ollama.
* **Scoring & Scenarios (`POST /api/calculator/evaluate`):** Computes model weight footprint (`_QUANT_BPP`), FP16 vs. `q8_0`/`q4_0` KV cache memory, recommends exact `num_gpu` layer splits for hybrid VRAM+RAM offload, estimates tok/s using active parameters for MoE models, and lets you apply the top scenario directly into any profile in `models.json`.

---

## 4. `models.json` Configuration Reference

```jsonc
{
  "ollama_host": "http://127.0.0.1:11434",
  "default_profile": "Fast",
  "default_project_root": "./my_project",
  "temperature": 0.2,
  "global_agent_prompt": "...",          // Always injected at top of every profile
  "default_system_prompt": "...",        // Fallback role prompt if profile.system_prompt is ""
  "cost_tracking": {
    "enabled": true,
    "pc_watts": 350,                     // Estimated system wattage under LLM inference
    "kwh_price": 0.20,                   // Local electricity tariff per kWh
    "currency": "$"
  },
  "pc_specs": {                          // Saved baseline hardware for Fit Calc
    "gpu_name": "",
    "vram_gb": 12.0,
    "ram_gb": 32.0,
    "cpu_name": "",
    "cpu_cores": 8,
    "free_storage_gb": 250.0,
    "storage_type": "NVMe SSD"
  },
  "approval": {
    "require_approval": false,           // Master switch for human-in-the-loop diffs
    "approve_write": true,
    "approve_edit": true,
    "approve_delete": true,
    "approve_command": true,
    "approve_app": true
  },
  "limits": {
    "max_agent_steps": 32,               // Max tool-call loop iterations per user message
    "max_output_tokens": 8192,           // Passed as num_predict to prevent infinite loops
    "max_read_chars": 12000,
    "max_write_chars": 36000,
    "max_list_entries": 250,
    "max_search_matches": 50,
    "max_audio_seconds": 30,
    "command_timeout_seconds": 30
  },
  "grilling_and_brief": {
    "enabled": true,                     // Global default for Grilling + Project Brief scribe
    "grill_on_ambiguous": true,
    "model": "qwen3.5:4b",
    "num_ctx": 12288,
    "keep_alive": "15m",
    "num_gpu": -1,
    "num_thread": 0,
    "brief_path": ".local_studio/project_brief.md"
  },
  "profiles": {
    "Fast": {
      "model": "ornith:latest",
      "num_ctx": 24576,
      "keep_alive": "15m",
      "num_gpu": -1,                     // -1 = all layers on GPU, 0 = CPU only, N = N layers on GPU
      "num_thread": 0,                   // 0 = Ollama auto-detect
      "system_prompt": ""
    }
  }
}
```

---

## 5. HTTP API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `index.html` |
| `GET` | `/api/state` | Returns full app state, projects tree, active session, and model capabilities |
| `PUT` | `/api/config` | Validates and saves updated `models.json` |
| `POST` | `/api/projects` | Creates a new project and an initial nested session |
| `PATCH` | `/api/projects/{project_id}` | Updates project `name`, `project_root`, `grilling_mode`, or `collapsed` |
| `DELETE` | `/api/projects/{project_id}` | Deletes a project and all sessions inside it |
| `POST` | `/api/projects/{project_id}/sessions` | Creates a new session inside a specific project |
| `POST` | `/api/sessions/{session_id}/activate` | Switches the active workspace session |
| `PATCH` | `/api/sessions/{session_id}` | Renames a session or changes its active profile |
| `DELETE` | `/api/sessions/{session_id}` | Deletes a single session |
| `POST` | `/api/chat` | Streams agent response & tool events via SSE |
| `POST` | `/api/chat/stop` | Aborts active generation, rejects pending approvals, discards partial text |
| `POST` | `/api/approve/{approval_id}` | Approves or rejects a paused file/command/app action |
| `POST` | `/api/profile/{name}` | Switches the active session's model profile |
| `POST` | `/api/settings/approval` | Toggles master `require_approval` mode |
| `POST` | `/api/unload` | Unloads all configured models from VRAM/RAM (`keep_alive=0`) |
| `POST` | `/api/clear` | Clears message history in the active session |
| `GET` | `/api/ollama/models` | Lists installed Ollama models and probes vision/audio/speech/tool support |
| `GET` | `/api/hardware/detect` | Auto-detects local GPU, VRAM, RAM, CPU, and free storage |
| `POST` | `/api/calculator/inspect-model` | Parses/probes parameters, layers, and quant from an Ollama model name |
| `POST` | `/api/calculator/evaluate` | Scores model-to-PC fit and generates scenario optimization guides |
| `POST` | `/api/tts` | Synthesizes speech via an Ollama speech model (falls back to browser TTS) |
| `POST` | `/api/shutdown` | Gracefully terminates the local FastAPI server |