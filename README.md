# Secure Offline Coding Assistant

A privacy-first, local AI coding assistant powered by **`deepseek-ai/deepseek-coder-1.3b-instruct`**, **Hugging Face Pipelines**, **LangChain**, and **Streamlit** — designed to run on your own NVIDIA GPU without paid API keys or sending code to external servers.

---

## Features

* **Local GPU Inference:** Runs `deepseek-ai/deepseek-coder-1.3b-instruct` locally on CUDA GPU (`device=0`) with PyTorch.
* **No API Keys Required:** After the one-time Hugging Face model download (\~2.6 GB), prompts are processed on your machine with no external API calls.
* **Streamlit Chat Interface:** Local web chat UI (`offline_ui.py`) with model caching via `@st.cache_resource` and displayed session chat history.
* **Terminal / CLI Mode:** Direct command-line loop inside `core.py` for quick local testing without launching a browser.

---

## Project Structure

```text
Secure-Offline-Coding-Assistant/
├── core.py             # OfflineCodingAssistant class (HF pipeline + LangChain prompt) & CLI mode
├── offline_ui.py       # Streamlit chat frontend (http://localhost:8501)
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Tech Stack

* **Python 3.10+**
* **LLM:** `deepseek-ai/deepseek-coder-1.3b-instruct`
* **Orchestration:** `langchain-core`, `langchain-huggingface`
* **Inference & Acceleration:** Hugging Face `transformers`, PyTorch with CUDA (`device=0`)
* **UI:** Streamlit

---

## Prerequisites

* A machine with a **dedicated NVIDIA GPU** and up-to-date CUDA drivers (current `core.py` loads the model with `device=0`).
* **Internet connection for the first run only** to download the \~2.6 GB model weights from Hugging Face.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/ka7788158-png/Secure-Offline-Coding-Assistant.git
cd Secure-Offline-Coding-Assistant

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install PyTorch with CUDA support (recommended over plain `pip install torch`)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option 1: Streamlit Web UI

```bash
streamlit run offline_ui.py
```

Opens locally at `http://localhost:8501`.

### Option 2: Secure Terminal (CLI)

```bash
python core.py
```

Type your coding questions at the `You:` prompt and enter `exit` to quit.

> **First Run:** Keep Wi-Fi on until the \~2.6 GB `deepseek-coder-1.3b-instruct` model finishes downloading to your local Hugging Face cache. After it loads, inference runs locally on your GPU.

---

## Model & Pipeline Configuration (`core.py`)

| Parameter | Value |
| :--- | :--- |
| Model ID | `deepseek-ai/deepseek-coder-1.3b-instruct` |
| Task | `text-generation` |
| Device | `0` (NVIDIA CUDA GPU 0) |
| `max_new_tokens` | `512` |
| `temperature` | `0.1` |
| `do_sample` | `True` |
| Chain | `PromptTemplate \| HuggingFacePipeline` (LCEL) |

---

## Known Limitations & Roadmap

* **GPU-only default:** `core.py` currently sets `device=0`, which expects an NVIDIA CUDA GPU. Adding automatic CPU / Apple Silicon fallback is planned.
* **Single-turn prompt context:** `offline_ui.py` displays past messages in `st.session_state.chat_history`, but `core.py`'s `ask_code_question()` currently sends only the latest query to the model.
* **Dependency cleanup:** `requirements.txt` includes extra packages beyond what `core.py` and `offline_ui.py` import directly (`langchain-huggingface`, `langchain-core`, `streamlit`, `torch`, `transformers`).
* **Offline cache flag:** Adding explicit `local_files_only=True` / `HF_HUB_OFFLINE=1` support after the initial download will prevent any background Hub checks.

---

## Author

**Kavya Agrawal** — [@ka7788158-png](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fka7788158-png)
