# ScholarRAG

ScholarRAG is a local, production-style academic research assistant built while
learning retrieval-augmented generation (RAG), LangChain, and LangGraph.

## Project Structure

- `.venv/` - isolated Python 3.11 virtual environment
- `lessons/` - lesson-by-lesson implementation work
- `data/` - local project data
- `data/raw/` - local source documents (ignored by Git)
- `data/processed/` - generated data (ignored by Git)
- `src/` - application package
- `tests/` - offline unittest tests with temporary fixtures and mocks
- `main.py` - application entry point
- `requirements.txt` - Python dependencies

## Setup

Create and activate the virtual environment on Windows:

```powershell
C:\Users\ADMIN\AppData\Local\Python\pythoncore-3.11-64\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip --version
```

External packages will be added only when each lesson requires them.

## Run

Use the existing virtual environment directly; activation is optional:

```powershell
.\.venv\Scripts\python.exe main.py
```

Place PDFs in `data/raw/`. The default strategy uses fixed character windows
of 1000 characters with 200 characters of overlap. To select either strategy:

```powershell
.\.venv\Scripts\python.exe main.py --strategy fixed --chunk-size 1000 --chunk-overlap 200
.\.venv\Scripts\python.exe main.py --strategy boundary --chunk-size 1000 --chunk-overlap 200
```

The application prints source, page, character, and chunk statistics plus a
300-character first-chunk preview and metadata. It exports all chunks as a
UTF-8 JSON array to `data/processed/chunks.json`, replacing the previous run.
An empty successful ingestion writes `[]`. Indexed character totals include
overlapping text. Paths are resolved relative to `main.py`.

Chunk size must be positive; overlap must be non-negative and smaller than
chunk size. The boundary strategy prefers paragraph, line, and whitespace
breaks near each window's end while enforcing the maximum chunk size.

PDF extraction uses `pypdf`; chunking and export use the standard library.
Scanned PDFs require OCR, which is not implemented. Individual invalid PDFs
are logged and skipped; summaries and exports contain successfully loaded
pages only. Embeddings, vector databases, and LLM integration are not
implemented. Raw and generated data are ignored by Git; `.gitkeep` files
preserve empty directories.

Run the offline tests:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```
