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
- `tests/` - reserved for application tests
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

Expected output:

```text
ScholarRAG initialized successfully.
```

The initial application uses only the Python standard library. No RAG
functionality is implemented yet. Empty directories contain `.gitkeep` files
so Git can preserve them.
