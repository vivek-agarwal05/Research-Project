# IoT Traffic Research Console

Localhost 3-pane research presentation and data-analysis workbench powered by **FastAPI** (`pandas` + `scikit-learn`) and a custom dark-console frontend (`static/index.html`, `static/styles.css`, `static/app.js`).

## Run Locally

```bash
cd /Users/vivekagarwal/research/iot_research_console
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
```

Then open **`http://127.0.0.1:8000`** (or **`http://localhost:8000`**) in your browser.

## Run Tests

```bash
cd /Users/vivekagarwal/research/iot_research_console
.venv/bin/python -m unittest discover -s tests -v
```
