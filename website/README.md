# The demo website

Pick or paste a circuit, press Optimize, and see Qiskit's version and superopt's run side by side.

```bash
pip install . -r website/requirements.txt        # in the repository's main folder
cd website && uvicorn server:app                  # http://localhost:8000
```

Or as one image, the way a host runs it (about 0.5 GB of memory in use, 2 GB recommended):

```bash
docker build -f website/Dockerfile -t superopt-demo .
docker run --rm -p 8080:8080 superopt-demo
```

| File | Contents |
|---|---|
| `server.py` | The web server. Circuits are compiled in a separate process, one at a time, with limits on time and memory |
| `work.py` | Reads and checks a visitor's OpenQASM, compiles it with the `superopt` package, simulates both versions |
| `schedule.py` | The bars: when each qubit is busy, by the same clock as the run time |
| `static/` | The page: plain HTML, CSS and JavaScript, nothing to build |
| `examples/`, `record.py` | The ready examples; `python record.py` writes their saved results, `static/examples.json` |
| `test_website.py` | `python -m pytest website` (also needs pytest and httpx) |

If the server does not answer within 15 seconds, a ready example shows its saved result and the page says so. Pasted circuits need the server.

Limits, set in `work.py` and by environment variables: 10 qubits, 150 operations, `DEMO_TIME_LIMIT` (60 seconds a circuit), `DEMO_WAITING` (6 visitors in the
queue), `DEMO_MEMORY_MB` (3000).

The font is [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), under the SIL Open Font License (`static/font-license.txt`).
