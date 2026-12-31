# The demo website

Online at https://walidbaydoun.github.io/superopt, which forwards (`docs/index.html`) to https://superopt-demo.graybay-7a0d4fbf.germanywestcentral.azurecontainerapps.io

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
queue), `DEMO_MEMORY_MB` (3000), `DEMO_SECONDS_A_DAY` (2400 seconds of compiling a day).

## Put it online with Azure (no bank card for students)

With an [Azure for Students](https://azure.microsoft.com/en-us/free/students/) account, open [Cloud Shell](https://shell.azure.com), choose Bash, and run:

```bash
git clone -b claude/project-thread-50vzl7 https://github.com/walidBaydoun/superopt.git
bash superopt/website/deploy_azure.sh
```

It prints the address at the end. Run it again after a change, once GitHub has published the new image (workflow `website`). It runs at most one server, which sleeps
when nobody visits. Use beyond [Azure's free monthly amount](https://learn.microsoft.com/azure/container-apps/billing) comes out of the student credit; when that is used up, the site
stops and nothing is charged. To take everything down: `az group delete --name superopt-demo`.

## Put it online with Google Cloud Run

You need a Google Cloud project with billing on. In [Cloud Shell](https://shell.cloud.google.com), which has everything installed:

```bash
gcloud config set project YOUR_PROJECT_ID
git clone -b claude/project-thread-50vzl7 https://github.com/walidBaydoun/superopt.git
bash superopt/website/deploy.sh
```

It prints the address at the end. Run it again to publish a newer version. It runs at most one server, which sleeps when nobody visits, and 2400 seconds of compiling a
day on two processors are about 149,000 of the 180,000 processor-seconds that [Google gives free each month](https://cloud.google.com/run/pricing).
To take the site down: `gcloud run services delete superopt-demo --region europe-west1`.

The font is [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), under the SIL Open Font License (`static/font-license.txt`).
