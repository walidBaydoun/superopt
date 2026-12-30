"""The demo website: the page, and one address that compiles a circuit.

    uvicorn server:app                 (in this folder; see README.md)

POST /api/optimize {"qasm": "..."}     what work.answer returns; 400 with {"error"} if the program is refused, 503 if too many are waiting or today's computing time is used up, 504 if it takes too long
GET  /api/health                       {"ready": true} once the first request will not have to wait for the rules

Programs come from strangers. They are read and compiled in a process of their own, one at a time, with a limit on its memory; it is stopped
and replaced when a program takes too long.
"""
import asyncio
import json
import multiprocessing
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
TIME_LIMIT = float(os.environ.get("DEMO_TIME_LIMIT", 60))        # seconds for one circuit
WAITING = int(os.environ.get("DEMO_WAITING", 6))                 # how many requests may wait for the worker
A_DAY = float(os.environ.get("DEMO_SECONDS_A_DAY", 2400))        # seconds of compiling a day: a host that bills by use stays inside its free allowance
MEMORY = int(os.environ.get("DEMO_MEMORY_MB", 3000)) * 2**20     # reserved, not in use: 1,750 are reserved at the start, of which 500 are used
MAX_BODY, REMEMBERED = 64_000, 200


def _work(pipe):
    """The worker process: programs in, (kind, answer) out."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY))
    except (ImportError, ValueError, OSError):                   # not on Windows; the time limit still holds there
        pass
    import work
    work.warm()
    pipe.send(("ready", None))
    while True:
        text = pipe.recv()
        try:
            pipe.send(("done", work.answer(text)))
        except work.Refused as error:
            pipe.send(("refused", str(error)))
        except MemoryError:
            pipe.send(("refused", "This circuit needs more memory than this demo has."))
        except Exception as error:                               # a bug: the visitor gets no details, the log does
            import traceback
            traceback.print_exc()
            pipe.send(("failed", type(error).__name__))


class TooSlow(Exception):
    pass


class Worker:
    def __init__(self):
        self.context, self.process, self.pipe, self.ready = multiprocessing.get_context("spawn"), None, None, False
        self.lock = threading.Lock()
        self.day, self.used = None, 0.0                          # seconds of compiling today (UTC); starts again with the server

    def start(self):
        self.stop()
        self.pipe, end = self.context.Pipe()
        self.process = self.context.Process(target=_work, args=(end,), daemon=True)
        self.process.start()
        end.close()

    def stop(self):
        self.ready = False
        if self.process is not None:
            self.process.kill()
            self.process.join()
            self.pipe.close()
            self.process = None

    def wait_ready(self):
        if not self.ready:
            if not self.pipe.poll(180):
                raise TooSlow
            self.pipe.recv()
            self.ready = True

    def warm(self):
        with self.lock:
            try:
                if self.process is None or not self.process.is_alive():
                    self.start()
                self.wait_ready()
            except (TooSlow, EOFError, OSError):
                self.stop()

    def ask(self, text):
        with self.lock:
            if self.day != time.gmtime().tm_yday:
                self.day, self.used = time.gmtime().tm_yday, 0.0
            if self.used >= A_DAY:
                return "spent", None
            start = time.monotonic()
            try:
                if self.process is None or not self.process.is_alive():
                    self.start()
                self.wait_ready()
                self.pipe.send(text)
                if not self.pipe.poll(TIME_LIMIT):
                    raise TooSlow
                return self.pipe.recv()
            except (TooSlow, EOFError, OSError) as error:         # EOFError: the process died, for example for lack of memory
                self.start()                                      # the next visitor finds it warm, or at least starting
                return ("slow" if isinstance(error, TooSlow) else "failed"), None
            finally:
                self.used += time.monotonic() - start


worker, answers, waiting = Worker(), OrderedDict(), 0


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=worker.warm, daemon=True).start()
    yield
    worker.stop()


app = FastAPI(title="superopt demo", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


def refuse(status, message):
    return JSONResponse({"error": message}, status)


@app.get("/api/health")
def health():
    return {"ready": worker.ready}


@app.post("/api/optimize")
async def optimize(request: Request):
    global waiting
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY:
            return refuse(413, "The program is too long for this demo.")
    try:
        text = json.loads(body)["qasm"]
        if not isinstance(text, str):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return refuse(400, 'Send {"qasm": "..."}.')
    if text in answers:                                           # the same program and seed give the same circuit
        answers.move_to_end(text)
        return Response(answers[text], media_type="application/json")
    if waiting >= WAITING:
        return refuse(503, "Many people are using the demo right now. Try again in a minute.")
    waiting += 1
    try:
        kind, found = await asyncio.to_thread(worker.ask, text)
    finally:
        waiting -= 1
    if kind == "done":
        answers[text] = json.dumps(found, allow_nan=False).encode()
        while len(answers) > REMEMBERED:
            answers.popitem(last=False)
        return Response(answers[text], media_type="application/json")
    if kind == "refused":
        return refuse(400, found)
    if kind == "spent":
        return refuse(503, "This demo has used up its computing time for today. The ready examples still work, and so does the Python package.")
    if kind == "slow":
        return refuse(504, f"This circuit takes longer than {TIME_LIMIT:.0f} seconds, so the demo stopped. Try a smaller one, or use the Python package.")
    return refuse(500, "Something went wrong with this circuit. The mistake is ours, not yours.")


app.mount("/", StaticFiles(directory=HERE / "static", html=True))
