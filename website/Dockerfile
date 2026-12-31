# The demo website in one image. Build it from the repository's main folder:
#   docker build -f website/Dockerfile -t superopt-demo .
#   docker run --rm -p 8080:8080 superopt-demo          then open http://localhost:8080
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE ./
COPY docs/pypi.md docs/
COPY superopt superopt
RUN pip wheel --no-cache-dir --no-deps -w /wheels .

FROM python:3.12-slim
RUN useradd --create-home demo && mkdir /app && chown demo /app
LABEL org.opencontainers.image.source=https://github.com/walidBaydoun/superopt
WORKDIR /app
COPY website/requirements.txt ./
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl -r requirements.txt
USER demo
COPY --chown=demo website/*.py ./
COPY --chown=demo website/static static
# Compile the router now, for any x86 server of the last ten years, so that a new container does not spend 13 seconds on it
ENV NUMBA_CACHE_DIR=/app/numba NUMBA_CPU_NAME=x86-64-v3 NUMBA_CPU_FEATURES=+avx2,+fma,+bmi,+bmi2,+popcnt PYTHONUNBUFFERED=1 PORT=8080
RUN python -c "import work; work.warm()"
EXPOSE 8080
CMD exec uvicorn server:app --host 0.0.0.0 --port $PORT
