# CPU-only image: the policy network is tiny (32-16 MLP), a GPU does not help.
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[rl]"
COPY scripts ./scripts
COPY models ./models

# Mount results/, figures/ and traces/ to keep outputs on the host:
#   docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" \
#       -v "$PWD/traces:/app/traces" ccsim run --procs 4
ENTRYPOINT ["ccsim"]
CMD ["--help"]
