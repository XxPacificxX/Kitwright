FROM python:3.12-slim
WORKDIR /opt/kitwright
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md ./
COPY ketwright ./ketwright
COPY kitwright ./kitwright
COPY examples ./examples
RUN python -m pip install --no-cache-dir uv==0.12.18 \
    && uv export --locked --no-dev --no-emit-project --extra symbolic -o /tmp/kitwright-runtime.txt \
    && python -m pip install --no-cache-dir --require-hashes -r /tmp/kitwright-runtime.txt \
    && python -m pip install --no-cache-dir --no-deps . \
    && rm /tmp/kitwright-runtime.txt
USER 65532:65532
ENTRYPOINT ["python", "-m", "kitwright"]
CMD ["--help"]
