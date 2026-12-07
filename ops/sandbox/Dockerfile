# Sandbox image for LLM-generated parsers (omnirag/parsergen/sandbox.py, DockerSandbox).
#   docker build -t omnirag-sandbox:1 ops/sandbox
# The package list must match SANDBOX_LIBRARIES in omnirag/parsergen/sandbox.py (the writer is told these exist).
# Versions match uv.lock where the package is also a project dependency.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install \
        numpy==2.5.5 \
        pandas==3.1.1 \
        pyarrow==26.0.1 \
        python-pptx==1.0.2 \
        ebooklib==0.21 \
        lxml==6.2.0 \
        beautifulsoup4==4.13.4 \
        openpyxl==3.1.5 \
        gpxpy==1.6.2 \
        nbformat==5.11.1 \
    && python -c "import numpy, pandas, pyarrow, pptx, ebooklib, lxml, bs4, openpyxl, gpxpy, nbformat"

# DockerSandbox also passes --user 65534:65534, --read-only, --tmpfs /tmp, --network none and --cap-drop ALL.
USER 65534:65534
WORKDIR /tmp
