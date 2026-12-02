# QAOA runner (run.py) on Qiskit Aer, CPU.
#   build:  docker build -t qaoa-run QAOA/
#   run:    docker run --rm -v "$PWD/QAOA/results:/app/results" qaoa-run
# For HTCondor, push the image to a registry the pool can pull from (see qaoa.sub).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv pip install --system --no-cache \
        numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 qiskit==2.6.2 qiskit-aer==0.18.4

ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /app
COPY *.py *.npz run_qaoa.sh ./
RUN chmod +x run_qaoa.sh
CMD ["./run_qaoa.sh"]
