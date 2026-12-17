FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
RUN git clone https://github.com/AI4Bharat/NeMo.git /opt/nemo && cd /opt/nemo && git checkout 8dce88cf8e94963e2033c3137f7b9993b51db88a && pip install --no-cache-dir '.[asr]' 'numpy<2' 'protobuf<5' 'pytorch-lightning==2.2.5'
RUN pip install --no-cache-dir 'pyarrow==14.0.2'
COPY worker.py /opt/worker.py
ENTRYPOINT ["python", "-u", "/opt/worker.py"]
