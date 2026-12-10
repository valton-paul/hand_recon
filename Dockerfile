FROM python:3.12-slim

# Bibliothèques système nécessaires à OpenCV / MediaPipe (+ affichage X11 pour la démo webcam)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libegl1 libgles2 \
        libxkbcommon-x11-0 libxcb-xinerama0 libfontconfig1 libdbus-1-3 \
        git \
    && rm -rf /var/lib/apt/lists/*

# Même UID/GID que l'utilisateur de l'hôte : les fichiers créés dans le volume lui appartiennent
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} dev && useradd -m -u ${UID} -g ${GID} -G video -s /bin/bash dev

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.cache/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib

USER dev
WORKDIR /workspace
CMD ["bash"]
