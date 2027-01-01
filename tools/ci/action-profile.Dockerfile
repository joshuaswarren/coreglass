# The machine of the `profile` job of action-loop.yml: tesseract, an X desktop, scrot, xdotool and Tk,
# and nothing else the ten desktop tasks need. The profile runs in it with no network.
FROM ubuntu:24.04
RUN apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      ca-certificates fonts-dejavu-core python3 python3-tk scrot tesseract-ocr x11-utils xdotool xvfb \
 && rm -rf /var/lib/apt/lists/*
