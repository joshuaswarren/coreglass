# The machine of the `task-suite` job: Chrome, tesseract, an X desktop and Tk. The twenty
# tasks run in it with no network, so everything they need is installed here.
FROM ubuntu:24.04
ADD https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb /tmp/chrome.deb
RUN apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      ca-certificates fonts-dejavu-core fonts-liberation python3 python3-tk tesseract-ocr \
      xdotool scrot x11-utils xfonts-base xvfb /tmp/chrome.deb \
 && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*
