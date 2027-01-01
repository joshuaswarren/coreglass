# The machine of the `browser-workflow` job: Chrome, tesseract and Python. The measurement runs in
# it with no network, so everything it needs is installed here.
FROM ubuntu:24.04
ADD https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb /tmp/chrome.deb
RUN apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      ca-certificates fonts-dejavu-core python3 tesseract-ocr /tmp/chrome.deb \
 && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*
