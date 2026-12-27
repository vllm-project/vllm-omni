# Observe a TextEdit window on macOS

This opt-in experiment binds a local path to an already open, saved TextEdit document.
Use a disposable plain text document. A window image can reveal the entire document.
Do not use a confidential document or an untrusted Web checkout.

On a Mac with an unlocked graphical session, enable Accessibility and Screen Recording
for the terminal in System Settings. The program only checks these permissions.
Run from the repository root in a virtual environment (tested with Python 3.12 on macOS 27.3).

```sh
python -m pip install -r apps/vlive/desktop/macos/requirements.txt
python -m apps.vlive.desktop.macos.observe /path/to/open-document.txt
```

The path is the local read grant. A Web page cannot choose another path.
Ctrl-C ends capture. The CLI prints timestamps and dimensions only. The Python
`Observer.call("look")` API returns a PNG data URL and one visible editor rectangle
in window-local points. AX field values stay empty. The stream retains the newest
complete frame, so repeated reads can have the same presentation timestamp. A
geometry change restarts capture and advances the generation. A missing or
ambiguous binding ends the session. Reopen locally after a window replacement.
The observer has no input implementation. All `act` requests are refused.

## Real integration tests

The test launches temporary TextEdit documents in background processes. It uses
Vision on the returned pixels, checks AX geometry and values, and closes the
selected window. Allow the test windows to stay open while it runs.

```sh
python -m pip install pytest pyobjc-framework-Vision
VLIVE_TEST_TEXTEDIT=1 python -m pytest --confcutdir=tests/apps/vlive -o addopts='' -q tests/apps/vlive/test_observe.py
```

## Optional Web preview

With the numbered-request bridge ([#13125](https://github.com/vllm-project/vllm-omni/pull/13125))
on the Python path, install aiohttp 3 and set `VLIVE_WEB_ROOT` to a trusted
[Web preview](https://github.com/lisawocado/vllm-omni/tree/74bd2d3cebbb8f408bbad4e2a3b0b85f5dcb5d73/apps/vlive/web).
For separate checkouts set `PYTHONPATH=.:/path/to/bridge-checkout`. Start the local server with

```sh
python -m apps.vlive.desktop.macos.preview /path/to/open-document.txt --web-root "$VLIVE_WEB_ROOT"
```

Keep the printed one-use URL private. Only the read-only observer is attached.
The bridge runs AX and PNG work in a worker while the socket handles interrupts
and Stop. Stop invalidates the session before waiting for native cleanup.
The stream retains one complete sample. Encoding is reused for an unchanged
timestamp. After an interrupt, the observer requires a later sample. On static
windows it can request a still from the same ScreenCaptureKit filter (macOS 14
or later). A cached image never acquires a new timestamp.

To run the browser test install Playwright for
Node and Chromium, export `VLIVE_WEB_ROOT`, and repeat the pytest command.
The test drives JobScreen against the selected TextEdit document. It checks
the task revision after interruption, reads the actual WebSocket request
after a refresh and verifies that the document remains unchanged.
