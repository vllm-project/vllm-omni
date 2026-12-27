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
The test drives the real JobScreen directly without a model or microphone.
It requires a desktop source and checks that interruption advances the task
revision. Leave VLIVE_TEST_MEDIA unset for this Web checkout. Set it to 1
only for the experimental desktop Web branch (868695781) to exercise recorded
PCM interruption and video frame boundaries instead.

## Local edit trials

This module is only for controlled trials with disposable, short plain text
documents under the system temporary directory. It does not expose a write
endpoint. The Web preview always uses the read-only Observer.

### Protocol

The trusted local caller constructs an `EditTrial` from [edit.py](edit.py) with a path, opens it and
separately calls grant with the same path. A new observation is required
after granting. Save the original observation_id, window_id, window_generation
and task_revision with each planning request. Send these with a unique
action_id, do=type, on=1 and the new text. This replaces the entire short
document. Both the original and replacement must contain at most 256 printable
characters on a single line. A tab or trailing newline in the original blocks
the edit so that the same text rules allow explicit restoration.
AX writes are limited to the selected foreground editor.
There is no keyboard injection, submit, save, retry or automatic undo.

Each observation authorizes at most one step. Up to 48 source records (no
images) survive newer looks. Interrupt and write admission discard all of them.
A second writer is refused immediately. The bridge forwards interruptions to
`advance_turn` and calls `stop` before native cleanup. Direct callers must do
the same, discard pending work and never retry on an unknown result.
Missing or stale bindings, ambiguous targets, lost focus, changes to the
original text, and frames older than three seconds block writes. A granted
observation requires an actual sample after the first AX read and unchanged
text at a second AX read. A write requires a new observation after readback.

The trial polls macOS HID counters every 10 ms and checks again immediately
before dispatch. It reads no key contents. Counter changes can also come
from other system activity. Revocation and final write admission share a lock.
Admission is counted immediately before the AX setter, which can block. An
admitted operation cannot be recalled. Input can arrive before detection or
during an in-flight request. An uncertain result ends the trial. Never attempt automatic restoration after
takeover. Always call revoke in a finally block.

### Real edit tests

Follow the [observation setup](#observe-a-textedit-window-on-macos) and grant Input Monitoring.
The initial run keeps the documents in the background. An independent AX
edit tests stale input rejection. The external edit is performed by the
test driver. This case does not test an accepted agent write.

```sh
export VLIVE_TEST_TEXTEDIT=1
python -m pytest --confcutdir=tests/apps/vlive -o addopts='' -q tests/apps/vlive/test_edit.py
```

Set VLIVE_TEST_TAKEOVER=1 and run with -s -k test_takeover to exercise
revocation with a pending request. After the prompt, click or scroll.
The check records a counter change and a blocked request. It does not
identify who generated the event or measure physical onset latency.

For a dedicated foreground trial, pause typing and use the following command.
It brings one disposable document to the front, requests a correction, verifies
it and explicitly submits a separate restoration while the grant is valid.

```sh
VLIVE_TEST_WRITE=1 python -m pytest --confcutdir=tests/apps/vlive -o addopts='' -q tests/apps/vlive/test_edit.py -k test_reversible_edit
```

For an interactive takeover check, also set up the numbered bridge and Web
checkout from [Optional Web preview](#optional-web-preview). Run in a dedicated Mac
session with system alert sounds enabled. Wait for the beep before pressing
Shift once. The driver holds a proposal in an asyncio task, requires focus
and a modifier change within the three-second source lifetime, then releases
it directly to the executor. The timer uses the last modifier event reported
by Quartz. It estimates software detection delay, not hardware onset. An early
event invalidates the run. There is no write fallback on timeout.

```sh
VLIVE_TEST_WRITE=1 VLIVE_TEST_TAKEOVER=1 python -m pytest --confcutdir=tests/apps/vlive -o addopts='' -s tests/apps/vlive/test_edit.py -k test_foreground_takeover
```
