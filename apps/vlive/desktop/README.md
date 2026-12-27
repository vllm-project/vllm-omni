# vLive desktop bridge and AppKit demo

This experiment connects the [Web preview's JobScreen](https://github.com/lisawocado/vllm-omni/blob/74bd2d3cebbb8f408bbad4e2a3b0b85f5dcb5d73/apps/vlive/web/tasks/job/task.mjs)
to a native AppKit order form. It exercises the desktop adapter proposed in
[#12492](https://github.com/vllm-project/vllm-omni/issues/12492) without a model or microphone.

The loopback server lives in [serve.py](serve.py) and injects [bridge.js](bridge.js).
The [demo](demo/) contains the AppKit form and its executor. For a separate
read-only TextEdit provider, see [#13129](https://github.com/vllm-project/vllm-omni/pull/13129).

The demo owns exactly one test window with two editable fields and no submit
button. It renders its own content view and changes its own controls. It never
requests Screen Recording or Accessibility permission. Selecting another app,
global input monitoring, speech interruption and streaming inference are outside
this experiment.

## Run the AppKit form

On a Mac with a graphical session, start in the repository root. Use Python
3.12 and a trusted copy of the Web preview. The Web code runs with
access to the test form. Only use sample data.

```bash
python3 -m venv .venv-desktop
source .venv-desktop/bin/activate
python -m pip install -r apps/vlive/desktop/requirements.txt pytest
git fetch --no-tags https://github.com/lisawocado/vllm-omni.git 74bd2d3cebbb8f408bbad4e2a3b0b85f5dcb5d73
git worktree add --detach ../vlive-preview FETCH_HEAD
export WEB_ROOT=../vlive-preview/apps/vlive/web
python -m apps.vlive.desktop.serve --web-root "$WEB_ROOT"
```

Open the printed loopback URL once. Keep it private. The server inserts
`bridge.js` before the Web entry point in the served response only. The
bridge removes the one-time key from the URL fragment and pairs over a
same-origin WebSocket. The Web checkout stays unchanged. In the browser
console, run the following commands one at a time.

```js
await tabCall('open', [])
const plan = async (on, text) => {
  const {observation_id, window_id, window_generation, task_revision} = await tabCall('look')
  return {do: 'type', on, text, observation_id, window_id, window_generation, task_revision}
}
await tabCall('act', await plan(1, 'Ada'))
const pending = await plan(2, 'Paris')
```

Click the native form. Its title should change to **Control revoked**.
Return to the console and try the pending write.

```js
await tabCall('act', pending)
```

City should remain blank. Close the form and restart the agent to pair again.
A key or mouse press delivered to the form, loss of key-window status,
window closure, client close or detected disconnect ends the grant. Escape
in another application is outside the agent's event queue.

## Interface and tests

- `look` returns a PNG data URL, pixels per point, content bounds and
  numbered controls in top-left window coordinates. Web handles view scaling.
- `act` accepts `click` by control number or point, or `type` by number
  to replace a value with up to 80 printable characters. It checks focus
  and reads back the field after dispatch.
- Keep the original observation ID, task revision, window ID and generation.
  Up to 48 observations of unchanged fields can survive a refresh. A bound
  attempt consumes all of them. Interrupting or revoking clears them too.
  The original observation expires after 15 seconds.

```bash
python -m pip install playwright
python -m playwright install chromium
VLIVE_TEST_APPKIT=1 VLIVE_WEB_ROOT="$WEB_ROOT" python -m pytest --noconftest -o addopts='' -q tests/apps/vlive/test_desktop.py
```

The tests open the AppKit form in a graphical macOS session. The two loopback
cases require the Web checkout. The browser case also requires Python
Playwright and Chromium. Set CHROMIUM_EXECUTABLE_PATH to use an existing
Chromium binary. The browser runs headless. JobScreen sends form operations
over the local bridge. Pytest checks the final values in the native controls.

### Interruptible providers

The injected bridge keeps the four tab operations. It adds a monotonic request
ID to the private socket envelope so a control reply can precede an outstanding
look. The interrupt signal advances the provider's revision. A close invalidates
authority before asynchronous capture cleanup. At most one capture and one
action can be in flight. Excess work is refused, never queued for later replay.
An external provider has separate stop and cleanup methods. The AppKit demo
stays on the main thread and still supports the sequential preview above.

With the companion Web changes, keep `screen.source` when planning and pass
it as the second argument to `screen.take(step, source)`.
