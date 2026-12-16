(() => {
  'use strict';

  const root = document.documentElement;
  const call = document.getElementById('callButton');
  const join = document.getElementById('joinCall');
  const joinError = document.getElementById('joinError');
  const connection = document.getElementById('connectionState');
  const detail = document.getElementById('runtimeDetail');
  const model = document.getElementById('modelState');
  const playback = document.getElementById('playbackState');
  const mute = document.getElementById('muteButton');
  const camera = document.getElementById('cameraButton');
  const cameraStage = document.getElementById('cameraStage');
  const cameraExpand = document.createElement('button');
  const cameraExpandIcon = document.createElement('span');
  const theme = document.getElementById('themeButton');
  const settings = document.getElementById('callSettings');
  const prompt = document.getElementById('systemPrompt');
  const preset = document.getElementById('promptPreset');
  const transcript = document.getElementById('transcriptPanel');
  const transcriptToggle = document.getElementById('transcriptToggle');
  const closeTranscript = document.getElementById('closeTranscript');
  const conversation = document.getElementById('conversation');

  cameraExpand.type = 'button';
  cameraExpand.className = 'camera-expand';
  cameraExpandIcon.className = 'icon-button camera-expand-icon';
  cameraExpandIcon.setAttribute('aria-hidden', 'true');
  cameraExpand.append(cameraExpandIcon);
  cameraStage.append(cameraExpand);

  function setCameraExpanded(expanded) {
    root.toggleAttribute('data-camera-expanded', expanded);
    const label = expanded ? 'Exit full screen' : 'Full screen camera';
    cameraExpand.setAttribute('aria-label', label);
    cameraExpand.title = label;
  }

  function exitCameraFullscreen() {
    setCameraExpanded(false);
    if (document.fullscreenElement === root) {
      void document.exitFullscreen().catch(() => {});
    }
  }

  cameraExpand.addEventListener('click', () => {
    if (root.hasAttribute('data-camera-expanded')) {
      exitCameraFullscreen();
      return;
    }
    setCameraExpanded(true);
    if (document.fullscreenEnabled && !document.fullscreenElement) {
      void root.requestFullscreen().then(() => {
        if (!root.hasAttribute('data-camera-expanded')) exitCameraFullscreen();
      }).catch(() => {});
    }
  });
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) setCameraExpanded(false);
  });
  setCameraExpanded(false);

  function syncCall() {
    const previous = root.dataset.call;
    const active = call.classList.contains('is-active');
    const connecting = !active && connection.classList.contains('status-connecting');
    const failed = connection.classList.contains('status-error');
    root.dataset.call = active ? 'connected' : connecting ? 'connecting' : 'idle';
    root.dataset.speaking = String(model.textContent === 'Speaking' || playback.textContent === 'Playing');
    root.dataset.transcript = String(Boolean(conversation.querySelector('.turn')));
    join.disabled = call.disabled;
    join.textContent = connecting ? 'Connecting…' : 'Start call';
    joinError.hidden = !failed || active;
    joinError.textContent = joinError.hidden ? '' : detail.textContent;
    mute.setAttribute('aria-pressed', String(mute.classList.contains('is-active')));
    const cameraActive = camera.classList.contains('is-active');
    camera.setAttribute('aria-pressed', String(cameraActive));
    cameraExpand.hidden = !active || !cameraActive;
    if (cameraExpand.hidden && root.hasAttribute('data-camera-expanded')) exitCameraFullscreen();
    if (previous !== root.dataset.call) {
      prompt.disabled = root.dataset.call !== 'idle';
      preset.disabled = prompt.disabled;
      if (active) call.focus({ preventScroll: true });
      if (previous === 'connected' && !active) join.focus({ preventScroll: true });
    }
  }

  function toggleTranscript(open, restoreFocus = false) {
    transcript.hidden = !open;
    transcriptToggle.setAttribute('aria-expanded', String(open));
    transcriptToggle.setAttribute('aria-label', open ? 'Close transcript' : 'Open transcript');
    if (open) closeTranscript.focus();
    else if (restoreFocus) transcriptToggle.focus();
  }

  function setTheme(name) {
    root.dataset.theme = name;
    const label = name === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    theme.setAttribute('aria-label', label);
    theme.title = label;
  }

  try {
    setTheme(localStorage.getItem('omni-agent-theme') === 'light' ? 'light' : 'dark');
  } catch {
    setTheme('dark');
  }
  theme.addEventListener('click', () => {
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    try { localStorage.setItem('omni-agent-theme', next); } catch { /* Theme still applies in this tab. */ }
  });
  join.addEventListener('click', () => {
    settings.open = false;
    call.click();
  });
  transcriptToggle.addEventListener('click', () => toggleTranscript(transcript.hidden));
  closeTranscript.addEventListener('click', () => toggleTranscript(false, true));
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (settings.open) {
      settings.open = false;
      settings.querySelector('summary').focus();
    } else if (!transcript.hidden) {
      toggleTranscript(false, true);
    } else if (root.hasAttribute('data-camera-expanded')) {
      exitCameraFullscreen();
    }
  });

  const stateObserver = new MutationObserver(syncCall);
  for (const element of [call, connection, detail, model, playback, mute, camera, conversation]) {
    stateObserver.observe(element, {
      attributes: true,
      attributeFilter: ['class', 'disabled'],
      childList: true,
    });
  }
  syncCall();
})();
