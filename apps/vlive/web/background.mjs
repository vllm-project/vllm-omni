// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Chrome opens a side panel only while it handles the click, so nothing is awaited here.
chrome.action.onClicked.addListener(({ id }) => {
  chrome.sidePanel.setOptions({ tabId: id, path: `index.html?tab=${id}`, enabled: true });
  chrome.sidePanel.open({ tabId: id });
});

chrome.runtime?.onMessage?.addListener((message, _sender, sendResponse) => {
  if (message?.type !== 'vlive:multiTab') return false;
  const path = typeof message.path === 'string' && message.path.startsWith('index.html') ? message.path : 'index.html';
  Promise.resolve(chrome.sidePanel?.setOptions?.({ path, enabled: Boolean(message.enabled) }))
    .then(() => sendResponse?.({ ok: true }))
    .catch(() => sendResponse?.({ ok: false }));
  return true;
});
