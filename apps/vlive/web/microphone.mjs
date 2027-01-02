// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Chrome shows no microphone question in a side panel, so this page asks once for the whole extension.
const status = document.getElementById('status');
try {
  const media = await navigator.mediaDevices.getUserMedia({ audio: true });
  media.getTracks().forEach((track) => track.stop());
  status.textContent = 'Done. Close this tab, go back to the page and press Start again.';
} catch (error) {
  status.textContent = `The microphone can't be used: ${error.message}. Allow it in the settings of this page, at the left of its address, and reload the page.`;
}
