// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

(() => {
  const token = location.hash.slice(1);
  if (!token || window !== window.top) return;
  history.replaceState(null, '', location.pathname + location.search);
  const socket = new WebSocket('ws://' + location.host + '/_desktop');
  const pending = new Map();
  const ended = new Error('Desktop session ended');
  const lifetime = new AbortController();
  let sequence = 0;
  socket.onopen = () => socket.send(token);
  socket.onmessage = ({ data }) => {
    const [id, reply] = JSON.parse(data);
    const request = pending.get(id);
    if (!request) return socket.close();
    pending.delete(id);
    if (reply.error) request.reject(new Error(reply.error));
    else request.resolve(reply);
  };
  socket.onclose = () => {
    lifetime.abort();
    for (const { reject } of pending.values()) reject(ended);
    pending.clear();
  };
  window.addEventListener('pagehide', () => socket.close());
  const call = (method, arg) => new Promise((resolve, reject) => {
    if (socket.readyState >= WebSocket.CLOSING) return reject(ended);
    const id = ++sequence;
    const data = JSON.stringify([method, arg, id]);
    pending.set(id, { resolve, reject });
    if (socket.readyState === WebSocket.CONNECTING) {
      socket.addEventListener('open', () => socket.send(data), { once: true });
    } else {
      socket.send(data);
    }
  });
  globalThis.tabCall = Object.assign(call, {
    signal: lifetime.signal,
    interrupt: () => call('interrupt').catch(() => socket.close()),
  });
})();
