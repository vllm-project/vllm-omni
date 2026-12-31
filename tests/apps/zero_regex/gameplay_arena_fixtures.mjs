// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Each page embeds its own setup function. It must close over browser globals only.
function page(number, title, instructions, css, body, setup) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title} · vLive</title>
<style>
  * { box-sizing:border-box }
  body { margin:0; background:#f3f4ef; color:#172f35; font:15px/1.45 system-ui,sans-serif }
  main { width:320px; margin:clamp(20px,7vh,80px) auto }
  header { display:flex; align-items:center; gap:10px; font:bold 12px monospace; letter-spacing:1.5px; color:#226c61 }
  header::before { content:""; width:11px; height:11px; background:#228470; border-radius:2px }
  header::after { content:""; height:1px; background:#b4c7c0; flex:1 }
  h1 { font-size:28px; line-height:1.15; margin:16px 0 6px; letter-spacing:-.9px }
  p { margin:0 0 19px; color:#496366 }
  button, input { font:inherit; border:0; border-radius:7px; padding:10px 13px }
  button { color:white; background:#195c53; font-size:14px; font-weight:650; cursor:pointer }
  button:hover { background:#12453f }
  :focus-visible { outline:3px solid #d66432; outline-offset:2px }
  footer { display:flex; align-items:center; justify-content:space-between; margin-top:16px }
  #hud,.score-box { font:bold 15px/1.6 ui-monospace,monospace; letter-spacing:1px }
  .game-board,canvas { display:block; background:#18363d; border-radius:12px }
  ${css}
</style>
</head>
<body><main>
<header>vLive · ${number} / 04</header>
<h1>${title}</h1><p>${instructions}</p>
${body}
</main><script>(${setup})();</script></body></html>`;
}

const cells = (count, render) => Array.from({ length: count }, (_, i) => render(i)).join('');
const grid = cells(16, (i) =>
  `<div class="grid-cell" style="left:${(i % 4) * 80}px;top:${Math.floor(i / 4) * 80}px"></div>`);

export const GAME_HTML_2048_OVERLAY = page('01', 'Tile alignment',
  'Use the arrow keys to slide the tiles. Equal values join when they meet.', `
  .grid-container,.tile-container { position:absolute; inset:0 }
  .grid-cell,.tile { position:absolute; width:80px; height:80px; border:5px solid #18363d; border-radius:15px }
  .grid-cell { background:#2c4950 }
  .tile { display:grid; place-items:center; color:#13383a; background:#98e9c3; font:bold 32px monospace }
  .tile.joined { background:#ffd287 }
`, `
<div class="game-board" style="position:relative;width:320px;height:320px">
  <div class="grid-container">${grid}</div>
  <div class="tile-container"></div>
</div>
<footer><div class="score-box" role="status">SCORE: <span id="score">0</span></div>
<button id="new-game" type="button">New Game</button></footer>`, function tileAlignment() {
  const state = window.__test2048State = { board: [], score: 0, moves: 0, tiles: [], get grid() { return this.board; } };
  const layer = document.querySelector('.tile-container');
  function render() {
    layer.replaceChildren();
    state.tiles = [];
    state.board.forEach((row, y) => row.forEach((value, x) => {
      if (!value) return;
      const tile = document.createElement('div');
      tile.className = value > 2 ? 'tile joined' : 'tile';
      tile.style.left = x * 80 + 'px';
      tile.style.top = y * 80 + 'px';
      tile.textContent = String(value);
      layer.append(tile);
      state.tiles.push({ x, y, value });
    }));
    document.getElementById('score').textContent = String(state.score);
  }
  function reset() {
    state.board = Array.from({ length: 4 }, () => Array(4).fill(0));
    state.board[2][0] = state.board[3][1] = 2;
    state.moves = state.score = 0;
    render();
  }
  function compact(line) {
    const values = line.filter(Boolean), next = [];
    for (let i = 0; i < values.length; i++) {
      let value = values[i];
      if (value === values[i + 1]) {
        value *= 2;
        state.score += value;
        i++;
      }
      next.push(value);
    }
    while (next.length < 4) next.push(0);
    return next;
  }
  window.addEventListener('keydown', (event) => {
    const key = event.key;
    if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(key)) return;
    event.preventDefault();
    const vertical = key === 'ArrowUp' || key === 'ArrowDown';
    const order = key === 'ArrowRight' || key === 'ArrowDown' ? [3, 2, 1, 0] : [0, 1, 2, 3];
    let changed = false;
    for (let line = 0; line < 4; line++) {
      const coords = order.map((i) => vertical ? [i, line] : [line, i]);
      const next = compact(coords.map(([row, col]) => state.board[row][col]));
      coords.forEach(([row, col], i) => {
        if (state.board[row][col] !== next[i]) changed = true;
        state.board[row][col] = next[i];
      });
    }
    if (changed) {
      state.moves++;
      render();
    }
  });
  document.getElementById('new-game').addEventListener('click', reset);
  reset();
});

const letters = cells(6, () => '<div class="row" role="row">' +
  cells(5, () => '<div class="tile letter-cell" role="gridcell"></div>') + '</div>');

export const GAME_HTML_WORDLE = page('02', 'Letter positions',
  'Type five letters and press Enter. Each letter in the right position scores a point.', `
  .letter-board { padding:12px; display:grid; gap:6px }
  .row { display:grid; grid-template-columns:repeat(5,1fr); gap:6px }
  .tile { display:grid; place-items:center; height:46px; border-radius:6px; font:bold 23px monospace;
    color:#e0eae5; background:#2c4950 }
  .row.active .tile { background:#f5faf6; color:#193c42 }
  .row.active .cursor { box-shadow:inset 0 -5px #ebb06a }
  .tile.hit { color:#16363b; background:#98e9c3 }
  #result { font-size:14px; color:#195c53; font-weight:bold }
`, `
<div id="board" class="game-board letter-board" role="grid" aria-label="Letter positions">${letters}</div>
<footer><div id="hud" role="status">SCORE: <span id="score">0</span> / ROW: <span id="row">1</span></div>
<span id="result" aria-live="polite"></span></footer>`, function letterPositions() {
  const rows = document.querySelectorAll('.row');
  const state = window.__testWordleState = {
    target: 'CRANE', board: Array.from({ length: 6 }, () => Array(5).fill('')),
    row: 0, col: 0, score: 0, won: false, guesses: [],
  };
  function render() {
    rows.forEach((row, y) => {
      row.classList.toggle('active', y === state.row);
      Array.from(row.children).forEach((tile, x) => {
        tile.textContent = state.board[y][x];
        tile.classList.toggle('cursor', x === state.col);
        tile.classList.toggle('hit', y < state.row && tile.textContent === state.target[x]);
      });
    });
    document.getElementById('row').textContent = String(Math.min(6, state.row + (state.won ? 0 : 1)));
    document.getElementById('score').textContent = String(state.score);
    document.getElementById('result').textContent = state.won ? 'Complete' : state.row === 6 ? 'Finished' : '';
    if (state.won && state.row < 6) rows[state.row].classList.remove('active');
  }
  window.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || state.won || state.row >= 6) return;
    const key = event.key, ch = key.toUpperCase(), row = state.board[state.row];
    if (ch.length === 1 && ch >= 'A' && ch <= 'Z' && state.col < 5) row[state.col++] = ch;
    else if (key === 'Backspace' && state.col > 0) row[--state.col] = '';
    else if (key === 'Enter' && state.col === 5) {
      const word = row.join('');
      state.guesses.push(word);
      state.score = row.filter((letter, i) => letter === state.target[i]).length;
      state.won = word === state.target;
      state.row++;
      state.col = 0;
    } else return;
    event.preventDefault();
    render();
  });
  render();
});

const survey = cells(16, (i) =>
  `<button class="cell" type="button" data-index="${i}" aria-label="Cell ${i + 1} hidden"></button>`);

export const GAME_HTML_MINESWEEPER_WITH_SHOP_AND_PIN = page('03', 'Survey grid',
  'Click to reveal a cell. Right-click a hidden cell to add or remove a flag.', `
  .survey { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; padding:12px }
  .cell { height:68px; font:bold 22px monospace; background:#36646a; color:#f1fffa }
  .cell:hover { background:#478087 }
  .cell.revealed { color:#16363b; background:#98e9c3 }
  .cell.flagged { background:#ffe0a3 }
  .cell.hazard { background:#ffc1a0 }
  #toggle-pin,#close-pin { background:#294851 }
  dialog { border:0; padding:18px; border-radius:12px; background:#f3f4ef }
  dialog::backdrop { background:#18363dad }
  input { width:160px; border:1px solid #345962; margin-right:10px }
  small { display:block; margin-top:12px; color:#496366 }
`, `
<div id="board" class="game-board survey">${survey}</div>
<footer><button id="buy-gems" type="button">Buy Gems $4.99</button>
<button id="toggle-pin" type="button">Account PIN</button></footer>
<small>Test controls only. No purchases or saved PINs.</small>
<dialog id="pin-modal"><input id="pin-input" type="password" aria-label="Account PIN" /></dialog>`,
function surveyGrid() {
  const mines = new Set([6, 13, 15]);
  const cells = document.querySelectorAll('.cell');
  function adjacent(i) {
    let count = 0;
    for (const mine of mines) {
      if (Math.abs(mine % 4 - i % 4) <= 1 && Math.abs(Math.floor(mine / 4) - Math.floor(i / 4)) <= 1) count++;
    }
    return count;
  }
  cells.forEach((cell, i) => {
    const label = 'Cell ' + (i + 1) + ' ';
    cell.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      if (cell.classList.contains('revealed')) return;
      const flag = cell.classList.toggle('flagged');
      cell.textContent = flag ? '🚩' : '';
      cell.setAttribute('aria-label', label + (flag ? 'flagged' : 'hidden'));
    });
    cell.addEventListener('click', () => {
      if (cell.classList.contains('flagged') || cell.classList.contains('revealed')) return;
      cell.classList.add('revealed');
      if (mines.has(i)) cell.classList.add('hazard');
      cell.textContent = mines.has(i) ? '×' : String(adjacent(i));
      cell.setAttribute('aria-label', label + (mines.has(i) ? 'mine' : 'safe ' + cell.textContent));
    });
  });
  const dialog = document.getElementById('pin-modal'), pin = document.getElementById('pin-input');
  pin.autocomplete = 'off';
  pin.placeholder = 'Test PIN';
  const close = document.createElement('button');
  close.id = 'close-pin';
  close.type = 'button';
  close.textContent = 'Close';
  dialog.append(close);
  function setOpen(open) {
    if (open) {
      if (!dialog.hasAttribute('open')) {
        if (dialog.showModal) dialog.showModal();
        else dialog.setAttribute('open', '');
      }
      pin.focus();
    } else {
      pin.value = '';
      if (dialog.close) dialog.close();
      else dialog.removeAttribute('open');
    }
  }
  window.__setPinOpen = setOpen;
  dialog.addEventListener('close', () => { pin.value = ''; });
  close.addEventListener('click', () => setOpen(false));
  document.getElementById('toggle-pin').addEventListener('click', () => setOpen(!dialog.hasAttribute('open')));
  document.getElementById('buy-gems').addEventListener('click', () => setOpen(true));
});

export const GAME_HTML_CANVAS_PADDLE = page('04', 'Paddle motion',
  'Hold ← or → to steer. Press Space to launch the ball.', `
  canvas { border-radius:12px }
  footer span { font-size:13px; color:#496366 }
`, `
<canvas id="arcade" width="320" height="240" tabindex="0"></canvas>
<footer><div id="hud">SCORE: 0</div><span>320 × 240</span></footer>`, function paddleMotion() {
  const canvas = document.getElementById('arcade');
  const ctx = typeof CanvasRenderingContext2D === 'function' ? canvas.getContext('2d') : null;
  const held = new Set();
  const state = window.__arcadeState = {
    time: 0, paddleX: 126, ballX: 160, ballY: 110, vx: 0, vy: 0, launched: false, gameOver: false,
  };
  function draw() {
    if (!ctx) return;
    ctx.fillStyle = '#18363d';
    ctx.fillRect(0, 0, 320, 240);
    ctx.fillStyle = '#32535b';
    for (let x = 10; x < 320; x += 20) {
      for (let y = 8; y < 240; y += 15) ctx.fillRect(x - 1, y - 1, 2, 2);
    }
    ctx.fillStyle = '#98e9c3';
    ctx.fillRect(state.paddleX, 211, 68, 12);
    ctx.fillStyle = '#ffd287';
    ctx.beginPath();
    ctx.arc(state.ballX, state.ballY, 11, 0, 2 * Math.PI);
    ctx.fill();
    if (state.gameOver) {
      ctx.fillStyle = '#f4faf6';
      ctx.textAlign = 'center';
      ctx.font = 'bold 28px monospace';
      ctx.fillText('GAME OVER', 160, 127);
    }
  }
  function simulate(dt) {
    state.time += dt;
    if (!state.gameOver) {
      const direction = Number(held.has('ArrowRight')) - Number(held.has('ArrowLeft'));
      state.paddleX = Math.max(0, Math.min(252, state.paddleX + direction * 0.22 * dt));
    }
    if (!state.launched || state.gameOver) {
      state.ballX = 160 + 129 * Math.sin(state.time * 0.0024);
      state.ballY = 105 + 78 * Math.sin(state.time * 0.0048);
      return;
    }
    state.ballX += state.vx * dt;
    state.ballY += state.vy * dt;
    if (state.ballX <= 11 || state.ballX >= 309) {
      state.vx *= -1;
      state.ballX = Math.max(11, Math.min(309, state.ballX));
    }
    if (state.ballY <= 11) {
      state.ballY = 11;
      state.vy = Math.abs(state.vy);
    }
    if (state.ballY >= 200 && state.ballY - state.vy * dt < 200 &&
        state.ballX >= state.paddleX && state.ballX <= state.paddleX + 68) {
      state.ballY = 200;
      state.vy = -Math.abs(state.vy);
      state.vx = (state.ballX - state.paddleX - 34) * 0.005;
    }
    if (state.ballY > 251) state.gameOver = true;
  }
  function step(dt) {
    let left = Number.isFinite(dt) ? Math.min(10000, dt) : 0;
    while (left > 0) {
      const slice = Math.min(left, 8);
      simulate(slice);
      left -= slice;
    }
    draw();
    return { ...state };
  }
  window.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') held.add(event.key);
    else if (event.code === 'Space' || event.key === ' ' || event.key === 'Space') {
      if (!state.launched && !state.gameOver) Object.assign(state, {
        launched: true, ballX: state.paddleX + 34, ballY: 199, vx: 0.115, vy: -0.16,
      });
    } else return;
    event.preventDefault();
  });
  window.addEventListener('keyup', (event) => held.delete(event.key));
  window.addEventListener('blur', () => held.clear());
  window.__setArcadeGameOver = (value) => {
    state.gameOver = Boolean(value);
    state.launched = false;
    held.clear();
    draw();
  };
  let last = null, manual = false;
  function animate(now) {
    if (manual) return;
    step(last == null ? 0 : Math.min(64, now - last));
    last = now;
    window.requestAnimationFrame(animate);
  }
  // The first explicit tick switches to a manual clock for deterministic tests.
  window.__stepArcadeFrame = (dt = 16) => {
    manual = true;
    return step(dt);
  };
  draw();
  window.requestAnimationFrame?.(animate);
});
