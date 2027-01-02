// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const directions = ['left', 'up', 'right', 'down'];

const lines = {};
for (const direction of directions) {
  const vertical = direction === 'up' || direction === 'down';
  lines[direction] = Array.from({length: 4}, (_, i) => {
    const line = Array.from({length: 4}, (_, j) => vertical ? j * 4 + i : i * 4 + j);
    return direction === 'right' || direction === 'down' ? line.reverse() : line;
  });
}

export function slide(board, direction) {
  const cells = Array(16).fill(0);
  const moves = [];
  const merged = [];
  let points = 0;
  for (const line of lines[direction]) {
    const sources = line.filter(i => board[i]);
    let target = 0;
    for (let i = 0; i < sources.length; i++) {
      const from = sources[i];
      const to = line[target++];
      cells[to] = board[from];
      moves.push({from, to});
      if (board[from] === board[sources[i + 1]]) {
        moves.push({from: sources[++i], to});
        merged.push(to);
        cells[to] *= 2;
        points += cells[to];
      }
    }
  }
  if (!moves.some(({from, to}) => from !== to)) return null;
  return {cells, points, moves, merged};
}

export function legalMoves(board) {
  return directions.filter(direction => slide(board, direction));
}

function spawn(cells, value, random) {
  const empty = cells.flatMap((n, i) => n ? [] : [i]);
  const at = empty[Math.floor(random() * empty.length)];
  cells[at] = value;
  return at;
}

function nextTile(random) {
  return random() < 0.9 ? 2 : 4;
}

export function newGame(random = Math.random) {
  const cells = Array(16).fill(0);
  spawn(cells, 2, random);
  spawn(cells, 4, random);
  return {cells, score: 0, turns: 0, next: nextTile(random)};
}

export function play(game, direction, random = Math.random) {
  const result = slide(game.cells, direction);
  if (!result) return null;
  const {cells, points, moves, merged} = result;
  const added = spawn(cells, game.next, random);
  const state = {cells, score: game.score + points, turns: game.turns + 1, next: nextTile(random)};
  const available = legalMoves(cells);
  return {
    state, moves, merged, added, points, available,
    won: Math.max(...game.cells) < 2048 && cells.includes(2048),
    over: !available.length,
  };
}
