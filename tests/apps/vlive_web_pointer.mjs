// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { Pointer } from '../../apps/vlive/web/tasks/squares/pointer.mjs';
import { HOLD_MS, Screen } from '../../apps/vlive/web/tasks/squares/screen.mjs';

let screen, pointer, seen, last;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout', 'Date'] });
  [seen, last] = [[], null];
  screen = new Screen();
  screen.squares = { blue: { x: 80, y: 80 }, red: { x: 240, y: 80 }, green: { x: 560, y: 80 }, yellow: { x: 80, y: 400 } };
  pointer = new Pointer(screen);
  pointer.move(400, 300);
});

const pointedAt = () => pointer.pointedSince(Date.now());
// In small steps, because a timer that is set during a long tick counts from its end.
function wait(ms) {
  for (let left = ms; left > 0; left -= 50) {
    mock.timers.tick(Math.min(left, 50));
    if (pointedAt() && pointedAt() !== last) seen.push(pointedAt());
    last = pointedAt();
  }
}
const rest = (x, y, ms = 400) => (pointer.move(x, y), wait(ms));
// From one point to another at a steady pace, with a mouse event every 16 ms.
function glide([fromX, fromY], [toX, toY], pixelsPerSecond) {
  const steps = Math.round((1000 * Math.hypot(toX - fromX, toY - fromY)) / pixelsPerSecond / 16);
  for (let step = 1; step <= steps; step += 1) rest(fromX + ((toX - fromX) * step) / steps, fromY + ((toY - fromY) * step) / steps, 16);
}

test('a mouse that is moved onto a square and stays there points at it', () => {
  rest(80, 80, 399);
  assert.equal(pointedAt(), null);
  wait(1);
  assert.equal(pointedAt(), 'blue');
  assert.deepEqual(seen, ['blue']);
});

test('small movements inside the square do not delay the pointing', () => {
  glide([0, 80], [80, 80], 400);
  for (let step = 0; step < 20; step += 1) rest(80 + (step % 3), 80, 50);
  assert.deepEqual(seen, ['blue']);
});

test('a mouse that only crosses a square points at the one where it stops', () => {
  rest(80, 80, 300);
  rest(240, 80, 300);
  rest(400, 80, 100);
  rest(560, 80);
  assert.deepEqual(seen, ['green']);
});

for (const [name, from, to] of [['across', [0, 80], [160, 80]], ['from corner to corner', [0, 0], [160, 160]]]) {
  test(`a mouse that passes slowly ${name} does not point`, () => {
    for (const pixelsPerSecond of [400, 150, 80, 50, 25]) {
      glide(from, to, pixelsPerSecond);
      rest(400, 300, 5000);
    }
    assert.deepEqual(seen, []);
  });
}

test('a mouse that passes slowly and stops at the far side of the square points at it', () => {
  glide([0, 80], [110, 80], 80);
  wait(400);
  assert.deepEqual(seen, ['blue']);
});

test('a mouse that creeps over a square is as good as one that lies there', () => {
  glide([0, 80], [160, 80], 15);
  assert.deepEqual(seen, ['blue']);
});

test('a mouse that circles on a square or goes back and forth on it points at it', () => {
  for (let ms = 0; ms < 1000; ms += 16) rest(80 + 30 * Math.cos(ms / 100), 80 + 30 * Math.sin(ms / 100), 16);
  assert.deepEqual(seen, ['blue']);
  rest(400, 300, 5000);
  for (let turn = 0; turn < 3; turn += 1) {
    glide([50, 90], [110, 90], 200);
    glide([110, 90], [50, 90], 200);
  }
  assert.deepEqual(seen, ['blue', 'blue']);
});

test('a mouse that rests on a square points at it for as long as it stays there', () => {
  rest(80, 80, 60_000);
  rest(82, 81, 60_000);
  assert.equal(pointedAt(), 'blue');
  assert.deepEqual(seen, ['blue']);
});

for (const [name, away] of [
  ['the mouse has moved off it', () => pointer.move(400, 300)],
  ['the mouse has left the canvas', () => pointer.leave()],
  ['the squares have moved', () => pointer.shifted({ x: 80, y: 300 })],
]) {
  test(`the square is remembered for four seconds after ${name}`, () => {
    rest(80, 80, 10_000);
    away();
    wait(3999);
    assert.equal(pointedAt(), 'blue');
    pointer.leave();
    wait(1);
    assert.equal(pointedAt(), null);
  });
}

test('passing over the remembered square again does not make the page remember it longer', () => {
  rest(80, 80);
  rest(400, 300, 3000);
  rest(80, 80, 100);
  rest(400, 300, 899);
  assert.equal(pointedAt(), 'blue');
  wait(1);
  assert.equal(pointedAt(), null);
});

test('pointing at another square ends the four seconds of the first one', () => {
  rest(80, 80);
  rest(400, 300, 3000);
  rest(240, 80, 5000);
  assert.equal(pointedAt(), 'red');
});

test('a mouse that leaves the canvas too soon points at nothing', () => {
  rest(80, 80, 200);
  pointer.leave();
  wait(1000);
  assert.deepEqual(seen, []);
});

for (const [name, x, colour] of [['another square', 240, 'red'], ['the same square again', 80, 'blue']]) {
  test(`${name} counts, also when the first pointing is forgotten just after the mouse arrives`, () => {
    rest(80, 80);
    rest(400, 300, 3700);
    rest(x, 80, 300);
    assert.equal(pointedAt(), null);
    wait(100);
    assert.equal(pointedAt(), colour);
  });
}

test('a mouse that was already lying on a square when the page opened, or when the squares moved, points at nothing', () => {
  for (const there of [{ x: 80, y: 80 }, { x: 78, y: 95 }]) {
    pointer = new Pointer(screen);
    pointer.shifted(there);
    rest(80, 80);
    rest(82, 81);
    assert.deepEqual(seen, []);
  }
});

test('beside a square counts only while no other square is that near', () => {
  rest(80, 149);
  assert.equal(pointedAt(), null, 'too far away');
  rest(80, 148);
  assert.equal(pointedAt(), 'blue');
  pointer = new Pointer(screen);
  pointer.move(400, 300);
  screen.squares.red.x = 190;
  rest(135, 80);
  assert.equal(pointedAt(), null, 'between two squares');
  rest(123, 80);
  assert.equal(pointedAt(), 'blue', 'on one square, near the other');
});

test('a square that lands under a resting mouse was not pointed at', () => {
  rest(400, 300, 100);
  screen.squares.blue = { x: 400, y: 300 };
  pointer.shifted({ x: 400, y: 300 });
  rest(405, 300, 1000);
  rest(419, 300, 1000);
  assert.deepEqual(seen, []);
  rest(420, 300);
  assert.deepEqual(seen, ['blue']);
});

test('one quick movement onto a square after the squares have moved is enough', () => {
  pointer.shifted({ x: 400, y: 300 });
  rest(80, 80);
  assert.deepEqual(seen, ['blue']);
});

test('a mouse that was outside while the squares moved points as soon as it stays on one', () => {
  pointer.leave();
  pointer.shifted({ x: 80, y: -30 });
  rest(80, 80);
  assert.deepEqual(seen, ['blue']);
});

test('a square that is still under the mouse after the page has moved is still pointed at', () => {
  rest(80, 80);
  pointer.shifted({ x: 80, y: 95 });
  wait(60_000);
  assert.equal(pointedAt(), 'blue');
  pointer.shifted({ x: 240, y: 80 });
  wait(3999);
  assert.equal(pointedAt(), 'blue');
  wait(1);
  assert.equal(pointedAt(), null, 'another square is under the mouse now, and it was not pointed at');
});

test('a mouse that has just stopped on a square keeps pointing at it when the page scrolls a little', () => {
  rest(80, 80, 200);
  pointer.shifted({ x: 80, y: 90 });
  rest(82, 91, 60_000);
  assert.equal(pointedAt(), 'blue');
});

function jump() {
  screen.squares.blue = { x: 400, y: 420 };
  pointer.shifted({ x: 80, y: 80 });
}

test('a mouse that has just stopped on a square points at it, also when the squares jump at that moment', () => {
  rest(80, 80, 150);
  jump();
  rest(83, 81, 249);
  assert.deepEqual(seen, []);
  wait(1);
  assert.deepEqual(seen, ['blue']);
  wait(4000);
  assert.equal(pointedAt(), null);
});

test('a mouse that goes on after the squares have jumped was only passing', () => {
  glide([0, 80], [80, 80], 200);
  jump();
  glide([80, 80], [400, 300], 200);
  wait(1000);
  assert.deepEqual(seen, []);
});

test('a mouse that trembles at the edge of the canvas points at the square there', () => {
  screen.squares.blue = { x: 80, y: 415 };
  for (let cycle = 0; cycle < 6; cycle += 1) {
    rest(80, 474, 60);
    pointer.leave();
    wait(60);
  }
  assert.equal(pointedAt(), 'blue');
});

test('a mouse that crosses a square and comes straight back over it does not point at it', () => {
  glide([80, 200], [80, 10], 300);
  glide([80, 10], [80, 200], 300);
  wait(1000);
  assert.deepEqual(seen, []);
});

test('a mouse that circles around a square, or goes back and forth across it, points at it', () => {
  for (let ms = 0; ms < 1500; ms += 16) rest(80 + 78 * Math.cos(ms / 110), 80 + 78 * Math.sin(ms / 110), 16);
  assert.equal(pointedAt(), 'blue');
  rest(400, 300, 5000);
  assert.equal(pointedAt(), null);
  for (let turn = 0; turn < 2; turn += 1) {
    glide([0, 85], [160, 85], 600);
    glide([160, 85], [0, 85], 600);
  }
  assert.equal(pointedAt(), 'blue');
});

for (const [ms, points] of [[900, true], [1000, false]]) {
  test(`a mouse that crosses a square three times, ${ms} ms apart, ${points ? 'points' : 'does not point'} at it`, () => {
    for (const [from, to] of [[0, 160], [160, 0], [0, 160]]) {
      glide([from, 85], [to, 85], 600);
      wait(ms);
    }
    assert.deepEqual(seen, points ? ['blue'] : []);
  });
}

for (const [name, between] of [
  ['a second later', () => rest(80, 300, 1000)],
  ['after it was on another square', () => rest(240, 80, 100)],
  ['after it has left the canvas', () => pointer.leave()],
]) {
  test(`a mouse that passes over the same square ${name} does not point at it`, () => {
    glide([0, 80], [160, 80], 400);
    between();
    glide([160, 80], [0, 80], 400);
    rest(400, 300, 1000);
    assert.deepEqual(seen, []);
  });
}

test('a finger that is held on a square, or beside it, points at it', () => {
  pointer = new Pointer(screen);
  pointer.press(80, 145);
  pointer.move(82, 146);
  wait(399);
  assert.deepEqual(seen, []);
  wait(1);
  assert.deepEqual(seen, ['blue']);
});

test('a finger points for as long as it is held, and for 4 seconds after that', () => {
  pointer.press(80, 80);
  wait(10_000);
  assert.equal(pointedAt(), 'blue');
  pointer.leave();
  wait(3999);
  assert.equal(pointedAt(), 'blue');
  wait(1);
  assert.equal(pointedAt(), null);
});

for (const [name, end] of [['scrolls the page', () => pointer.leave()], ['is drawn over the canvas', () => glide([80, 80], [80, 300], 1000)]]) {
  test(`a finger that ${name} does not point at the square where it started`, () => {
    pointer.press(80, 80);
    pointer.move(80, 80);
    wait(50);
    end();
    wait(1000);
    assert.deepEqual(seen, []);
  });
}

test('a finger that scrolls ends the pointing of a mouse that lies on another square', () => {
  rest(80, 80);
  pointer.press(240, 80);
  glide([240, 80], [240, 200], 1000);
  wait(4000);
  assert.equal(pointedAt(), null);
});

test('a tapped square is not remembered longer because the mouse leaves the one where it lay', () => {
  rest(80, 80);
  pointer.point('red');
  wait(3000);
  rest(400, 300, 1000);
  assert.equal(pointedAt(), null);
});

test('just after the squares have moved a tap is meant for the place where they were', () => {
  const old = screen.squares;
  screen.click(240, 80);
  mock.timers.tick(HOLD_MS);
  mock.timers.tick(249);
  assert.deepEqual(pointer.aim(80, 80), { squares: old, colour: 'blue' });
  mock.timers.tick(1);
  assert.equal(pointer.aim(80, 80).squares, screen.squares);
});

test('a click or a tap on a square counts at once', () => {
  pointer.point('red');
  assert.equal(pointedAt(), 'red');
  wait(4000);
  assert.equal(pointedAt(), null);
});

const words = (began = Date.now()) => pointer.atTheEndOfTheWords(began);

for (const [name, there, says] of [
  ['has pointed at a square', () => (rest(80, 80), pointer.leave(), wait(1000)), 'blue'],
  ['has just come to a square and stays there', () => rest(80, 80, 100), 'blue'],
  ['leaves one square for another', () => (rest(80, 80), rest(240, 80, 100)), 'red'],
  ['is only passing by', () => (rest(80, 80, 100), setTimeout(() => pointer.move(400, 300), 100)), null],
  ['has pointed nowhere', () => {}, null],
]) {
  test(`when the words end, a mouse that ${name} says ${says ?? 'nothing'}`, async () => {
    there();
    const said = words();
    wait(400);
    pointer.move(560, 80);
    wait(1000);
    assert.equal(await said, says);
  });
}

test('a tap right after the words still belongs to them', async () => {
  const said = words();
  wait(300);
  pointer.point('red');
  wait(100);
  assert.equal(await said, 'red');
});

test('nothing is forgotten while the user speaks', async () => {
  rest(80, 80);
  rest(400, 300, 3000);
  const began = Date.now();
  wait(10_000);
  let said = words(began);
  wait(400);
  assert.equal(await said, 'blue');
  assert.equal(pointer.points(began), true);
  said = words();
  wait(400);
  assert.equal(await said, null, 'the next words are too late');
});

test('there is nothing to wait for when the mouse is on no square and has pointed at none', () => {
  assert.equal(pointer.points(Date.now()), false);
  rest(80, 80, 16);
  assert.equal(pointer.points(Date.now()), true);
  rest(400, 300, 16);
  assert.equal(pointer.points(Date.now()), false);
  rest(80, 80);
  rest(400, 300, 16);
  assert.equal(pointer.points(Date.now()), true);
});
