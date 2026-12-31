// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const BASE_KEYS = Object.freeze([
  'Enter', 'Escape', 'Tab', 'Backspace', 'Delete', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
]);

function buildTable() {
  const table = {};
  function add(key, code, vk, printable, isBaseKey, alias = key.toLowerCase()) {
    table[alias] = Object.freeze({ key, code, vk, printable, isBaseKey });
  }
  const baseVk = [13, 27, 9, 8, 46, 38, 40, 37, 39];
  BASE_KEYS.forEach((key, i) => add(key, key, baseVk[i], false, true));
  table.return = table.enter;
  table.esc = table.escape;
  add('Enter', 'NumpadEnter', 13, false, true, 'numpadenter');
  add(' ', 'Space', 32, true, false);
  table.space = table[' '];
  for (const ch of 'abcdefghijklmnopqrstuvwxyz') {
    const upper = ch.toUpperCase();
    add(ch, 'Key' + upper, upper.charCodeAt(0), true, false);
  }
  for (const d of '0123456789') add(d, 'Digit' + d, d.charCodeAt(0), true, false);
  for (const n of [1, 2, 3, 4, 6, 7, 8, 9, 10, 11]) add('F' + n, 'F' + n, 111 + n, false, false);
  return Object.freeze(table);
}

export const GAME_KEY_META = buildTable();

const aliases = new Map([
  ['shift', 'Shift'], ['ctrl', 'Control'], ['control', 'Control'], ['alt', 'Alt'],
  ['option', 'Alt'], ['meta', 'Meta'], ['cmd', 'Meta'], ['command', 'Meta'],
  ['controlormeta', 'ControlOrMeta'],
]);
const bits = { Shift: 8, Control: 2, Alt: 1, Meta: 4, ControlOrMeta: 2 };

function refused(reason) {
  return Object.freeze({
    ok: false, key: '', code: '', vk: 0, modifiers: Object.freeze([]), cdpModifiers: 0,
    printable: false, isBaseKey: false, reason,
  });
}

function keyToken(part) {
  if (part === ' ') return 'space';
  const token = part.trim();
  // Some non-ASCII symbols would otherwise lowercase into allowed letters.
  for (const ch of token) if (ch.charCodeAt(0) > 127) return '';
  return token.toLowerCase();
}

export function normalizeGameKeySpec(rawKey, { gameSurfaceActive = false } = {}) {
  const input = String(rawKey ?? '');
  if (input !== ' ' && !input.trim()) return refused('missing_key');
  const tokens = input.split('+').map(keyToken);
  const base = tokens.pop();
  if (base === 'f5' || base === 'f12') return refused('disallowed_shortcut_chord');
  if (!Object.hasOwn(GAME_KEY_META, base)) return refused('unsupported_key');

  // Only one modifier is ever valid. Never discard an unrecognized prefix.
  const modifiers = tokens.map((token) => aliases.get(token));
  if (modifiers.length > 1 || modifiers.includes(undefined)) return refused('disallowed_shortcut_chord');
  const [mod] = modifiers;
  const meta = GAME_KEY_META[base];
  const active = gameSurfaceActive === true;
  const selectAll = base === 'a' && ['Control', 'Meta', 'ControlOrMeta'].includes(mod);
  const undoRedo = active && mod === 'Control' && (base === 'z' || base === 'y');
  if (!selectAll && !undoRedo) {
    if (mod && !(active && mod === 'Shift')) return refused('disallowed_shortcut_chord');
    if (!active && !meta.isBaseKey) return refused('unsupported_key');
  }
  const key = mod === 'Shift' && meta.code.startsWith('Key') ? meta.key.toUpperCase() : meta.key;
  return Object.freeze({
    ok: true, ...meta, key, modifiers: Object.freeze(modifiers), cdpModifiers: bits[mod] ?? 0, reason: '',
  });
}

export function classifyKeyAuthority({
  step = {}, focusedCtrl = null, isSensitive = false, gameSurfaceActive = false,
} = {}) {
  const rawInput = String(step?.key ?? '');
  const hasKey = rawInput === ' ' || Boolean(rawInput.trim());
  const spec = normalizeGameKeySpec(step?.key, { gameSurfaceActive });
  const deny = (refuse) => ({ ok: false, refuse, isActivation: false, spec });
  const kind = String(focusedCtrl?.kind ?? '').toLowerCase();
  const sensitive = Boolean(
    isSensitive || focusedCtrl?.redacted || focusedCtrl?.isPersonal ||
    focusedCtrl?.personal || kind === 'password' || kind === 'password field',
  );
  if (sensitive && hasKey && !(spec.ok && (spec.code === 'Escape' || spec.code === 'Tab'))) {
    return deny('sensitive_control');
  }
  if (!spec.ok) return deny(spec.reason);
  const editable = focusedCtrl?.isEditable === true || kind.includes('field') || kind === 'cell';
  if (editable && spec.printable && spec.cdpModifiers === 0) return deny('editable_focus_requires_type');

  // Enter is always an activation, including implicit form submission.
  const enter = spec.code === 'Enter' || spec.code === 'NumpadEnter';
  const space = spec.code === 'Space' && (kind === 'button' || kind === 'link');
  return { ok: true, refuse: '', isActivation: enter || space, spec };
}
