// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Authentic allenai/molmoweb2_9B (allenai/molmoweb 9c1b1c0) & Molmo <point/> mimicry adapter (zero RegExp).
// Supports typed `<select>` dropdown option selection (`control.options` / `OutcomeIR.options`), `MODIFIER_SELECT_ALL`, and range slider hints.
import { parseTurnIntent } from '../lib/intent_cues.mjs';
import { isSensitiveControl } from '../lib/observation_store.mjs';
import { inferLanguageFromScripts } from '../lib/text.mjs';
import {
  asIntent, asPlan, asSpeech, cleanSpokenJobLine, decodeVerifierText, hasDuplicateDecodedJsonKeys,
  isConfirmedIntentSafe, isConfirmPhase, isExtraOpAdvertised, matchDropdownOption, normalizePointToView,
  parseJsonLoose, PERSONAL_REFUSAL, resolvePointToControl as rawResolvePointToControl,
  UNSUPPORTED_DRAG_RESULT, VALID_INTENT_ACTIONS, VIEW_BOX,
} from './ir.mjs';
import {
  extractHistory, formatMolmoExecutionHistory, formatPeerPlan, getDropdownInfo,
  getMolmoSelectNote, NEXT_TURN, recordMolmoLastPoint, recordMolmoSelectNote,
  resolveMolmoSession, SELECT_ALL_CHORDS,
} from './molmo_history.mjs';

const [CLICK_ACTS, MOVE_ACTS] = [new Set(['click', 'left_click', 'right_click', 'middle_click', 'double_click', 'triple_click', 'tap']), new Set(['mouse_move', 'move', 'hover', 'cursor_move'])];
const TYPABLE_KINDS = new Set(['text field', 'number field', 'date field', 'time field', 'search field', 'field', 'dropdown', 'list', 'slider']);
const QUESTION_PUNCT = ['?', '？', '؟', '¿', ';', '՞'];
const ACT_TO_INTENT = { stop: 'stop', confirm_no: 'agree_no', confirm_yes: 'agree_yes', modify: 'change', aside: 'aside', task: 'new' };
function turnIntentToIntentIR(tiRaw, transcript = '', language = '') {
  const [lang, ti] = [language || inferLanguageFromScripts(transcript, 'en'), parseTurnIntent(tiRaw, { strict: false, rejectBadConfirm: true })];
  if (!ti) return { irKind: 'intent', action: (tiRaw?.turn_act === 'confirm_yes' || String(tiRaw ?? '').includes('confirm_yes')) ? 'agree_no' : 'unclear', transcript, inEnglish: transcript, language: lang, urgent: false, confidence: 0, uncertain: true, turnIntent: null };
  const [act, defer] = [ACT_TO_INTENT[ti.turn_act] || 'new', ti.uncertain === true];
  const conf = defer && ti.turn_act !== 'aside' ? 0.65 : ti.turn_act === 'stop' ? 0.99 : (ti.turn_act === 'confirm_yes' || ti.turn_act === 'confirm_no') ? 0.98 : ti.turn_act === 'aside' ? 0.92 : 0.9;
  return { irKind: 'intent', action: act, transcript, inEnglish: transcript, language: lang, urgent: !defer && (ti.turn_act === 'stop' || ti.turn_act === 'confirm_no'), confidence: conf, ...(defer && { uncertain: true }), turnIntent: ti };
}
const KEYS = { enter: 'Enter', return: 'Enter', esc: 'Escape', escape: 'Escape', tab: 'Tab', backspace: 'Backspace', delete: 'Delete', del: 'Delete', up: 'ArrowUp', down: 'ArrowDown', left: 'ArrowLeft', right: 'ArrowRight', arrowup: 'ArrowUp', arrowdown: 'ArrowDown', arrowleft: 'ArrowLeft', arrowright: 'ArrowRight', home: 'Home', end: 'End', pageup: 'PageUp', page_up: 'PageUp', pgup: 'PageUp', pagedown: 'PageDown', page_down: 'PageDown', pgdn: 'PageDown', space: 'Space', ' ': 'Space' };

function collapseSpaces(raw) {
  let [out, sp] = ['', true];
  for (const ch of String(raw ?? '')) if (ch <= ' ') { if (!sp) { out += ' '; sp = true; } } else { out += ch; sp = false; }
  return out.trim();
}
function stripTagCi(raw, tagName) {
  let s = String(raw ?? '');
  for (let i = s.toLowerCase().indexOf(tagName); i !== -1; i = s.toLowerCase().indexOf(tagName)) s = `${s.slice(0, i)} ${s.slice(i + tagName.length)}`;
  return s;
}
const clean = (s, max = 200) => collapseSpaces(stripTagCi(stripTagCi(s, '<thought>'), '</thought>')).slice(0, max);
const norm = (s) => collapseSpaces(String(s ?? '').normalize('NFKC')).toLowerCase();
const detectScale = (x, y) => (x > 100 || y > 100 ? 'norm1000' : 'norm100');
const isAsciiAlnum = (c) => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
const isFieldKind = (k = '') => { const kind = String(k ?? ''); return kind.includes('field'); };
const isTypableKind = (k = '') => TYPABLE_KINDS.has(k) || isFieldKind(k);
const hasQuestionPunct = (s = '') => QUESTION_PUNCT.some((q) => String(s).includes(q));
const isQuestionIr = (ir) => Boolean(
  ir?.expectsAnswer === true ||
  (ir?.turnIntent
    ? (ir.turnIntent.expects_answer === true || ir.turnIntent.goal_kind === 'answer_question')
    : hasQuestionPunct(ir?.jobText ?? '')),
);
const unquote = (s) => { const t = String(s ?? '').trim(); return (t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'")) ? t.slice(1, -1) : t; };
const firstQuoted = (s) => { const a = s.indexOf('"'), b = a !== -1 ? s.indexOf('"', a + 1) : -1; return a !== -1 && b > a ? s.slice(a + 1, b) : ''; };

function isPlaceholderOpt(opt) {
  const s = norm(opt);
  return !s || s.endsWith('...') || s.endsWith('…') || (s.startsWith('<') && s.endsWith('>')) || (s.startsWith('--') && s.endsWith('--'));
}

function containsBounded(hayNorm, optNorm) {
  if (!hayNorm || !optNorm) return false;
  for (let pos = 0, i = hayNorm.indexOf(optNorm, 0); i !== -1; pos = i + 1, i = hayNorm.indexOf(optNorm, pos)) {
    const end = i + optNorm.length;
    if ((!isAsciiAlnum(optNorm[0]) || i === 0 || !isAsciiAlnum(hayNorm[i - 1])) && (!isAsciiAlnum(optNorm.at(-1)) || end === hayNorm.length || !isAsciiAlnum(hayNorm[end]))) return true;
  }
  return false;
}

function pickUniqueOption(options, chosen, text) {
  const hay = norm(text);
  if (!hay || !options.length) return null;
  const hits = options.filter((o) => !isPlaceholderOpt(o) && containsBounded(hay, norm(o)));
  if (!hits.length) return null;
  const fresh = chosen ? hits.filter((o) => norm(o) !== norm(chosen)) : hits;
  if (chosen && !fresh.length) return null;
  const pool = [...new Map(fresh.map((o) => [norm(o), o])).values()].sort((a, b) => norm(b).length - norm(a).length);
  return pool.length === 1 || pool.slice(1).every((sub) => norm(pool[0]).includes(norm(sub))) ? pool[0] : null;
}

function resolvePointToControl(pt, controls) {
  const h = rawResolvePointToControl(pt, controls);
  return { control: h.control, sensitive: Boolean(h.sensitive || (h.control && isSensitiveControl(h.control))) };
}

function snapDropdownOption(rawText, control) {
  const want = String(rawText ?? '');
  if (control?.kind !== 'dropdown') return want;
  const { options } = getDropdownInfo(control);
  if (!want.trim() || !options.length) return want;
  return matchDropdownOption(want, options) ?? want;
}

function parseToolCall(raw) {
  const s = String(raw ?? ''), low = s.toLowerCase(), i = low.indexOf('<tool_call>');
  if (i === -1) return null;
  const j = low.indexOf('</tool_call>', i + 11), body = (j === -1 ? s.slice(i + 11) : s.slice(i + 11, j)).trim();
  if (!body || hasDuplicateDecodedJsonKeys(body)) return null;
  try {
    const parsed = JSON.parse(body), inner = parsed?.arguments ?? parsed;
    if (typeof inner === 'string' && hasDuplicateDecodedJsonKeys(inner)) return null;
    const args = typeof inner === 'string' ? JSON.parse(inner) : inner;
    return args && typeof args === 'object' ? { ...(parsed?.name && { _tool: String(parsed.name) }), ...args } : null;
  } catch { return null; }
}

function readTagAttr(tagBody, name) {
  const low = tagBody.toLowerCase();
  for (let pos = 0, idx = low.indexOf(name, 0); idx !== -1; pos = idx + name.length, idx = low.indexOf(name, pos)) {
    let cur = idx + name.length;
    if (!isAsciiAlnum(idx > 0 ? low[idx - 1] : ' ')) {
      while (cur < tagBody.length && tagBody[cur] <= ' ') cur += 1;
      if (tagBody[cur] === '=') {
        for (cur += 1; cur < tagBody.length && tagBody[cur] <= ' '; ) cur += 1;
        const q = tagBody[cur] === '"' || tagBody[cur] === "'" ? tagBody[cur++] : '', start = cur;
        while (cur < tagBody.length && (q ? tagBody[cur] !== q : tagBody[cur] > ' ' && tagBody[cur] !== '/' && tagBody[cur] !== '>')) cur += 1;
        return tagBody.slice(start, cur);
      }
    }
  }
  return null;
}

function parsePoint(raw) {
  const s = String(raw ?? ''), pIdx = s.toLowerCase().indexOf('<point');
  if (pIdx !== -1) {
    const end = s.indexOf('>', pIdx), tagStr = end === -1 ? s.slice(pIdx) : s.slice(pIdx, end);
    const [xs, ys] = [readTagAttr(tagStr, 'x') ?? readTagAttr(tagStr, 'x1'), readTagAttr(tagStr, 'y') ?? readTagAttr(tagStr, 'y1')];
    if (xs !== null && ys !== null && Number.isFinite(Number(xs)) && Number.isFinite(Number(ys))) return { point: [Number(xs), Number(ys)], coordSpace: detectScale(Number(xs), Number(ys)), label: readTagAttr(tagStr, 'alt') ?? '' };
  }
  return null;
}

function extractCallArg(raw, fnName) {
  const s = String(raw ?? ''), low = s.toLowerCase(), target = `${fnName.toLowerCase()}(`;
  for (let pos = 0; ; pos += 1) {
    const i = low.indexOf(target, pos);
    if (i === -1) return null;
    if (i === 0 || !isAsciiAlnum(low[i - 1])) {
      for (let j = i + target.length, depth = 1, q = ''; j < s.length; j += 1) {
        const ch = s[j];
        if (q) { if (ch === q && s[j - 1] !== '\\') q = ''; }
        else if (ch === '"' || ch === "'") q = ch;
        else if (ch === '(') depth += 1;
        else if (ch === ')' && --depth === 0) return s.slice(i + target.length, j).trim();
      }
    }
    pos = i;
  }
}

function formatMolmoOpHints(ir = {}, ctx = {}) {
  const sigs = [];
  if (isExtraOpAdvertised('open_tab', ir, ctx)) sigs.push('open_tab(url)', 'switch_tab(to)', 'navigate(url)', 'back()', 'forward()');
  if (isExtraOpAdvertised('drag', ir, ctx)) sigs.push('left_click_drag(start_coordinate, coordinate)');
  return sigs.length ? `\nHint: Surface tools available via computer_use: ${sigs.join(', ')}.` : '';
}

function encode(role, ir = {}, ctx = {}) {
  const model = ctx.model || 'allenai/molmoweb2_9B', mainImg = ir.rawScreenshotUrl || ir.screenshotUrl || '', imgParts = mainImg ? [{ type: 'image_url', image_url: { url: mainImg } }] : [];
  if (role === 'verifier' || role === 'speaker' || role === 'listener') {
    const extraParts = (ir.extraImages ?? []).map((url) => ({ type: 'image_url', image_url: { url } }));
    const text = role === 'verifier' ? `Goal: ${ir.jobText}\nProposed action: ${ir.proposals?.[0] ? formatPeerPlan(ir.proposals[0], 'norm1000', ir) : 'none'}\nReply APPROVE, REVISE, or REJECT.`
      : role === 'speaker' ? `Say in one short natural sentence (${ir.language || 'en'}): ${ir.text ?? ''}` : `Classify user intent (new, change, stop, continue, aside): ${ir.transcript ?? ir.jobText ?? ''}`;
    return { model, messages: [{ role: 'user', content: [...imgParts, ...extraParts, { type: 'text', text }] }], temperature: 0, max_tokens: ctx.maxTokens ?? 160 };
  }
  const rawTarget = cleanSpokenJobLine(ir.targetQuery || ir.targetLabel || ir.jobText || '');
  const order = role === 'grounder' && Boolean(ir.targetQuery || ir.targetLabel) ? `Click ${rawTarget}` : rawTarget;
  const peers = (ir.proposals ?? []).length ? `\nHint: Peer ideas: ${ir.proposals.map((p) => formatPeerPlan(p, 'norm1000', ir)).join(' | ')}` : '';
  const notes = (ir.critiques ?? []).length ? `\nHint: ${ir.critiques.flatMap((c) => c.issues).join('; ')}` : '';
  const hintRefs = (ir.hints ?? []).length ? `\nHint: Reference targets: ${ir.hints.map((h) => `${h.kind ?? 'ref'}:${h.targetId ?? h.label ?? ''}`).join(', ')}` : '';
  const opHint = role === 'planner' ? formatMolmoOpHints(ir, ctx) : '';
  const hist = role === 'planner' ? extractHistory(ir, ctx) : [];
  const hasHeldTell = role === 'planner' && hist.some((s) => s?.outcome?.code === 'UNGROUNDED_TELL' ||
    (String(s?.said ?? '').toLowerCase().split(' ')[0] === 'tell' && String(s?.result ?? '').toLowerCase().split(' ')[0] === 'not'));
  const encodeWantsTell = isQuestionIr(ir) || (!ir?.turnIntent && Boolean(ctx?.instructions && String(ctx.instructions).includes('"tell"')));
  const verbatim = hasHeldTell
    ? '\nHint: Reply with ONLY the exact requested words from the page, no extra intro or completion summary.'
    : role === 'planner' && encodeWantsTell
      ? '\nHint: In terminate/answer, give ONLY the exact requested answer or verbatim passage from the page (do not append unrequested totals or side metrics).'
      : '';
  const hint = `${peers}${notes}${hintRefs}${opHint}${verbatim}`;
  if (!hist.length) {
    if (role === 'planner') resolveMolmoSession(order, [], false, ir, ctx);
    return { model, messages: [{ role: 'system', content: 'molmoweb' }, { role: 'user', content: [...imgParts, { type: 'text', text: `\n${order}${hint}` }] }], temperature: 0, max_tokens: ctx.maxTokens ?? 600 };
  }
  const { steps, trimmed, tailNote } = formatMolmoExecutionHistory(order, ir, ctx, hist);
  return {
    model, temperature: 0, max_tokens: ctx.maxTokens ?? 600,
    messages: [{ role: 'system', content: 'molmoweb' }, ...trimmed.flatMap((t) => [{ role: 'user', content: t.user }, { role: 'assistant', content: t.answer }]), { role: 'user', content: [...imgParts, { type: 'text', text: `\n${steps.at(-1).did}${tailNote}${hint}\n${NEXT_TURN}` }] }],
  };
}

function lastClickedDropdown(hist, controls) {
  const last = hist.at(-1), sToks = String(last?.said ?? '').toLowerCase().split(' ');
  const wasDropClick = (sToks[0] === 'click' && sToks[1] === 'dropdown') || last?.outcome?.code === 'SELECT_NEEDS_VALUE' || last?.do === 'click';
  if (!last || !wasDropClick) return null;
  if (last.on != null) {
    const byOn = controls.find((c) => c.kind === 'dropdown' && (c.n === last.on || c.tag === last.on || c.id === last.on));
    if (byOn) return byOn;
  }
  if (last.outcome?.code !== 'SELECT_NEEDS_VALUE' && !(sToks[0] === 'click' && sToks[1] === 'dropdown')) return null;
  const named = firstQuoted(last.said ?? '').toLowerCase();
  return named ? controls.find((c) => c.kind === 'dropdown' && String(c.name ?? '').toLowerCase() === named) ?? null : null;
}

function resolveTypeTarget(viewPt, hit, ir, ctx, thought = '') {
  if (hit?.sensitive) return { control: hit.control, sensitive: true };
  if (hit?.control && isTypableKind(hit.control.kind)) return { control: hit.control, sensitive: false };
  const controls = ir.controls ?? [], typable = controls.filter((c) => c.n > 0 && !c.out && isTypableKind(c.kind));
  if (viewPt) {
    const near = typable.map((c) => ({ c, d: Math.hypot(c.x - viewPt[0], c.y - viewPt[1]) })).filter((r) => r.d <= 40).sort((a, b) => a.d - b.d)[0]?.c;
    if (near) return { control: near, sensitive: isSensitiveControl(near) };
    if (hit?.control) return { control: hit.control, sensitive: false };
  }
  const hist = extractHistory(ir, ctx), openDrop = lastClickedDropdown(hist, typable);
  if (openDrop) return { control: openDrop, sensitive: isSensitiveControl(openDrop) };
  const focused = controls.find((c) => c.n > 0 && Boolean(c.isFocused || c.focused));
  if (focused) return { control: focused, sensitive: isSensitiveControl(focused) };
  const lastRef = hist.at(-1)?.on;
  if (lastRef != null) {
    const byRef = typable.find((c) => c.n === lastRef || c.tag === lastRef || c.id === lastRef);
    if (byRef) return { control: byRef, sensitive: isSensitiveControl(byRef) };
  }
  const lastName = firstQuoted(hist.at(-1)?.said ?? '').toLowerCase();
  const lastHit = lastName ? typable.find((c) => String(c.name ?? '').toLowerCase() === lastName) : null;
  if (lastHit) return { control: lastHit, sensitive: isSensitiveControl(lastHit) };
  const cue = norm(`${thought} ${ir.jobText ?? ''}`);
  const byCue = cue ? typable.map((c) => ({ c, score: norm(`${c.name ?? ''} ${c.of ?? ''}`).split(' ').filter((w) => w.length >= 2 && cue.includes(w)).length + (isFieldKind(c.kind) ? 0.25 : 0) })).filter((r) => r.score >= 1).sort((a, b) => b.score - a.score) : [];
  if (byCue.length) return { control: byCue[0].c, sensitive: isSensitiveControl(byCue[0].c) };
  const fields = typable.filter((c) => isFieldKind(c.kind));
  const sole = fields.length === 1 ? fields[0] : (fields.length === 0 && typable.length === 1 ? typable[0] : null);
  return { control: sole, sensitive: isSensitiveControl(sole) };
}

function resolveClickOrDropdown(viewPt, hit, ir, thought, hintName = '') {
  let [pt, h] = [viewPt, hit];
  if (!pt) {
    const q = norm(hintName || firstQuoted(thought)), matches = q ? (ir.controls ?? []).filter((c) => c.n > 0 && !c.out && norm(c.name) === q) : [];
    if (matches.length === 1) [pt, h] = [[matches[0].x, matches[0].y], { control: matches[0], sensitive: isSensitiveControl(matches[0]) }];
  }
  if (!pt) return asPlan({ op: 'wait', rationale: thought, needsGrounding: true });
  if (!h.sensitive && h.control?.kind === 'dropdown' && !h.control.disabled && h.control.ariaDisabled !== true) {
    const { options, chosen } = getDropdownInfo(h.control);
    const matched = pickUniqueOption(options, chosen, thought);
    if (matched) return asPlan({ op: 'type', targetId: h.control.n, point: [Math.round(pt[0]), Math.round(pt[1])], coordSpace: 'view', text: matched, rationale: thought });
  }
  return asPlan({ op: 'click', targetId: h.control?.n ?? null, point: [Math.round(pt[0]), Math.round(pt[1])], coordSpace: 'view', rationale: thought, blockedReason: h.sensitive ? PERSONAL_REFUSAL : '' });
}

function decodeVerifier(vtxt, viewPt, hit) {
  return decodeVerifierText(vtxt, {
    parseSuggested: () => (viewPt ? asPlan({ op: 'click', targetId: hit.control?.n ?? null, point: [Math.round(viewPt[0]), Math.round(viewPt[1])], coordSpace: 'view' }) : null),
  });
}

function decodeListener(text, ir = {}, ctx = {}) {
  const lang = ir.language || 'en', confirm = isConfirmPhase(ir, ctx);
  const midJob = Boolean(confirm || ctx?.midJob || (ctx?.turnPhase && ctx.turnPhase !== 'initial'));
  const failClosed = () => asIntent({ action: confirm ? 'agree_no' : 'unclear', transcript: confirm ? 'not_yes' : '', language: lang, confidence: 0, urgent: false });
  if (!text) return failClosed();
  const obj = parseJsonLoose(text);
  if (obj?.turn_act) {
    const mapped = turnIntentToIntentIR(obj, obj.transcript ?? text, lang);
    return confirm && !isConfirmedIntentSafe(mapped, ctx?.parts?.requiredCommitScope ?? ir?.requiredCommitScope) ? failClosed() : mapped;
  }
  if (obj?.answer === 'yes' || obj?.answer === 'not_yes') {
    const cand = asIntent({ ...obj, action: obj.answer === 'yes' ? 'agree_yes' : 'agree_no', transcript: obj.answer, language: lang, urgent: false });
    return cand.action === 'agree_yes' && !isConfirmedIntentSafe(cand, ctx?.parts?.requiredCommitScope ?? ir?.requiredCommitScope) ? failClosed() : cand;
  }
  if (obj) {
    if (!obj.action || !VALID_INTENT_ACTIONS.has(obj.action) || obj.action === 'unclear') return failClosed();
    const cand = asIntent({ language: lang, ...obj });
    if (confirm) return cand.action === 'agree_yes' && isConfirmedIntentSafe(cand, ctx?.parts?.requiredCommitScope ?? ir?.requiredCommitScope) ? cand : failClosed();
    return cand;
  }
  const low = text.toLowerCase();
  if (low === 'stop' || low === 'stop!') return asIntent({ action: 'stop', transcript: text, language: lang });
  if (confirm) return low === 'yes' ? asIntent({ action: 'agree_yes', transcript: text, language: lang, urgent: false }) : failClosed();
  if (low === 'change') return asIntent({ action: 'change', transcript: text, language: lang });
  if (midJob) return failClosed();
  return asIntent({ action: 'new', transcript: text, language: lang });
}

function decode(role, rawText, ir = {}, ctx = {}) {
  const text = String(rawText ?? '').trim(), view = ir.view ?? VIEW_BOX, controls = ir.controls ?? [], callArgs = parseToolCall(text);
  if (callArgs) {
    const tcIdx = text.toLowerCase().indexOf('<tool_call>'), thought = clean(tcIdx === -1 ? '' : text.slice(0, tcIdx));
    const act = String(callArgs.action ?? callArgs.do ?? '').toLowerCase();
    const riskOpt = typeof callArgs.risk === 'string' && callArgs.risk ? { risk: callArgs.risk } : {};
    if (act === 'left_click_drag' || act === 'drag') return asPlan({ op: 'drag', rationale: thought, ...riskOpt, unsupported: true, blockedReason: UNSUPPORTED_DRAG_RESULT });
    const rawPt = callArgs.coordinate ?? callArgs.coordinates ?? callArgs.point ?? callArgs.start_coordinate ?? (callArgs.x != null && callArgs.y != null ? [callArgs.x, callArgs.y] : null);
    const coord = Array.isArray(rawPt) && rawPt.length >= 2 ? [Number(rawPt[0]), Number(rawPt[1])] : null;
    const viewPt = coord && coord.every(Number.isFinite) ? normalizePointToView(coord, 'norm1000', view) : null;
    if (ir.jobText && viewPt) recordMolmoLastPoint(ir.jobText, [Math.round(viewPt[0]), Math.round(viewPt[1])], ir, ctx);
    const hit = viewPt ? resolvePointToControl(viewPt, controls) : { control: null, sensitive: false };
    if (role === 'grounder') return asPlan({ op: 'click', targetId: hit.control?.n ?? null, targetLabel: ir.targetQuery || ir.targetLabel || '', point: viewPt ? [Math.round(viewPt[0]), Math.round(viewPt[1])] : null, coordSpace: 'view', rationale: thought, needsGrounding: !viewPt, blockedReason: hit.sensitive ? PERSONAL_REFUSAL : '' });
    if (role === 'verifier') {
      const ans = String(callArgs.answer ?? callArgs.text ?? '').trim();
      const verdictText = act !== 'terminate' || callArgs.status === 'failure' ? 'REJECT' : (ans || 'APPROVE');
      return decodeVerifier(verdictText, viewPt, hit);
    }
    if (CLICK_ACTS.has(act) || (MOVE_ACTS.has(act) && (hit?.control || !viewPt))) return { ...resolveClickOrDropdown(viewPt, hit, ir, thought, String(callArgs.text ?? callArgs.target ?? '')), ...riskOpt };
    if (act === 'type') {
      if (callArgs.text == null) return asPlan({ op: 'invalid', rationale: thought, ...riskOpt, needsGrounding: true });
      const resolved = resolveTypeTarget(viewPt, hit, ir, ctx, thought);
      return asPlan({ op: 'type', targetId: resolved.control?.n ?? null, ...(viewPt && { point: [Math.round(viewPt[0]), Math.round(viewPt[1])], coordSpace: 'view' }), text: snapDropdownOption(String(callArgs.text ?? ''), resolved.control), rationale: thought, ...riskOpt, needsGrounding: !resolved.control && !viewPt, blockedReason: resolved.sensitive ? PERSONAL_REFUSAL : '' });
    }
    if (act === 'key') {
      const chord = [callArgs.keys ?? callArgs.key ?? []].flat().map(String).join('+').trim(), lower = chord.toLowerCase();
      const hist = extractHistory(ir, ctx), prevStep = hist.at(-1), prevNote = getMolmoSelectNote(`${ir.jobText}|${hist.length - 1}`, ir, ctx);
      const prevToks = String(prevStep?.said ?? '').toLowerCase().split(' ');
      const lastAll = prevNote?.type === 'select_all' || prevStep?.outcome?.code === 'MODIFIER_SELECT_ALL' ||
        ((prevStep?.do === 'key' || prevToks[0] === 'press') && SELECT_ALL_CHORDS.has(String(prevStep?.key || prevToks.slice(1).join(' ')).trim().toLowerCase()));
      if (SELECT_ALL_CHORDS.has(lower)) {
        if (!lastAll && ir.fixes?.structuredIO) return asPlan({ op: 'key', key: 'ControlOrMeta+a', rationale: thought, ...riskOpt });
        recordMolmoSelectNote(`${ir.jobText}|${hist.length}`, { type: 'select_all', chord: chord || 'ControlOrMeta+a' }, ir, ctx);
        return asPlan({ op: 'wait', rationale: thought, ...riskOpt });
      }
      const mapped = KEYS[lower];
      if ((mapped === 'Backspace' || mapped === 'Delete') && lastAll) {
        const resolved = resolveTypeTarget(viewPt, hit, ir, ctx, thought);
        if (resolved.control) return asPlan({ op: 'type', targetId: resolved.control.n, text: '', rationale: thought, ...riskOpt, blockedReason: resolved.sensitive ? PERSONAL_REFUSAL : '' });
      }
      if (mapped) return asPlan({ op: 'key', key: mapped, rationale: thought, ...riskOpt });
      if ([...chord].length === 1) {
        const resolved = resolveTypeTarget(viewPt, hit, ir, ctx, thought);
        return asPlan({ op: 'type', targetId: resolved.control?.n ?? null, text: chord, rationale: thought, ...riskOpt, blockedReason: resolved.sensitive ? PERSONAL_REFUSAL : '' });
      }
      return asPlan({ op: 'wait', rationale: thought, ...riskOpt });
    }
    if (act === 'scroll') {
      const n = Number(callArgs.pixels) || 0, dir = String(callArgs.direction ?? '').trim().toLowerCase();
      const up = dir ? (dir === 'up' || dir === 'u' || dir === 'north') : n > 0;
      const mag = Math.round((Math.abs(n) / 1000) * view.height) || 240;
      return asPlan({ op: 'scroll', dy: up ? -mag : mag, rationale: thought, ...riskOpt });
    }
    if (act === 'wait') return asPlan({ op: 'wait', rationale: thought, ...riskOpt });
    if (act === 'terminate' || act === 'done' || act === 'answer') {
      const ans = String(callArgs.answer ?? callArgs.text ?? '').trim(), isFail = callArgs.status === 'failure';
      if (isFail) return asPlan({ op: 'done', ...((ans || thought) && { text: ans || thought }), failed: true, rationale: ans || thought, ...riskOpt });
      const heldTell = !ir?.turnIntent && extractHistory(ir, ctx).some((s) => {
        if (s?.outcome?.code === 'NOT_TOLD' || s?.outcome?.code === 'NEEDS_TELL') return true;
        const rToks = String(s?.result ?? '').toLowerCase().replaceAll(',', '').split(' ');
        return rToks.some((w, idx) => w === 'told' && rToks[idx - 1] === 'be' && rToks[idx - 2] === 'to');
      });
      const allowTell = act === 'answer' || isQuestionIr(ir) || heldTell;
      if (allowTell && ans) return asPlan({ op: 'tell', text: ans, rationale: thought, ...riskOpt });
      return asPlan({ op: 'done', ...(ans && { text: ans }), rationale: ans || thought, ...riskOpt });
    }
    const badAct = act || (callArgs._tool && callArgs._tool !== 'computer_use' ? String(callArgs._tool).toLowerCase() : '');
    if (badAct || callArgs.url) recordMolmoSelectNote(`${ir.jobText}|${extractHistory(ir, ctx).length}`, { type: 'no_goto', act: badAct || 'goto', url: String(callArgs.url ?? '') }, ir, ctx);
    return asPlan({ op: 'wait', rationale: thought, ...riskOpt, needsGrounding: true });
  }

  if (role !== 'grounder' && text.toLowerCase().includes('<tool_call>')) return asPlan({ op: 'wait', rationale: clean(text), needsGrounding: true });
  const pt = parsePoint(text);
  let viewPt = pt ? normalizePointToView(pt.point, pt.coordSpace, view) : null;
  const jsonObj = !viewPt ? parseJsonLoose(text) : null;
  if (!viewPt && role === 'grounder' && jsonObj) {
    const rawGPt = Array.isArray(jsonObj.point ?? jsonObj.at ?? jsonObj.coordinate)
      ? (jsonObj.point ?? jsonObj.at ?? jsonObj.coordinate)
      : (jsonObj.x != null && jsonObj.y != null && Number.isFinite(Number(jsonObj.x)) && Number.isFinite(Number(jsonObj.y)) ? [Number(jsonObj.x), Number(jsonObj.y)] : null);
    if (rawGPt && rawGPt.length >= 2 && Number.isFinite(Number(rawGPt[0])) && Number.isFinite(Number(rawGPt[1]))) {
      viewPt = normalizePointToView([Number(rawGPt[0]), Number(rawGPt[1])], jsonObj.coordSpace || detectScale(Number(rawGPt[0]), Number(rawGPt[1])), view);
    }
  }
  const hit = viewPt ? resolvePointToControl(viewPt, controls) : { control: null, sensitive: false };
  if (role === 'grounder') return asPlan({ op: 'click', targetId: hit.control?.n ?? null, targetLabel: jsonObj?.targetLabel || pt?.label || ir.targetQuery || ir.targetLabel || '', point: viewPt ? [Math.round(viewPt[0]), Math.round(viewPt[1])] : null, coordSpace: 'view', needsGrounding: !viewPt, blockedReason: hit.sensitive ? PERSONAL_REFUSAL : '' });
  if (role === 'verifier') return decodeVerifier(text, viewPt, hit);
  if (role === 'speaker') return asSpeech({ text, language: ir.language || 'en' });
  if (role === 'listener') return decodeListener(text, ir, ctx);
  if (extractCallArg(text, 'done') !== null) return asPlan({ op: 'done', rationale: text });
  if (extractCallArg(text, 'drag') !== null) return asPlan({ op: 'drag', rationale: text, unsupported: true, blockedReason: UNSUPPORTED_DRAG_RESULT });
  const [tellArg, keyArg, scrollArg, typeArg] = ['tell', 'key', 'scroll', 'type'].map((fn) => extractCallArg(text, fn));
  if (tellArg !== null) return asPlan({ op: 'tell', text: unquote(tellArg), rationale: text });
  if (keyArg !== null) return asPlan({ op: 'key', key: unquote(keyArg), rationale: text });
  if (scrollArg !== null) { const [dir = '', amt = ''] = scrollArg.split(',').map((s) => s.trim()), mag = Number(amt) || 240; return asPlan({ op: 'scroll', dy: dir.toLowerCase() === 'up' ? -mag : mag, rationale: text }); }
  if (typeArg !== null && typeArg.includes(',')) {
    const resolved = resolveTypeTarget(viewPt, hit, ir, ctx);
    const val = snapDropdownOption(unquote(typeArg.slice(typeArg.lastIndexOf(',') + 1)), resolved.control);
    return asPlan({ op: 'type', targetId: resolved.control?.n ?? null, targetLabel: pt?.label ?? '', ...(viewPt && { point: [Math.round(viewPt[0]), Math.round(viewPt[1])], coordSpace: 'view' }), text: val, rationale: text, needsGrounding: !resolved.control && !viewPt, blockedReason: resolved.sensitive ? PERSONAL_REFUSAL : '' });
  }
  if (viewPt) { const plan = resolveClickOrDropdown(viewPt, hit, ir, text); return pt?.label ? { ...plan, targetLabel: pt.label } : plan; }
  if (jsonObj && jsonObj.name === 'click' && jsonObj.x != null && jsonObj.y != null && Number.isFinite(Number(jsonObj.x)) && Number.isFinite(Number(jsonObj.y))) {
    const jPt = normalizePointToView([Number(jsonObj.x), Number(jsonObj.y)], detectScale(Number(jsonObj.x), Number(jsonObj.y)), view);
    const jHit = jPt ? resolvePointToControl(jPt, controls) : { control: null, sensitive: false };
    return asPlan({ op: 'click', targetId: jHit.control?.n ?? null, point: jPt ? [Math.round(jPt[0]), Math.round(jPt[1])] : null, coordSpace: 'view', rationale: text.split('{')[0].trim(), blockedReason: jHit.sensitive ? PERSONAL_REFUSAL : '' });
  }
  if (jsonObj && (jsonObj.do || jsonObj.op)) {
    const jOp = jsonObj.do || jsonObj.op || 'wait';
    if (jOp === 'type' && jsonObj.text == null) return asPlan({ op: 'invalid', rationale: text.split('{')[0].trim(), needsGrounding: true });
    const rawOn = jsonObj.on ?? jsonObj.targetId;
    const ctrl = rawOn != null ? controls.find((c) => c.n === rawOn || String(c.tag ?? '').toLowerCase() === String(rawOn).toLowerCase()) : null;
    const rawJPt = Array.isArray(jsonObj.point ?? jsonObj.at) ? (jsonObj.point ?? jsonObj.at) : null;
    const jVp = rawJPt ? normalizePointToView(rawJPt, jsonObj.coordSpace || 'view', view) : null;
    const jHit = jVp ? resolvePointToControl(jVp, controls) : { control: null, sensitive: false };
    const sens = Boolean((ctrl && isSensitiveControl(ctrl)) || jHit.sensitive);
    return asPlan({
      op: jOp, targetId: ctrl?.n ?? jHit.control?.n ?? (typeof rawOn === 'number' ? rawOn : null),
      ...(jVp && { point: [Math.round(jVp[0]), Math.round(jVp[1])], coordSpace: 'view' }),
      text: jsonObj.text ?? '', key: jsonObj.key ?? '', keys: jsonObj.keys, url: jsonObj.url ?? '', surfaceId: jsonObj.surfaceId ?? '',
      ...(jsonObj.to != null && { to: jsonObj.to }), ...(typeof jsonObj.risk === 'string' && jsonObj.risk && { risk: jsonObj.risk }),
      rationale: text.split('{')[0].trim(), blockedReason: sens ? PERSONAL_REFUSAL : '',
    });
  }
  return asPlan({ op: 'wait', rationale: text, needsGrounding: true });
}

export const molmoweb2 = {
  id: 'molmoweb2', label: 'MolmoWeb2-9B (Vision Pointing & 0..1000 Tool Calls)', encode, decode,
  capabilities: { nativeTools: false, structuredJson: false, continueFinalMessage: false, logprobs: false, duplexTools: false, visionPointing: true, pixelGrounder: true, actionFirst: false, silentWorker: true, coordSpace: 'norm1000' },
};
