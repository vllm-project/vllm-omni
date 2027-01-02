// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { lstatSync, readFileSync, readdirSync } from 'node:fs';
import { join, posix, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const words = text => new Set(text.toLowerCase().split(' '));
// Enumerated platform vocabulary. These domains license collections, not prose tests on labels.
const technical = words(
  'a abbr address area article aside audio b base bdi bdo blockquote body br button canvas caption cite code col colgroup data datalist dd del ' +
  'details dfn dialog div dl dt em embed fieldset figcaption figure footer form head header hgroup hr html i iframe img input ins kbd label legend ' +
  'li link main map mark menu meta meter nav noscript object ol optgroup option output p picture pre progress q rp rt ruby s samp script search ' +
  'section select slot small source span strong style sub summary sup table tbody td template textarea tfoot th thead time title tr track u ul var ' +
  'video wbr svg path g rect circle text math foreignObject accept accesskey action allow alt async autocapitalize autocomplete autofocus autoplay ' +
  'capture checked charset class className cols colspan content contenteditable controls coords crossorigin datetime decoding default defer dir ' +
  'disabled download draggable enctype for formaction formmethod formtarget headers height hidden href id inert inputmode integrity is kind lang ' +
  'list loading max maxlength method min minlength multiple muted name nonce open pattern placeholder popover poster readonly rel required role rows ' +
  'rowspan scope selected shape size sizes spellcheck src srcset step tabindex target translate type usemap value width wrap innerText textContent ' +
  'autocorrect blocking challenge dirname enterkeyhint formnovalidate itemid itemprop itemref itemscope itemtype loop low novalidate optimum part ' +
  'popovertarget preload referrerpolicy reversed sandbox start srcdoc srclang virtualkeyboardpolicy writingsuggestions getAttribute nodeName tagName ' +
  'localName dataset attributes parentElement children ownerDocument outerHTML innerHTML classList aria item acceptCharset ' +
  'alert alertdialog application banner cell checkbox columnheader combobox command comment complementary composite contentinfo definition deletion ' +
  'directory document emphasis feed generic grid gridcell group heading insertion landmark listbox listitem log marquee menubar menuitem ' +
  'menuitemcheckbox menuitemradio navigation none note paragraph presentation progressbar radio radiogroup range region row rowgroup rowheader ' +
  'scrollbar searchbox sectionhead separator slider spinbutton status subscript suggestion superscript switch tab tablist tabpanel term textbox ' +
  'timer toolbar tooltip tree treegrid treeitem widget window on off nickname username organization country email tel url impp photo bday sex ' +
  'language shipping billing home work mobile fax pager webauthn password number date month week color file image reset submit associationlist doc ' +
  'graphics ' +
  'display visibility opacity overflow position cursor transform filter flex float clear background border margin padding font fontSize fontWeight ' +
  'zIndex pointerEvents boxSizing lineHeight textAlign whitespace outline resize order appearance transition overflowX overflowY backgroundColor ' +
  'borderColor boxShadow alignItems justifyContent flexDirection gap animation clipPath overflowWrap maxWidth maxHeight minWidth minHeight marginTop ' +
  'marginBottom paddingLeft paddingRight backgroundImage objectFit flexWrap alignSelf alignContent justifySelf justifyItems gridArea gridColumn ' +
  'gridRow textDecoration textOverflow userSelect scale rotate skew matrix inset contain cover repeat medium large bold italic nowrap smooth ' +
  'ellipsis uppercase lowercase capitalize dashed dotted double ridge groove outset baseline horizontal vertical transparent black white red green ' +
  'blue inline block contents absolute static fixed relative sticky visible collapse auto inherit initial solid normal revert unset scroll clip ' +
  'pointer left right middle top bottom center column end stretch orange purple yellow gray grey pink brown currentColor fitContent lineBreak ' +
  'arrowup arrowdown arrowleft arrowright enter return escape esc backspace delete insert space spacebar control ctrl shift controlormeta altgraph ' +
  'capslock numlock scrolllock pageup pagedown contextmenu pause printscreen click dblclick auxclick keydown keyup keypress beforeinput change focus ' +
  'blur focusin focusout pointerdown pointerup pointermove pointercancel pointerenter pointerleave pointerover pointerout mousedown mouseup ' +
  'mousemove mouseenter mouseleave mouseover mouseout wheel touchstart touchmove touchcancel touchend drag dragstart dragend dragover drop load ' +
  'error message paste cut copy compositionstart compositionend compositionupdate readystatechange DOMContentLoaded dragenter dragleave dragexit ' +
  'mousewheel pointerrawupdate gotpointercapture lostpointercapture cancel invalid beforeunload popstate hashchange unload online offline pageshow ' +
  'pagehide visibilitychange selectionchange animationend transitionend pointerlockchange scrollend beforetoggle toggle ' +
  'http https localhost get post put patch options connect trace fetch xmlhttprequest beacon ping ws wss blob op do act cmd task captcha recaptcha ' +
  'hcaptcha turnstile altcha funcaptcha arkose ftp mailto about ' +
  'safe_ui cart_or_draft irreversible_commit destructive_delete security_bypass confirm_yes confirm_no answer_question commit_action edit_fields ' +
  'navigate general explicit_structured ok noop refused unknown held authorized blocked yes no not_yes stop go_on new else continue unclear approve ' +
  'revise reject abstain key wait done tell hover move press release dictate look sampleGameSurface releaseHeldInputs close envInstanceId surfaceKey ' +
  'windowId windowGeneration docGeneration taskRevision units focusedWindowId focusedElementId x y point from to modifiers event clientX clientY ' +
  'string boolean function undefined null symbol bigint verdict asksConfirmation dispatched requiredCommitScope receiptStatus effectOccurred ' +
  'dispatchedToPage preInputRefused reason modelOutput planStep turnIntent driverReceipt outcomeStatus verified ledgerMutationCount confirmSig ' +
  'controlRisk questionId asks isPersonal approvedCommit __confirmedCommit');
const wordBreak = new Intl.Segmenter('en', { granularity: 'word' });
const digits = new Set(Intl.supportedValuesOf('numberingSystem').filter(n => n !== 'hanidec').flatMap(numberingSystem =>
  [...new Intl.NumberFormat('en', { numberingSystem, useGrouping: false }).format(9876543210)]));
const ascii = c => c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z';
const foreign = c => c >= '\u00c0' && !digits.has(c) && !'“”‘’—–…•●⚫∗✱×÷−$€£¥₹₽₩₪₫₴₦₱₲₵₸₺₼₾₿？؟¿;՞٫٬'.includes(c) &&
  wordBreak.segment(c).containing(0)?.isWordLike === true;
const letter = c => ascii(c) || foreign(c);
const graphemes = new Intl.Segmenter('en', { granularity: 'grapheme' });
function word(s) {
  if (!s) return false;
  if ([...s].every(ascii)) return s.toUpperCase() !== s;
  for (const { segment } of graphemes.segment(s)) if (!letter(String.fromCodePoint(segment.codePointAt(0)))) return false;
  return true;
}
const currencies = new Set(Intl.supportedValuesOf('currency'));
const allowed = s => currencies.has(s) || technical.has(s.toLowerCase()) || s.startsWith('aria-') || s.startsWith('data-');
const idChar = c => ascii(c) || c >= '0' && c <= '9' || c === '_' || c === '$' || c >= '\u0080' && c.trim();

// Strings have no syntax token. Pairing delimiters once lets outer collections skip nested expressions.
function lex(source) {
  const s = source.replaceAll('\r\n', '\n').replaceAll('\r', '\n').replaceAll('\u2028', '\n').replaceAll('\u2029', '\n');
  const tokens = [], stack = [];
  let i = 0, line = 1, resume = false;
  function escape() {
    const c = s[i++];
    if (c === '\n') { line++; return ''; }
    if (c !== 'u' && c !== 'x') return ({ n: '\n', r: '\r', t: '\t', b: '\b', v: '\v', f: '\f' })[c] ?? c ?? '';
    const brace = c === 'u' && s[i] === '{', start = i + Number(brace);
    let end = start;
    while (end < start + (brace ? 6 : c === 'u' ? 4 : 2) && s[end] && '0123456789abcdefABCDEF'.includes(s[end])) end++;
    const code = Number('0x' + s.slice(start, end));
    if (!Number.isFinite(code) || code > 0x10ffff || brace && s[end] !== '}') return c;
    i = end + Number(brace);
    return String.fromCodePoint(code);
  }
  function pattern() {
    const p = tokens.at(-1), v = p?.op;
    if (!p) return true;
    if (v === ')') return ['if','while','for','with','catch','switch'].includes(tokens[p.pair - 1]?.op);
    if (v === '}') return p.block;
    return p.kind === 'id' ? ['case','delete','do','else','in','instanceof','of','return','throw','typeof','void','yield','await'].includes(v)
      : p.kind === 'op' && ![']','++','--','.','?.'].includes(v);
  }
  while (i < s.length || resume) {
    const start = line, c = s[i], next = s[i + 1];
    if (resume || c === "'" || c === '"' || c === tick) {
      const quote = resume ? tick : s[i++], continued = resume;
      let text = '', interpolation = false, at = 0;
      resume = false;
      while (i < s.length) {
        let ch = s[i++];
        if (ch === quote) break;
        if (quote === tick && ch === '$' && s[i] === '{') { i++; interpolation = true; break; }
        if (ch === '\\') ch = escape();
        else if (ch === '\n') line++;
        if (ch.length === 1 && ch >= '\ud800' && ch <= '\udbff' && s[i] >= '\udc00' && s[i] <= '\udfff') ch += s[i++];
        if (!at && ch && foreign(ch)) at = line;
        text += ch;
      }
      if (!at) for (const ch of text) if (foreign(ch)) { at = start; break; }
      const left = tokens.at(-2);
      if (!continued && !interpolation && tokens.at(-1)?.op === '+' && left?.kind === 'str') {
        tokens.pop();
        left.text += text;
        left.at ||= at;
      } else tokens.push({ kind: continued || interpolation ? 'part' : 'str', text, line: start, at });
      if (interpolation) { stack.push(tokens.length); tokens.push({ op: '$' + '{', kind: 'op', line }); }
      continue;
    }
    if (!c.trim()) { i++; if (c === '\n') line++; continue; }
    if (c === '/' && next === '/' || !i && c === '#' && next === '!') {
      while (i < s.length && s[i] !== '\n') i++;
      continue;
    }
    if (c === '/' && next === '*') {
      i += 2;
      while (i < s.length && !s.startsWith('*/', i)) if (s[i++] === '\n') line++;
      i += 2;
      continue;
    }
    if (c === '/' && pattern()) {
      tokens.push({ kind: 'regex', line });
      i++;
      let cls = false;
      while (i < s.length && s[i] !== '\n') {
        const ch = s[i++];
        if (ch === '\\') { if (s[i] !== '\n') i++; }
        else if (ch === '[') cls = true;
        else if (ch === ']') cls = false;
        else if (ch === '/' && !cls) break;
      }
      while (ascii(s[i])) i++;
      continue;
    }
    if (idChar(c) || c === '\\') {
      let op = '';
      while (idChar(s[i]) || s[i] === '\\') op += s[i++] === '\\' ? escape() : s[i-1];
      tokens.push({ kind: c >= '0' && c <= '9' ? 'num' : 'id', op, line: start });
      continue;
    }
    const op = ['===','!==','&&=','||=','??=','=>','==','!=','>=','<=','++','--','?.','&&','||','??'].find(x => s.startsWith(x, i)) ?? c;
    i += op.length;
    const token = { op, kind: 'op', line };
    if ('({['.includes(op)) stack.push(tokens.length);
    if (')}]'.includes(op) && stack.length) {
      token.pair = stack.pop();
      const opener = tokens[token.pair];
      opener.end = tokens.length;
      resume = op === '}' && opener.op === '$' + '{';
      if (op === '}') token.block = [';',')','else','try','finally','do','{'].includes(tokens[token.pair - 1]?.op);
    }
    tokens.push(token);
  }
  return tokens;
}
const tick = String.fromCharCode(96);

const WEB = 'apps/vlive/web';
const PROMPT_TEMPLATE_FILES = new Set(['models/intent_prompts.mjs', 'runtime/voice_truth.mjs']);
function location(path) {
  const name = posix.normalize(path.replaceAll('\\', '/'));
  return name.startsWith(WEB + '/') ? name.slice(WEB.length + 1) : name;
}
function prompt(name) {
  const [models, folder, file, rest] = name.split('/');
  return PROMPT_TEMPLATE_FILES.has(name) || models === 'models' && folder === 'qwen_omni' && rest == null &&
    file?.endsWith('.mjs') && !['agree.mjs','calls.mjs'].includes(file);
}
const substring = new Set(['includes','startsWith','endsWith','indexOf','lastIndexOf']);
const domains = words('kind type tag tagname roles role attributes tokens codes keys code events methods ops supportedops fixes protocol token verdict');
const comparison = new Set(['<','<=','>','>=']);
function prose(s, receiver) {
  const raw = s.trim();
  if (currencies.has(raw) || ['http','https','ws','wss','ftp','mailto','data','about'].includes(raw.toLowerCase().split(':')[0])) return false;
  let end = raw.length;
  while (end && '?!:.,'.includes(raw[end-1])) end--;
  const value = raw.slice(0, end);
  if (value.length < 2 || ![...value].every(c => letter(c) || !c.trim() || c === "'")) return false;
  if ((receiver === ']' || domains.has(receiver?.toLowerCase())) && (allowed(value) || ['gamePlay','field','Key','Digit','Arrow'].includes(value))) return false;
  return [...value].some(letter);
}

export function scanSourceForWordlistsAndBypasses(sourceText, relPath = 'inline.mjs', options = {}) {
  const file = location(relPath), skip = prompt(file), kernel = file === 'tasks/job/action_kernel.mjs';
  const t = lex(sourceText), op = i => t[i]?.op, violations = [];
  const flag = (kind, line, detail) => violations.push({ kind, line, detail });
  const branch = (line, method) => flag('prose_substring_branch', line, 'Literal text used with ' + method);
  function collection(line, items, end) {
    const count = items.filter(word).length;
    if (!items.some(s => !allowed(s) && (word(s) || prose(s)))) return;
    if (count >= 5) flag('natural_language_word_collection', line, count + ' word-shaped string entries outside a protocol domain');
    else if (end && ['some','every','find','filter'].includes(op(end + 2))) {
      const arg = op(end + 4) === '(' ? op(end + 5) : op(end + 4);
      for (let j = end + 5; j < Math.min(end + 38, t[end+3]?.end); j++) {
        if (substring.has(op(j)) && op(j+1) === '(' && op(j+2) === arg) { branch(line, op(j)); break; }
      }
    }
  }
  function elements(i, end) {
    const values = [];
    for (let j = i+1; j < end; j++) {
      const last = t[j].end ?? j;
      if ((j === i+1 || op(j-1) === ',') && (last+1 === end || op(last+1) === ',')) {
        let k = j;
        while (op(k) === '(' && t[k].end === last - (k-j)) k++;
        if (k === last - (k-j) && t[k].kind === 'str') values.push(t[k].text);
      }
      j = last;
    }
    collection(t[i].line, values, end);
  }
  for (let i = 0; i < t.length; i++) {
    const { kind, line, at, text, end } = t[i], v = op(i);
    const bracket = op(i-1) === '[' && kind === 'str' && op(i+1) === ']';
    const key = kind === 'str' ? text : v, after = i + (bracket ? 2 : 1);
    const call = after + Number(op(after) === '?.');
    if (kind === 'regex' || key === 'Reg' + 'Exp' && (op(i-1) === 'new' || op(call) === '(')) {
      flag('regex_site', line, kind === 'regex' ? 'Pattern literal' : 'Pattern constructor');
    }
    if (!kernel && (key === 'approvedCommit' || key === '__confirmedCommit') &&
        ['=',':','||=','&&=','??='].includes(op(after)) && (op(after) !== ':' || i === Number(bracket) || ['{',','].includes(op(i-(bracket ? 2 : 1))))) {
      let j = after + 1;
      while (op(j) === '(') j++;
      if (op(j) === 'true' && !['===','!==','==','!=','&&'].includes(op(j+1)) || op(j) === '!' && op(j+1) === '0') {
        flag('approval_flag_minted_outside_kernel', line, key + ' written outside the action kernel');
      }
    }
    if (!kernel && kind === 'str' && ['approvedCommit','__confirmedCommit'].includes(key) && op(i-1) === ',' &&
        op(i+1) === ',' && (op(i+2) === 'true' && op(i-4) === 'set' ||
        op(i+2) === '{' && (op(i+3) ?? t[i+3]?.text) === 'value' && op(i+4) === ':' && op(i+5) === 'true' && op(i-4) === 'defineProperty')) {
      flag('approval_flag_minted_outside_kernel', line, key + ' written by reflection outside the action kernel');
    }
    if (skip) continue;
    if (at) flag('non_ascii_prose_literal_in_policy', at, 'Non-ASCII word content in a policy literal');
    if (v === '[' || v === '(' && (op(i-1) === 'Array' || op(i-1) === 'of' && op(i-3) === 'Array')) elements(i, end);
    if (kind === 'str' && op(i+2) === 'split' && op(i+3) === '(' && t[i+4]?.text) {
      collection(line, text.split(t[i+4].text));
    }
    if (substring.has(key) && op(call) === '(' && (bracket || ['.','?.'].includes(op(i-1)))) {
      let j = call + 1;
      while (op(j) === '(') j++;
      if (prose(t[j]?.text ?? '', op(i-2))) branch(line, key);
    }
    if (kind === 'num' && (comparison.has(op(i-1)) || comparison.has(op(i+1)))) {
      const n = Number(v.replaceAll('_', ''));
      const nearby = t.slice(Math.max(0,i-9),i+10), named = nearby.some(x =>
        ['charCodeAt','codePointAt','cp','codePoint','charCode'].includes(x.op));
      if (!Number.isInteger(n) || n < 192 || n > 0x10ffff) continue;
      const left = comparison.has(op(i-1)), and = left ? i+1 : i+3;
      const max = op(and) === '&&' && op(and+1) === op(left ? i-2 : i+2) && comparison.has(op(and+2)) ? Number(op(and+3)) : 0;
      if (!named && !(max > n && n > 255 && v.toLowerCase().startsWith('0x'))) continue;
      const interior = max > n && max <= 0x10ffff && [1,2,3,4,5,6,7].some(k =>
        foreign(String.fromCodePoint(n + (((max - n) * k) >> 3))));
      if (interior || foreign(String.fromCodePoint(n))) {
        flag('non_ascii_prose_literal_in_policy', line, 'Numeric Unicode script bound in a comparison');
      }
    }
  }
  return { file: relPath, ok: violations.length === 0, violations };
}

const self = 'tests/apps/zero_regex/v24_language_parity_and_chokepoint_audit';
export function auditDirectoryZeroWordlists(rootDir, options = {}) {
  const root = resolve(rootDir), production = join(root, WEB);
  if (!lstatSync(root).isDirectory()) throw new Error('Expected a directory root');
  let flat = false;
  for (const part of ['apps','apps/vlive',WEB]) {
    const entry = lstatSync(join(root, part), { throwIfNoEntry: false });
    if (!entry) { flat = true; break; }
    if (!entry.isDirectory()) throw new Error('Expected a directory in the web path');
  }
  const pending = [flat ? root : production], violations = [];
  let scannedFiles = 0;
  while (pending.length) {
    const path = pending.pop();
    const stat = lstatSync(path);
    if (stat.isSymbolicLink()) throw new Error('Refusing symlink in audit tree');
    if (stat.isDirectory()) {
      for (const name of readdirSync(path).sort().reverse()) {
        if (name.includes('\\')) throw new Error('Ambiguous source path');
        if (name !== '.git' && name !== 'node_modules') pending.push(join(path, name));
      }
      continue;
    }
    if (!path.endsWith('.js') && !path.endsWith('.mjs')) continue;
    if (!stat.isFile()) throw new Error('Expected a regular source file');
    const file = relative(root, path).replaceAll('\\','/');
    if (flat && ['tools/check_zero_wordlists.mjs', self + '.mjs', self + '.test.mjs'].includes(file)) continue;
    const result = scanSourceForWordlistsAndBypasses(readFileSync(path, 'utf8'), file, options);
    if (!prompt(location(file))) scannedFiles++;
    for (const v of result.violations) violations.push({ file, ...v });
  }
  return { rootDir, scannedFiles, violations, ok: violations.length === 0 };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const { scannedFiles, violations, ok } = auditDirectoryZeroWordlists(process.argv[2] ?? process.cwd());
    console.log(JSON.stringify({ scannedFiles, violationCount: violations.length, violations, ok }, null, 2));
    if (!ok) process.exitCode = 1;
  } catch (error) {
    console.log(JSON.stringify({ scannedFiles: 0, violationCount: 0, violations: [], ok: false, error: error.code ?? error.message }, null, 2));
    process.exitCode = 1;
  }
}
