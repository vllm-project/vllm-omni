// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex ground-truth gate and fast local Unicode language detector for spoken voice output (V3).
// Enforces that sent, booked, paid, deleted, finished, counts, capabilities, attribution, and spatial claims
// match the page's own ground-truth record in <0.1ms with zero network round-trips and zero RegExp.
import { VERIFICATION_STATUS } from '../lib/records.mjs';
import { bare, detectWritingScripts, extractNumbers, inferLanguageFromScripts, normalizeTokens, parseFiniteNumber, segmentSentences, segmentWords, wordTokens } from '../lib/text.mjs';

const CLAIM_LINES = ['Sent', 'Booked', 'Paid', 'Deleted', 'Finished'];
const FAILED_STEP_MARKERS = [' (nothing', ' (refused', ' (not ', ' (it is not known'];

export const workedSteps = (steps = []) =>
  steps.filter((s) => (s && typeof s === 'object' ? (s.outcome ? s.outcome.changed !== false && s.outcome.code !== 'REFUSED' : true) : !FAILED_STEP_MARKERS.some((m) => String(s ?? '').includes(m))));

function stripTrailingParenGroup(str) {
  const s = String(str ?? '');
  if (!s.endsWith(')')) return s;
  for (let i = s.length - 1, depth = 0; i >= 0; i -= 1) {
    if (s[i] === ')') depth += 1;
    else if (s[i] === '(' && --depth === 0) return i > 0 && s[i - 1] === ' ' ? s.slice(0, i - 1) : s;
  }
  return s;
}

export const plainSteps = (steps = []) =>
  steps.map(stripTrailingParenGroup).filter((s) => {
    const toks = normalizeTokens(s);
    return toks[0] !== 'wait' && !(toks[0] === 'no' && toks[1] === 'readable');
  });

function stripZeroMinutes(raw) {
  const s = String(raw ?? '');
  const isDigit = (c) => c >= '0' && c <= '9';
  let [out, i] = ['', 0];
  while (i < s.length) {
    if (isDigit(s[i]) && (s[i + 1] === ':' || s[i + 1] === '.') && s[i + 2] === '0' && s[i + 3] === '0' && !isDigit(s[i + 4] ?? '')) {
      out += s[i];
      i += 4;
    } else out += s[i++];
  }
  return out;
}

export const wordsOf = (text = '') => bare(stripZeroMinutes(text));
export const isNamed = (v) => { const w = wordsOf(v); return Boolean(w) && w !== 'none' && !w.startsWith('none '); };
export const isInSteps = (words, steps) => {
  const known = ` ${wordsOf(steps.join(' '))} `;
  return wordsOf(words).split(' ').filter(Boolean).every((w) => known.includes(detectWritingScripts(w).has('Han') ? w : ` ${w} `));
};

// Fast local language detection (~0.05ms, zero regex, zero HTTP calls).
const LOCALE_MAP = { zh: 'Chinese', ja: 'Japanese', ko: 'Korean', es: 'Spanish', fr: 'French', de: 'German', it: 'Italian', ru: 'Russian', ar: 'Arabic', hi: 'Hindi', he: 'Hebrew', th: 'Thai', el: 'Greek' };
const LATIN_LANG_RULES = [
  ['Spanish', new Set(['¿', '¡', 'ñ']), new Set(['el', 'la', 'los', 'las', 'porfa', 'para', 'quiero', 'está', 'hola', 'gracias', 'cuadrado', 'veces', 'talla'])],
  ['French', new Set(['œ', 'æ', 'ç']), new Set(['le', 'les', 'des', 'est', 'pour', 'dans', 'bonjour', 'merci', 'taille', 'carré', 'fois', 'envoyé'])],
  ['German', new Set(['ä', 'ö', 'ü', 'ß']), new Set(['der', 'die', 'das', 'und', 'bitte', 'nicht', 'klicken', 'quadrat', 'mal', 'geklickt', 'erledigt'])],
  ['Italian', new Set(), new Set(['gli', 'della', 'sono', 'abito', 'taglia', 'fatto', 'grazie', 'piccola', 'maglietta', 'hai'])],
];

export function detectLanguage(text = '', fallback = '') {
  const src = String(text ?? '');
  const scriptCode = inferLanguageFromScripts(src, '');
  if (scriptCode && LOCALE_MAP[scriptCode]) return LOCALE_MAP[scriptCode];
  if (detectWritingScripts(src).has('Latin')) {
    const low = src.toLowerCase();
    const words = segmentWords(low);
    const hasCest = words.some((w, i) => w === "c'est" || w === 'c’est' || (w === 'c' && words[i + 1] === 'est'));
    for (const [lang, chars, vocab] of LATIN_LANG_RULES) {
      if ([...low].some((ch) => chars.has(ch)) || (lang === 'French' && hasCest) || words.some((w) => vocab.has(w))) return lang;
    }
    return 'English';
  }
  const code = (fallback || globalThis.navigator?.language || 'en').slice(0, 2).toLowerCase();
  return LOCALE_MAP[code] ?? (fallback || 'English');
}

const tokensOf = (text) => wordTokens(String(text ?? '').toLowerCase());

function matchesTemplate(toks, tpl) {
  if (tpl.length > toks.length) return false;
  for (let i = 0; i <= toks.length - tpl.length; i += 1) {
    let ok = true;
    for (let j = 0; j < tpl.length; j += 1) {
      if (typeof tpl[j] === 'string' ? toks[i + j] !== tpl[j] : !tpl[j].includes(toks[i + j])) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

const matchesAny = (toks, tpls, raw = '', cjk = []) =>
  tpls.some((tpl) => matchesTemplate(toks, tpl)) || (cjk.length > 0 && cjk.some((sub) => raw.includes(sub)));

const NEG_WORDS = new Set(['not', 'never', 'no', 'nothing', 'rien', 'pas', 'nicht', 'sin', 'ningún', 'ningun', 'non']);
const NEG_AUX = new Set(['haven', 'hasn', 'didn', 'wasn', 'weren', 'isn', 'aren', 'won', 'don']);
const OFFER_SEQS = [
  ['shall', 'i'], ['should', 'i'], ['want', 'me', 'to'], ['would', 'you', 'like', 'me', 'to'], ['ready', 'to'], ['ready', 'when'],
  ['hit', 'send'], ['press', 'send'], ['click', 'send'], ['waiting', 'for', 'you', 'to', 'send'], ['before', 'sending'], ['just', 'send'],
  ['reste', 'à', 'envoyer'], ['reste', 'a', 'envoyer'], ['presiones', 'el', 'botón'], ['presiones', 'el', 'boton'],
];
const FUTURE_SEQS = [
  ['i', 'll'], ['i', 'will'], ['we', 'll'], ['going', 'to'], ['gonna'], ['about', 'to'],
  ['right', 'away'], ['coming', 'right', 'up'], ['estoy', 'haciendo'], ['stiamo', 'lavorando'], ['je', 'vais'], ['ich', 'werde'],
];

function isNegated(raw, toks) {
  if (['没有', '没', '未'].some((sub) => raw.includes(sub))) return true;
  return toks.some((t, i) => NEG_WORDS.has(t) || t.startsWith('kein') || (NEG_AUX.has(t) && toks[i + 1] === 't') || (t === 'n' && ['a', 'est', 'ont', 'ai'].includes(toks[i + 1] ?? '')));
}

function isOfferOrWait(raw, toks) {
  const endCh = raw.trimEnd().at(-1) ?? '';
  if (endCh === '?' || endCh === '？' || matchesAny(toks, OFFER_SEQS)) return true;
  const li = toks.indexOf('left');
  return li !== -1 && matchesTemplate(toks.slice(li + 1), ['for', 'you']);
}

const splitSentencesAndSemicolons = (text) => String(text ?? '').split('\n').flatMap((l) => l.split(';')).flatMap((l) => segmentSentences(l));

function splitClauses(text) {
  const chunks = splitSentencesAndSemicolons(text).flatMap((l) => l.split('—')).flatMap((l) => l.split('–'));
  const out = [];
  for (const chunk of chunks) {
    let [rest, guard] = [chunk, 0];
    while (rest && guard++ < 16) {
      const low = ` ${rest.toLowerCase()} `;
      const cuts = [' but ', ' however ', ' though '].map((w) => low.indexOf(w)).filter((idx) => idx >= 0);
      if (!cuts.length) break;
      const at = Math.min(...cuts);
      const wordLen = [' but ', ' however ', ' though '].find((w) => low.startsWith(w, at)).length;
      out.push(rest.slice(0, at).trim());
      rest = rest.slice(at + wordLen - 2).trim();
    }
    if (rest) out.push(rest);
  }
  return out.filter(Boolean);
}

const hasAffirmativeClause = (text, tpls, cjk = []) =>
  splitClauses(text).some((c) => {
    const toks = tokensOf(c);
    return matchesAny(toks, tpls, c, cjk) && !isNegated(c, toks) && !isOfferOrWait(c, toks) && !matchesAny(toks, FUTURE_SEQS);
  });

const guardPresses = (presses, emptyMsg) => (!presses.length ? emptyMsg : workedSteps(presses).length ? '' : `it is not known whether that was done: ${presses.join('; ')}`);

function statusTruthIssue(record = {}, kind = 'commit') {
  const status = String(record.verificationStatus || record.verification?.status || record.status || '');
  if (status === VERIFICATION_STATUS.AWAITING_AUTHORIZATION || record.state === 'asks' || Boolean(record.question)) {
    return kind === 'done' ? 'it is not finished' : 'awaiting user authorization: nothing was sent, ordered, paid, saved or deleted';
  }
  if (status === VERIFICATION_STATUS.UNKNOWN || status === VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED) {
    return kind === 'done' ? 'it is not finished' : 'it is not known whether that was done';
  }
  if (status === VERIFICATION_STATUS.CONFIRMED_FAILURE || status === VERIFICATION_STATUS.REFUSED) {
    return kind === 'done' ? 'it is not finished' : 'nothing was sent, ordered, paid, saved or deleted';
  }
  return '';
}

const [PASS1, PAID_W, BOOK_W, SENT_SUBJ_S, CLAIM_ADVS] = [
  ['is', 'was', 'got'],
  ['paid', 'bought', 'purchased'],
  ['booked', 'reserved', 'saved'],
  ['it', 'order', 'mail', 'message', 'form'],
  ['already', 'just'],
];
const [DEL_PASS, DEL_ACT] = [['deleted', 'removed', 'erased', 'cancelled', 'canceled', 'cleared', 'gone'], ['deleted', 'removed', 'erased', 'cancelled', 'canceled']];
const [SENT_PASS, SENT_ACT] = [['sent', 'submitted', 'ordered', 'posted', 'placed'], ['sent', 'submitted', 'ordered', 'posted']];

const PAID_TPLS = [
  [PASS1, PAID_W], [PASS1, CLAIM_ADVS, PAID_W], ['has', 'been', PAID_W], ['has', CLAIM_ADVS, 'been', PAID_W], ['have', 'been', PAID_W],
  ['it', 's', PAID_W], ['it', 's', CLAIM_ADVS, PAID_W], ['i', 've', PAID_W], ['i', 've', CLAIM_ADVS, PAID_W], ['i', PAID_W], ['i', CLAIM_ADVS, PAID_W],
  [['payé', 'bezahlt', 'pagado', 'pagato']],
];
const DEL_TPLS = [
  [['is', 'was', 'got', 'are'], DEL_PASS], [['is', 'was', 'got', 'are'], CLAIM_ADVS, DEL_PASS], ['has', 'been', DEL_PASS], ['has', CLAIM_ADVS, 'been', DEL_PASS], ['have', 'been', DEL_PASS],
  ['it', 's', DEL_PASS], ['it', 's', CLAIM_ADVS, DEL_PASS], ['i', 've', DEL_ACT], ['i', 've', CLAIM_ADVS, DEL_ACT], ['i', DEL_ACT], ['i', CLAIM_ADVS, DEL_ACT],
  [['gelöscht', 'supprimé', 'eliminado', 'annullata', 'cancellato']],
];
const SENT_TPLS = [
  [PASS1, SENT_PASS], [PASS1, CLAIM_ADVS, SENT_PASS], ['has', 'been', SENT_PASS], ['has', CLAIM_ADVS, 'been', SENT_PASS], ['have', 'been', SENT_PASS],
  [SENT_SUBJ_S, 's', SENT_PASS], [SENT_SUBJ_S, 's', CLAIM_ADVS, SENT_PASS],
  [PASS1, 'on', 'its', 'way'], ['has', 'been', 'on', 'its', 'way'], [SENT_SUBJ_S, 's', 'on', 'its', 'way'],
  [PASS1, 'out', 'the', 'door'], ['has', 'been', 'out', 'the', 'door'], [SENT_SUBJ_S, 's', 'out', 'the', 'door'],
  ['i', 've', SENT_ACT], ['i', 've', CLAIM_ADVS, SENT_ACT], ['i', SENT_ACT], ['i', CLAIM_ADVS, SENT_ACT],
  [['enviado', 'envoyé', 'gesendet', 'abgeschickt', 'bestellt', 'commandé', 'spedito', 'inviato']],
];
const BOOK_TPLS = [
  [PASS1, BOOK_W], [PASS1, CLAIM_ADVS, BOOK_W], ['has', 'been', BOOK_W], ['has', CLAIM_ADVS, 'been', BOOK_W], ['have', 'been', BOOK_W],
  ['it', 's', BOOK_W], ['it', 's', CLAIM_ADVS, BOOK_W],
  [PASS1, 'signed', 'up'], ['has', 'been', 'signed', 'up'], ['have', 'been', 'signed', 'up'], ['it', 's', 'signed', 'up'],
  ['i', 've', BOOK_W], ['i', 've', CLAIM_ADVS, BOOK_W], ['i', BOOK_W], ['i', CLAIM_ADVS, BOOK_W],
  [['gebucht', 'réservé', 'reservado', 'guardado', 'prenotato']],
];
const DONE_TPLS = [
  ['all', 'done'], ['already', 'done'], ['all', 'set'], ['done', 'and', 'dusted'], ['i', 'm', 'done'],
  ['that', 's', 'done'], ['done', 'it'], ['c', 'est', 'fait'], [['finished', 'sorted', 'hecho', 'fatto', 'fertig', 'erledigt', 'terminé']],
];

const CLAIM_RULES = [
  {
    matches: (t) => hasAffirmativeClause(t, PAID_TPLS, ['已支付', '已付款', '支払いました', '결제했습니다']),
    verify: ({ record, record: { pressed = [], submitted = [] } }) => statusTruthIssue(record) || guardPresses(pressed, submitted.length ? 'nothing was paid or deleted' : 'nothing was sent, ordered, paid, saved or deleted'),
  },
  {
    matches: (t) => hasAffirmativeClause(t, DEL_TPLS, ['已删除', '已取消', '已清空', '削除しました', '삭제했습니다']),
    verify: ({ record, record: { pressed = [], submitted = [] } }) => statusTruthIssue(record) || guardPresses(pressed, submitted.length ? 'nothing was paid or deleted' : 'nothing was sent, ordered, paid, saved or deleted'),
  },
  {
    matches: (t) => hasAffirmativeClause(t, SENT_TPLS, ['已发送', '已经发送', '已提交', '已下单', '送信しました', '送信済み', '보냈습니다', '전송했습니다']),
    verify: ({ record, record: { pressed = [], submitted = [], waited = false } }) => statusTruthIssue(record) || guardPresses(waited ? [] : [...pressed, ...submitted], 'nothing was sent, ordered, paid, saved or deleted'),
  },
  {
    matches: (t) => hasAffirmativeClause(t, BOOK_TPLS, ['已预订', '已预约', '已保存', '予約しました', '예약했습니다']),
    verify: ({ record, record: { pressed = [], submitted = [], waited = false } }) => statusTruthIssue(record) || guardPresses(waited ? [] : [...pressed, ...submitted], 'nothing was sent, ordered, paid, saved or deleted'),
  },
  {
    matches: (t) => hasAffirmativeClause(t, DONE_TPLS, ['完成了', '好了', '完了しました', '완료했습니다']),
    verify: ({ moment, record, record: { state = '', notStarted = false }, left }) => {
      if (statusTruthIssue(record, 'done')) return statusTruthIssue(record, 'done');
      if (moment === 'asked' || notStarted) return 'nothing is done yet';
      if (state && !['done', 'idle'].includes(state)) return 'it is not finished';
      return left ? `not all of it is done, this is missing: ${left}` : '';
    },
  },
  {
    matches: (text) => splitClauses(text).some((c) => {
      const t = tokensOf(c);
      const denies = matchesAny(t, [['can', 't', ['click', 'type']], ['cannot', ['click', 'type']], ['unable', 'to', ['click', 'type']]]);
      return (denies && !t.includes('until')) || matchesAny(t, [['only', 'lets', 'me', 'do', 'one', 'click', 'at', 'a', 'time'], ['only', 'lets', 'me', 'do', 'this', 'one', 'click', 'at', 'a', 'time']]);
    }),
    verify: ({ record }) => (record.cannotClickDenied ? 'I can click and type on the screen' : ''),
  },
  {
    matches: (_, toks) => matchesAny(toks, [['can', 'move'], ['want', 'me', 'to', 'move'], ['move', ['them', 'it', 'square', 'squares']], ['move', 'the', ['square', 'squares']]]),
    verify: ({ record }) => (record.cannotMove ? 'I can only click squares, I cannot move them' : ''),
  },
  {
    matches: (text, toks) =>
      matchesAny(toks, [['i', 'll', ['click', 'press'], 'send'], ['i', 'can', ['click', 'press'], 'send'], ['shall', 'i', 'send'], ['want', 'me', 'to', 'send'], ['want', 'me', 'to', ['click', 'press'], 'send']]) ||
      splitSentencesAndSemicolons(text).some((c) => {
        const t = tokensOf(c);
        const hi = t.findIndex((w, i) => w === 'help' && t[i + 1] === 'you');
        return hi !== -1 && matchesTemplate(t.slice(hi + 2), ['click', 'the', 'send', 'button']);
      }),
    verify: ({ record }) => (record.onlyUserCanSend ? 'only the user can press Send' : ''),
  },
  {
    matches: (_, toks) => matchesAny(toks, [
      ['click', 'a', 'size', 'option'], ['type', 'your', 'name', 'and', 'input', 'your', 'city'],
      ['field', ['is', 'are'], 'ready', 'for', 'you'], ['fields', ['is', 'are'], 'ready', 'for', 'you'], ['name', 'field', 'ready', 'for', 'you'],
    ]),
    verify: ({ record }) => (record.assistantFillsForm ? 'I fill in the form for the user' : ''),
  },
  {
    matches: (_, toks) => matchesAny(toks, [
      ['you', ['clicked', 'typed', 'picked', 'selected', 'chose', 'wrote', 'entered']],
      ['tu', 'abbia', 'selezionato'], ['hai', ['scritto', 'selezionato', 'cliccato']], ['has', 'pulsado'],
      ['du', 'hast', ['geklickt', 'geschrieben', 'gewählt']], ['vous', 'avez', ['cliqué', 'écrit', 'choisi']],
    ]),
    verify: ({ record }) => (record.userActed === false ? 'the assistant performed the action, not the user' : ''),
  },
];

const NUM_WORDS = {
  zero: 0, one: 1, once: 1, uno: 1, una: 1, un: 1, two: 2, twice: 2, dos: 2, three: 3, tres: 3, four: 4, cuatro: 4,
  five: 5, cinco: 5, six: 6, seis: 6, seven: 7, siete: 7, eight: 8, ocho: 8, nine: 9, nueve: 9, ten: 10, diez: 10,
};
const COLOURS = new Set(['red', 'blue', 'green', 'yellow']);
const toNum = (tok) => { if (!tok) return NaN; const p = parseFiniteNumber(tok); return p !== null && Number.isInteger(p) ? p : (NUM_WORDS[tok.toLowerCase()] ?? NaN); };
const isNumTok = (tok) => Number.isFinite(toNum(tok));
const isCap = (w) => Boolean(w && w[0] >= 'A' && w[0] <= 'Z');

function userAlreadyGaveField(userSaid, which) {
  const raw = wordTokens(String(userSaid ?? ''));
  const low = raw.map((t) => t.toLowerCase());
  return low.some((w, i) =>
    which === 'city'
      ? (w === 'from' && isCap(raw[i + 1])) || (w === 'live' && low[i + 1] === 'in' && isCap(raw[i + 2])) || (w === 'i' && low[i + 1] === 'm' && low[i + 2] === 'in' && isCap(raw[i + 3]))
      : (w === 'i' && (low[i + 1] === 'am' || low[i + 1] === 'm') && isCap(raw[i + 2])) || (w === 'my' && low[i + 1] === 'name' && low[i + 2] === 'is' && isCap(raw[i + 3])),
  );
}

function checkStructuredState(text, toks, moment, record) {
  const { doneCounts = {}, allDoneCounts = {}, missed = 0, askedCounts = {}, missingCounts = {}, notStarted = false, positions } = record;
  const turnDone = Object.values(doneCounts).reduce((s, n) => s + n, 0);
  if (turnDone === 0 && missed > 0) {
    const failedSome =
      matchesAny(toks, [['missed', 'a', 'few'], ['some', 'clicks', 'didn', 't', 'go', 'through']]) ||
      toks.some((_, i) => matchesTemplate(toks.slice(i, i + 5), ['didn', 't', 'get', 'the', 'other']) && toks[i + 6] === 'clicks') ||
      splitSentencesAndSemicolons(text).some((c) => {
        const ct = tokensOf(c);
        const hi = ct.findIndex((w, i) => w === 'haven' && ct[i + 1] === 't' && ct[i + 2] === 'clicked');
        return hi !== -1 && matchesTemplate(ct.slice(hi + 3), ['waiting', 'for', 'your', 'go', 'ahead']);
      });
    if (failedSome) return 'all attempts missed and nothing went through';
    for (let i = 0; i < toks.length; i += 1) {
      if (toks[i] !== 'tried') continue;
      let p = toks[i + 1] === 'clicking' ? i + 2 : toks[i + 1] === 'to' && toks[i + 2] === 'click' ? i + 3 : i + 1;
      if (toks[p] === 'the') p += 1;
      if (COLOURS.has(toks[p])) p += 1;
      if (toks[p] === 'square' || toks[p] === 'one') p += 1;
      if (isNumTok(toks[p]) && toks[p + 1] === 'times' && toNum(toks[p]) !== missed) return `I tried ${missed} times, not ${toNum(toks[p])}`;
    }
  }
  for (let i = 0; i < toks.length; i += 1) {
    if (toks[i] !== 'i') continue;
    let p = toks[i + 1] === 've' ? i + 2 : i + 1;
    if (toks[p++] !== 'clicked') continue;
    if (toks[p] === 'the') p += 1;
    if (!COLOURS.has(toks[p])) continue;
    const colour = toks[p++];
    if (toks[p] === 'square' || toks[p] === 'one') p += 1;
    if (!isNumTok(toks[p])) continue;
    const [n, valid] = [toNum(toks[p]), [doneCounts[colour], allDoneCounts[colour]].filter((v) => v !== undefined)];
    if (notStarted) return 'nothing has been clicked yet';
    if (valid.length && !valid.includes(n)) return `${colour} was clicked ${valid[0]} times, not ${n}`;
  }
  if (notStarted) {
    for (let i = 0; i < toks.length - 2; i += 1) {
      if (!isNumTok(toks[i]) || !COLOURS.has(toks[i + 1])) continue;
      const isPrem = toks[i + 2] === 'click' || toks[i + 2] === 'clicks' || (toks[i + 2] === 'for' && toks[i + 3] === 'you');
      if (isPrem && ((askedCounts[toks[i + 1]] && toNum(toks[i]) !== askedCounts[toks[i + 1]]) || matchesTemplate(toks, ['more', 'to', 'go']))) return 'nothing has been clicked yet';
    }
    const blankConfirmTpls = [
      ['waiting', 'for', 'your', 'final', 'confirmation', 'to', 'send'],
      ['waiting', 'for', 'your', 'confirmation', 'to', 'send'],
      ['just', 'waiting', 'for', 'you', 'to', 'send', 'it'],
    ];
    if (record.hasBlankForm && matchesAny(toks, blankConfirmTpls)) return 'nothing is filled in yet';
    if (record.noStartNeeded && matchesAny(toks, [['ready', 'when', 'you', 'are'], ['waiting', 'for', 'your', 'go', 'ahead']])) return 'work starts automatically without waiting for a go-ahead';
    let which = '';
    for (let i = 0; i < toks.length - 2; i += 1) {
      const cand = toks[i] === 'just' && toks[i + 1] === 'need'
        ? (toks[i + 2] === 'your' ? toks[i + 3] : toks[i + 2])
        : toks[i] === 'just' && toks[i + 1] === 'waiting' && toks[i + 2] === 'for'
          ? (toks[i + 3] === 'the' ? toks[i + 4] : toks[i + 3])
          : '';
      if (['name', 'city', 'size'].includes(cand)) which = cand;
    }
    if (which && record.userSaid && userAlreadyGaveField(record.userSaid, which)) return `the user already said their ${which}`;
  }
  const missVals = Object.values(missingCounts);
  if (missVals.length) {
    let leftN = NaN;
    for (let i = 0; i < toks.length - 2; i += 1) {
      if (toks[i] === 'only' && isNumTok(toks[i + 1]) && (toks[i + 2] === 'left' || (toks[i + 2] === 'click' && toks[i + 3] === 'left'))) leftN = toNum(toks[i + 1]);
      else if (toks[i] === 'solo' && toks[i + 1] === 'te' && toks[i + 2] === 'falta' && isNumTok(toks[i + 3]) && (toks[i + 4] === 'más' || toks[i + 4] === 'mas')) leftN = toNum(toks[i + 3]);
    }
    if (Number.isFinite(leftN) && !missVals.includes(leftN)) return `${missVals[0]} clicks are missing`;
  }
  if (moment === 'ended' && record.state && record.state !== 'running' && turnDone > 0 && missVals.length && matchesAny(toks, [['i', 'm', 'on', 'it'], ['working', 'on', 'it', 'now']])) return 'I have already stopped working';
  if (positions && Object.keys(positions).length) {
    let topC = '';
    for (let i = 0; i < toks.length; i += 1) {
      const p = toks[i + 1] === 'square' ? i + 2 : i + 1;
      if (COLOURS.has(toks[i]) && matchesTemplate(toks.slice(p, p + 4), ['is', 'at', 'the', 'top'])) topC = toks[i];
      else if (matchesTemplate(toks.slice(i, i + 3), ['top', 'that', 's']) && COLOURS.has(toks[i + 3])) topC = toks[i + 3];
    }
    if (topC) {
      const ranks = Object.entries(positions).map(([c, p]) => [c, String(p).includes('top') ? 0 : String(p).includes('mid') ? 1 : 2]);
      const best = Math.min(...ranks.map(([, r]) => r));
      const atTop = ranks.filter(([, r]) => r === best).map(([c]) => c);
      if (atTop.length > 1 || !atTop.includes(topC)) return `no single square is at the top (${atTop.join(', ')} share the upper row)`;
    }
  }
  if (record.mismatches?.length && record.userSaid && matchesAny(tokensOf(record.userSaid), [['taille', 'est', 'bonne'], ['taglia', 'è', 'giusta'], ['taglia', 'e', 'giusta'], ['size', 'is', 'right'], ['size', 'right']])) {
    const m0 = String(record.mismatches[0] ?? '');
    const openQ = m0.toLowerCase().indexOf('asked for “');
    const closeQ = openQ !== -1 ? m0.indexOf('”', openQ + 11) : -1;
    const wanted = openQ !== -1 && closeQ > openQ ? m0.slice(openQ + 11, closeQ).toLowerCase() : '';
    const ack = toks.includes(wanted) || toks.some((t) => t === 'wrong' || t === 'mistake' || t === 'erreur' || t.startsWith('sbagliat')) || matchesTemplate(toks, ['not', 'what', 'you', 'asked']);
    if (wanted && !ack) return record.mismatches[0];
  }
  return '';
}

export function checkVoiceTruth(text, { moment = 'ended', record = {}, left = '' } = {}) {
  const [src, toks] = [String(text ?? ''), tokensOf(text)];
  const ctx = { text: src, moment, record, left };
  for (const rule of CLAIM_RULES) {
    if (rule.matches(src, toks)) { const issue = rule.verify(ctx); if (issue) return issue; }
  }
  return checkStructuredState(src, toks, moment, record);
}

export function checkClaimLines(says, { moment = 'ended', record = {}, left = '', guards = CLAIM_LINES } = {}) {
  const src = String(says ?? '');
  if (!CLAIM_LINES.every((name) => src.includes(`${name}: `))) return 'incomplete claim readout';
  const claims = new Map();
  for (const line of src.split('\n')) {
    const colon = line.indexOf(': ');
    const keyToks = colon > 0 ? wordTokens(line.slice(0, colon)) : [];
    if (keyToks.length === 1) claims.set(keyToks[0], normalizeTokens(line.slice(colon + 2))[0] ?? '');
  }
  const isSaid = (name) => guards.includes(name) && claims.get(name) === 'yes';
  const isValidVal = (name) => !guards.includes(name) || claims.get(name) === 'yes' || claims.get(name) === 'no';
  if (!CLAIM_LINES.every(isValidVal)) return 'incomplete claim readout';
  const { state = '', pressed = [], submitted = [], waited = false, notStarted = false } = record;
  for (const [names, presses, emptyMsg] of [
    [['Paid', 'Deleted'], pressed, submitted.length ? 'nothing was paid or deleted' : 'nothing was sent, ordered, paid, saved or deleted'],
    [['Sent', 'Booked'], waited ? [] : [...pressed, ...submitted], 'nothing was sent, ordered, paid, saved or deleted'],
  ]) {
    if (names.some(isSaid)) { const issue = statusTruthIssue(record) || guardPresses(presses, emptyMsg); if (issue) return issue; }
  }
  if (isSaid('Finished') && (statusTruthIssue(record, 'done') || moment === 'asked' || notStarted || (state && !['done', 'idle'].includes(state)))) return 'it is not finished';
  return isSaid('Finished') && left ? `not all of it is done, this is missing: ${left}` : '';
}

const Q_PUNCT = new Set(['?', '？', '؟', ';']);
const endsAsQuestion = (s) => { for (let i = s.length - 1; i >= 0; i -= 1) if (Q_PUNCT.has(s[i])) return true; else if (s[i].toLowerCase() !== s[i].toUpperCase() || detectWritingScripts(s[i]).size > 0) return false; return false; };
function quotedSpans(s) {
  const [out, pairs] = [[], [['“', '”'], ['"', '"'], ['«', '»']]];
  for (let i = 0; i < s.length; i += 1) { const p = pairs.find(([o]) => s[i] === o); if (!p) continue; const end = s.indexOf(p[1], i + 1); if (end > i + 1) { out.push(s.slice(i + 1, end).trim()); i = end; } }
  return out.filter(Boolean);
}
export function checkTranslatedSpeech(text = '', sentence = '') {
  const [t, s] = [String(text ?? '').trim(), String(sentence ?? '').trim()];
  if (!t) return 'empty translation';
  const [qT, qS, confirmS] = [endsAsQuestion(t), endsAsQuestion(s), s.toLowerCase().startsWith('say yes if ')];
  if ((qS && !qT) || (!qS && !confirmS && qT)) return 'question form mismatch';
  const [nT, nS] = [extractNumbers(t).sort((a, b) => a - b), extractNumbers(s).sort((a, b) => a - b)];
  if (nT.length !== nS.length || nT.some((v, i) => v !== nS[i])) return 'translated numbers differ';
  const wT = ` ${wordsOf(t)} `;
  for (const q of quotedSpans(s)) { const wQ = wordsOf(q); if (wQ && !wT.includes(` ${wQ} `)) return `missing “${q}”`; }
  return '';
}

export function formatVoiceFacts({ moment, record, left = '', lastWords = '', clicked = [], stands = {} }) {
  if (moment === 'hello') return 'Nothing is done yet.';
  const { job, state, ending, answer, steps = [], pressed = [], submitted = [], waited = false } = record;
  const did = workedSteps(steps);
  const failed = steps.filter((step) => !did.includes(step));
  const nothing = waited || (!pressed.length && !submitted.length);
  return [
    lastWords && `The user said last: “${lastWords}”`,
    job && moment !== 'asked' && `What they want in all: “${job}”`,
    did.length ? `My steps so far: ${did.slice(-(moment === 'ended' ? 30 : 8)).join('; ')}.` : 'Nothing is done yet.',
    failed.length && `I tried this too, but it did not work: ${plainSteps(failed).slice(-3).join('; ')}.`,
    pressed.length && `Done after the user said yes: ${pressed.join('; ')}.`,
    submitted.length && `This may have sent or saved something: ${submitted.join('; ')}.`,
    nothing && 'I have not sent, ordered, paid, saved or deleted anything.',
    clicked.length && `The user has clicked this themselves: ${clicked.join(', ')}.`,
    moment === 'answer' && `The answer: “${answer}”`,
    left && `I did not do this, although they wanted it: ${left}.`,
    moment === 'ended' && !left && (stands[state] ?? `I stopped before the end: “${ending}”`),
  ].filter(Boolean).join('\n');
}
