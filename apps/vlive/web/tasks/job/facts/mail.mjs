// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Structural mail-thread ownership & recipient verification: unopened entry detection, compose-recipient inspection,
// phonetic recipient disambiguation, and sender-vs-recipient thread checks (zero regexes, zero natural-language word lists).
import { asOutcomeIR } from '../../../models/contracts.mjs';
import { bare, normalizeTokens } from '../../../lib/text.mjs';
import { tell } from '../../../models/index.mjs';
import { alike } from '../spoken.mjs';
import { contentOf } from '../words.mjs';
import { letterOf, wholePage } from './index.mjs';

const beginsWith = (words, name) => `${bare(words)} `.startsWith(`${bare(name)} `);
const jobTextOf = (job) => (typeof job === 'string' ? job : String(job?.written ?? job?.typed ?? job?.asSaid ?? ''));
const isFieldKind = (kind = '') => String(kind).split(' ').at(-1) === 'field';

export function entriesOn(controls) {
  const visible = (controls ?? []).filter(({ out }) => !out || out === 'above' || out === 'below');
  const owners = new Set(visible.map(({ of }) => of));
  return visible.filter(({ n, name }) => n && name && owners.has(name));
}

function leadingEntity(entryName) {
  const s = String(entryName ?? '').trim();
  const space = s.indexOf(' ');
  return space > 0 ? s.slice(0, space) : s;
}

function matchedEntryAuthors(job, entryNames) {
  const refs = job && typeof job === 'object' ? (job.turnIntent?.references ?? job.references ?? []) : [];
  const refHints = refs.map((r) => String(r?.anchorLabel ?? r?.hint ?? '').trim()).filter(Boolean);
  if (refHints.length) return [...new Set(refHints)];
  const jobStr = jobTextOf(job);
  const jobBare = ` ${bare(jobStr)} `;
  const authors = [];
  for (const entryName of entryNames) {
    const lead = leadingEntity(entryName);
    if (!lead) continue;
    const hit = refHints.length
      ? refHints.some((h) => beginsWith(entryName, h) || bare(h) === bare(lead))
      : (jobStr.includes(lead) || (bare(lead).length >= 2 && jobBare.includes(` ${bare(lead)} `)));
    if (hit) authors.push(lead);
  }
  return [...new Set(authors)];
}

function structuredMailMode(job) {
  if (job && typeof job === 'object') {
    if (job.mailMode === 'none') return '';
    if (job.mailMode === 'reply' || job.mailMode === 'forward') return job.mailMode;
    const gk = String(job.turnIntent?.goal_kind ?? '');
    if (gk === 'reply') return 'reply';
    if (gk && gk !== 'forward') return '';
  }
  return 'forward';
}

export function closedEntry({ job, controls, ref = letterOf }) {
  const mode = structuredMailMode(job);
  if (!mode) return [];
  const things = wholePage(controls);
  if (things.some((c) => c.n && isFieldKind(c.kind) && !c.of)) return [];
  const entries = entriesOn(things);
  if (!entries.length) return [];
  const authors = matchedEntryAuthors(job, entries.map((e) => e.name));
  const matched = entries.filter(({ name }) => authors.some((author) => beginsWith(name, author)));
  if (matched.length !== 1) return [];
  const [entry] = matched;
  return [tell.isClosedEntry(mode, [entry.name, ref(entry)])];
}

function stepDidRefuse(step) {
  if (step?.held || step?.driverReceipt?.status === 'refused') return true;
  if (step?.outcome) return step.outcome.status === 'refused' || asOutcomeIR(step.outcome).code === 'REFUSED';
  return normalizeTokens(step?.result ?? '')[0] === 'refused' || normalizeTokens(step?.result ?? '')[0] === 'nothing';
}

function clickedIn(step) {
  if (!step || stepDidRefuse(step)) return '';
  const said = String(step.said ?? '');
  if (normalizeTokens(said)[0] !== 'click') return '';
  const q1 = said.indexOf(' "');
  if (q1 <= 5) return '';
  const q2 = said.indexOf('"', q1 + 2);
  return q2 > q1 + 2 ? said.slice(q1 + 2, q2) : '';
}

function typedPairIn(step) {
  if (!step || stepDidRefuse(step)) return null;
  const said = String(step.said ?? '');
  if (normalizeTokens(said)[0] !== 'type') return null;
  const q1 = said.indexOf('"');
  const q2 = q1 !== -1 ? said.indexOf('" ', q1 + 1) : -1;
  const q3 = q2 !== -1 ? said.indexOf('"', q2 + 2) : -1;
  const q4 = q3 !== -1 ? said.indexOf('"', q3 + 1) : -1;
  if (q1 === -1 || q2 === -1 || q3 === -1 || q4 === -1) return null;
  return { text: said.slice(q1 + 1, q2).trim(), into: said.slice(q3 + 1, q4) };
}

function isRecipientField(c) {
  if (!isFieldKind(c?.kind)) return false;
  if (c.kind === 'email field' || c.type === 'email' || c.autocomplete === 'email' || c.isRecipient === true) return true;
  if (c.kind !== 'text field' || c.of) return false;
  const label = String(c.name ?? '').trim();
  const val = String(c.value ?? c.now ?? '');
  return label.endsWith(':') || val.includes('@');
}

export function addressOf({ controls, past = [], press }) {
  if (!String(press ?? '').trim()) return null;
  const fields = wholePage(controls).filter((c) => isFieldKind(c.kind));
  const field = fields.find(isRecipientField);
  if (!field) return null;
  const typed = [];
  for (const step of past) {
    const pair = typedPairIn(step);
    const clicked = pair ? '' : clickedIn(step);
    if (pair && pair.into === field.name) typed.push(pair.text);
    else if (typed.length && clicked && !beginsWith(clicked, typed.at(-1))) typed.length = 0;
  }
  return { name: field.name, whom: contentOf(field) || [...new Set(typed.slice(typed.lastIndexOf('') + 1))].join(', ') };
}

export function spelledOtherwise({ controls, past, press, names }) {
  const { name, whom } = addressOf({ controls, past, press }) ?? {};
  if (!whom) return [];
  const others = (names ?? []).filter((one) => bare(one) !== bare(whom));
  return alike(whom, others).map(([heard, there]) => tell.soundsLike(name, heard, there));
}

export function wrongMail({ job, controls, past = [], entries, press }) {
  const field = addressOf({ controls, past, press });
  if (!field) return [];
  const { name, whom } = field;
  const mode = structuredMailMode(job);
  if (!whom) return mode === 'reply' ? [] : [tell.isStillEmpty(name)];
  const entryList = [...(entries ?? [])];
  const authors = matchedEntryAuthors(job, entryList);
  const whomIsOnlyMatchedSender =
    mode === 'forward' &&
    authors.length === 1 &&
    (bare(authors[0]) === bare(whom) || beginsWith(whom, authors[0])) &&
    entryList.some((e) => beginsWith(e, authors[0]));
  if (whomIsOnlyMatchedSender) return [tell.goesBack(name, whom)];
  const isMeant = (entry) => authors.some((author) => beginsWith(entry, author));
  const opened = past.map(clickedIn).findLast((one) => entries?.has?.(one));
  if (!opened || !authors.length || isMeant(opened)) return [];
  if (!entryList.some(isMeant) && !beginsWith(opened, whom)) return [];
  return [tell.isAnotherMail(opened, authors)];
}
