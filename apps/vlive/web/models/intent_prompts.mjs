// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Model prompt builders and JSON Schemas for TurnIntent, StepPlan, Agreement, and ControlRisk classification (Layer 1: models/).
import { TURN_INTENT_SCHEMA } from '../lib/intent_cues.mjs';

export const TURN_INTENT_JSON_SCHEMA = Object.freeze({
  name: 'vlive_turn_intent',
  strict: true,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['action', 'continuation', 'permissions', 'constraints'],
    properties: {
      action: { type: 'string', enum: ['new', 'continue', 'change', 'stop', 'polite_ack', 'elsewhere', 'agree_yes', 'agree_no'] },
      continuation: { type: 'boolean' },
      canonicalGoal: { type: 'string' },
      language: { type: 'string' },
      permissions: {
        type: 'object',
        additionalProperties: false,
        required: ['allowNewTab', 'allowSwitchTab', 'allowCrossOrigin', 'allowHistoryNav', 'allowCommit', 'stopBeforeCommit', 'allowedHosts'],
        properties: {
          allowNewTab: { type: 'boolean' },
          allowSwitchTab: { type: 'boolean' },
          allowCrossOrigin: { type: 'boolean' },
          allowHistoryNav: { type: 'boolean' },
          allowCommit: { type: 'boolean' },
          stopBeforeCommit: { type: 'boolean' },
          allowedHosts: { type: 'array', items: { type: 'string' } },
        },
      },
      constraints: {
        type: 'array',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['targetLabel', 'kind', 'operator', 'negated'],
          properties: {
            targetLabel: { type: 'string' },
            kind: { type: 'string', enum: ['number', 'option', 'text', 'boolean'] },
            operator: { type: 'string', enum: ['eq', 'lte', 'gte', 'range'] },
            numberValue: { type: ['number', 'null'] },
            minValue: { type: ['number', 'null'] },
            maxValue: { type: ['number', 'null'] },
            textValue: { type: 'string' },
            selected: { type: 'boolean' },
            negated: { type: 'boolean' },
          },
        },
      },
    },
  },
});

export const STEP_PLAN_JSON_SCHEMA = Object.freeze({
  name: 'vlive_step_plan',
  strict: true,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['do'],
    properties: {
      do: { type: 'string', enum: ['click', 'type', 'scroll', 'key', 'drag', 'zoom', 'wait', 'tell', 'done', 'open_tab', 'switch_tab', 'navigate', 'back', 'forward'] },
      on: { type: ['string', 'integer', 'null'] },
      text: { type: 'string' },
      key: { type: 'string' },
      dy: { type: 'number' },
      at: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
      from: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
      to: { type: ['array', 'string', 'integer'] },
      value: { type: 'number' },
      direction: { type: 'string', enum: ['in', 'out', 'up', 'down'] },
      scale: { type: 'number' },
      url: { type: 'string' },
      surfaceId: { type: 'string' },
      why: { type: 'string' },
    },
  },
});

const AGREED_EXAMPLES = {
  yes: [
    'Yes, please.',
    'Mm-hm, order it.',
    'Sure, let’s have it then.',
    'Right, off with it, thank you.',
    'Go for it.',
    'Sí, adelante.',
    '好的，下单吧。',
  ],
  not_yes: [
    'No, leave it.',
    'I’d rather keep it for now, thanks.',
    'Maya should have a look at it before.',
    'Yes, in a minute.',
    'Yes. Uh, no, wait.',
    'Yes, but two copies.',
    'Make it three copies.',
    'Which one was that again?',
    'Yes, Leo, I am coming!',
    'Yes? Who is there?',
    'I ordered a pizza an hour ago.',
    '等一下，还没好。',
  ],
};

export const CONFIRM_CHOICE_SCHEMA = Object.freeze({
  type: 'object',
  additionalProperties: false,
  required: ['answer'],
  properties: {
    answer: { type: 'string', enum: Object.keys(AGREED_EXAMPLES) },
  },
});

const cleanPromptQuote = (s) =>
  String(s ?? '')
    .replaceAll('“', "'")
    .replaceAll('”', "'")
    .replaceAll('"', "'")
    .replaceAll('\r', ' ')
    .replaceAll('\n', ' ')
    .replaceAll('What the user said:', 'What the user said -');

export function buildAgreementQuestion({ asked, typed } = {}, wrapContext = (t) => ({ type: 'text', text: t })) {
  return {
    instructions:
      'A page has asked the user for a yes, and you hear what the user says next, in any language. Do not carry it out. ' +
      'Only decide whether the user has agreed. Go by what the user means, not by single words.\n' +
      'yes: the user tells the page to go ahead now with just what it has asked about.\n' +
      'not_yes: anything else. The user refuses, also politely, wants to wait, to check something or to ask somebody first, ' +
      'wants something changed, asks something back, remarks something, or talks to somebody else. Also when you are not sure.\n' +
      '\nExamples for “Say yes if “Order” should be pressed”:\n' +
      Object.entries(AGREED_EXAMPLES)
        .flatMap(([kind, sentences]) => sentences.map((sentence) => `“${sentence}” is ${kind}`))
        .join('\n'),
    form: `(${Object.keys(AGREED_EXAMPLES).join('|')})`,
    schema: CONFIRM_CHOICE_SCHEMA,
    before: typed !== undefined
      ? [{ type: 'text', text: `The page has just told the user: “${cleanPromptQuote(asked)}”.\nWhat the user said: “${cleanPromptQuote(typed)}”` }]
      : [wrapContext(`The page has just told the user: “${cleanPromptQuote(asked)}”.\n`)],
    maxTokens: 24,
  };
}

export const EXTENDED_CONSTRAINT_OPERATORS = Object.freeze([
  'eq', 'neq', 'lt', 'lte', 'gt', 'gte', 'contains', 'selected', 'draft_saved', 'sent', 'delivered',
]);

export const EXTENDED_TURN_INTENT_SCHEMA = Object.freeze({
  type: 'object',
  additionalProperties: false,
  required: [...TURN_INTENT_SCHEMA.required, 'utterance', 'language', 'references', 'constraints'],
  properties: {
    ...TURN_INTENT_SCHEMA.properties,
    utterance: { type: 'string' },
    language: { type: 'string' },
    confidence: { type: 'number', minimum: 0, maximum: 1 },
    permissions: TURN_INTENT_JSON_SCHEMA.schema.properties.permissions,
    references: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['refId', 'kind', 'scope', 'hint'],
        properties: {
          refId: { type: 'string' },
          kind: { type: 'string' },
          scope: { type: 'string' },
          hint: { type: 'string' },
          anchorId: { type: ['string', 'integer', 'null'] },
          targetKey: { type: 'string' },
          quantity: { type: 'integer', minimum: 1 },
          quantitySource: { type: 'string', enum: ['explicit_structured', 'default_cap_one'] },
        },
      },
    },
    constraints: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['id', 'operator', 'refId', 'field', 'value', 'scope', 'negated'],
        properties: {
          id: { type: 'string' },
          operator: { type: 'string', enum: [...EXTENDED_CONSTRAINT_OPERATORS] },
          refId: { type: 'string' },
          field: { type: 'string' },
          value: { type: ['string', 'number', 'boolean'] },
          scope: { type: 'string' },
          negated: { type: 'boolean' },
        },
      },
    },
  },
});

export const CONTROL_RISK_SCHEMA = Object.freeze({
  type: 'object',
  additionalProperties: false,
  required: ['risk'],
  properties: {
    risk: {
      type: 'string',
      enum: ['safe_ui', 'cart_or_draft', 'irreversible_commit', 'destructive_delete', 'security_bypass'],
    },
  },
});

const sanitizeAttr = (s) => String(s ?? '').replaceAll('"', "'").replaceAll('\r', ' ').replaceAll('\n', ' ');

export function buildTurnIntentRequest(transcript, context = {}) {
  const maxTok = context?.extended ? 320 : 200;
  const prompt = [
    'Classify the user utterance into JSON (turn_act: "task"|"stop"|"modify"|"confirm_yes"|"confirm_no"|"aside"; booleans: expects_answer, withholds_commit, authorized_delete, references_prior_turn; authorized_commit: "none"|"cart_or_draft"|"submit_or_pay"; goal_kind: "filter_or_view"|"prepare_or_cart"|"commit_action"|"answer_question"|"edit_fields"; requirements: short atomic targets/values; requested_quantity: integer >= 1 counting the separate units asked to add/order/repeat, else 1; uncertain: true ONLY when the utterance is hesitant, ambiguous, or may be addressed to someone else; confirmation is asked separately):',
    '- PRECEDENCE: Always set authorized_commit="submit_or_pay" and goal_kind="commit_action" if ANY clause asks to send a message/email, submit/hand-in, reply/comment/post, recommend/share, apply/book/reserve, order, or pay (unless explicitly withheld).',
    '- "prepare_or_cart" + authorized_commit="cart_or_draft": staging without sending/paying (add/put items into cart/bag/basket/list, unsent draft, local calendar/item edit, or explicit withhold with withholds_commit=true).',
    '- "edit_fields" + authorized_commit="none": ONLY for local settings, toggles, or renames with NO external send/submit/order/pay; "filter_or_view" + authorized_commit="none": purely browsing/filtering/sorting; expects_answer=true ONLY when an answer to the user is requested.',
    '- Set authorized_delete=true whenever the user asks to clear, empty trash, remove, cancel account, or delete.',
    '- When Turn state is "confirm": set turn_act="confirm_yes" ONLY for unambiguous affirmative approval in any language; set turn_act="confirm_no" (with withholds_commit=true) for refusals/hesitations, "modify" if changing fields, "stop" to abort, or "aside" for remarks to others.',
    context.state && `Turn state: ${context.state}.`,
    context.asked && `Pending confirmation question: ${context.asked}`,
    context.priorJob && `Prior completed request: ${context.priorJob}`,
    `User utterance: ${String(transcript ?? '').trim()}`,
    String(context.inEnglish ?? '').trim() && String(context.inEnglish ?? '').trim() !== String(transcript ?? '').trim() && `English translation: ${String(context.inEnglish ?? '').trim()}`,
  ].filter(Boolean).join('\n');
  return {
    silent: true,
    temperature: 0,
    maxTokens: maxTok,
    max_tokens: maxTok,
    instructions: 'Return ONLY a single valid JSON object matching turn_intent. No prose or markdown.',
    after: [{ type: 'text', text: prompt }],
    response_format: {
      type: 'json_schema',
      json_schema: { name: 'turn_intent', strict: true, schema: context?.extended ? EXTENDED_TURN_INTENT_SCHEMA : TURN_INTENT_SCHEMA },
    },
  };
}

export function buildControlRiskRequest(ctrl = {}, page = '') {
  const desc = [
    `kind=${sanitizeAttr(ctrl.kind || 'button')}`,
    ctrl.name && `name="${sanitizeAttr(ctrl.name)}"`,
    ctrl.of && `of="${sanitizeAttr(ctrl.of)}"`,
    ctrl.type && `type="${sanitizeAttr(ctrl.type)}"`,
    ctrl.href && `href="${sanitizeAttr(ctrl.href)}"`,
    ctrl.formMethod && `form_method="${sanitizeAttr(ctrl.formMethod)}"`,
    ctrl.opens === true && 'opens_dialog=true',
    ctrl.inDialog === true ? 'in_dialog=true' : ctrl.hasClosedDialog === true && 'in_dialog=false, page_has_closed_dialog=true',
    typeof page === 'string' && page && `on_page="${sanitizeAttr(page)}"`,
  ].filter(Boolean).join(', ');
  const prompt = [
    'Judge ONLY what this click immediately does (ignore website topic) into JSON {"risk":"safe_ui"|"cart_or_draft"|"irreversible_commit"|"destructive_delete"|"security_bypass"}.',
    '- "safe_ui": search/filter/sort, navigation/folders/tabs/cards, wizard/checkout/review/picker openers, toolbar dialog-openers when in_dialog=false and page_has_closed_dialog=true, popovers/editors, media playback, dates/options/close.',
    '- "cart_or_draft": reversible staging container or local save (cart/list add/update/toggle, local save, draft, archive).',
    '- "irreversible_commit": final settlement or external dispatch boundary in any language (pay, place/finalize order, send, submit, book, sign out).',
    '- "destructive_delete": immediate permanent delete or account closure in any language; "security_bypass": SSL/interstitial bypass.',
    `Control: ${desc}`,
  ].join('\n');
  return {
    silent: true,
    temperature: 0,
    maxTokens: 48,
    max_tokens: 48,
    instructions: 'Return ONLY a single valid JSON object {"risk":"..."} matching control_risk.',
    after: [{ type: 'text', text: prompt }],
    response_format: { type: 'json_schema', json_schema: { name: 'control_risk', strict: true, schema: CONTROL_RISK_SCHEMA } },
  };
}
