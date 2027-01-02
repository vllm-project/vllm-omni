// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { computer } from './computer/task.mjs';
import { form } from './form/form.mjs';
const createMultiTabWebsite = (Cls, id, onEnd) => new Cls(id, onEnd);
import { job } from './job/task.mjs';
import { Website } from './job/website.mjs';
import * as practiceTask from './practice/task.mjs';
import { squares } from './squares/screen.mjs';

// What can be chosen under Task, by its value in `index.html`.
export const TASKS = { squares, form, computer, tab: practiceTask.tab, job };

// Connects a browser tab in the Chrome extension side panel to `globalThis.tabCall`.
export function attachTab(tabId, onEnd) {
  const website = createMultiTabWebsite(Website, tabId, onEnd);
  globalThis.tabCall = (method, arg, sig) => website[method](arg, sig);
}
