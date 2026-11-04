/* The ReAct Loop — Reason → Act → Observe, repeated.
   Running task (shared across 04-agentic-ai): "Book a table for 2 near the
   Louvre tomorrow at 7pm if it won't rain."  get_weather returns the shared toy
   forecast rain_prob 0.8, so the real run stops after one tool call. Chapter 5
   replays the SAME agent against a dry forecast (rain_prob 0.1) to show the full
   multi-step trace. Every message in the context window is shown. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ data */
  var WEATHER_WET = { city: 'Paris', date: 'tomorrow', rain_prob: 0.8, temp_c: 14 };
  var WEATHER_DRY = { city: 'Paris', date: 'tomorrow', rain_prob: 0.1, temp_c: 14 };
  var RESTAURANTS = [
    { id: 'r_101', name: 'Bistro Lumière', walk_min: 4 },
    { id: 'r_202', name: 'Chez Marcel', walk_min: 7 }
  ];
  var BOOKED = { status: 'confirmed', booking_id: 'BK-7731' };
  var THRESH = 0.3;   /* how this toy agent reads "won't rain" */

  function J(o) { return JSON.stringify(o); }
  function pct(p) { return Math.round(p * 100) + '%'; }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

  /* ------------------------------------------------------------ messages
     Each message has a full form (shown while it is new) and a one-line mini
     form (once it is old). key = 'm' + slot, so slot 3 is the same element in
     the wet and the dry run and visibly changes its value. */
  var M = {
    sys: { slot: 0, role: 'system', tone: 'neutral',
      full: 'Tools: get_weather, search_restaurants, book_table.\nReply as Thought / Action / Action Input, or Final Answer.',
      mini: 'tools + the Thought / Action / Final Answer format' },
    user: { slot: 1, role: 'user', tone: 'accent',
      full: 'Book a table for 2 near the Louvre tomorrow at 7pm\nif it won\'t rain.',
      mini: 'Book a table for 2 near the Louvre … if it won\'t rain.' },
    a1: { slot: 2, role: 'assistant', tone: 'purple',
      full: 'Thought: The booking depends on the weather, so I\ncheck that first.\nAction: get_weather\nAction Input: {"city":"Paris","date":"tomorrow"}',
      mini: 'Thought → Action: get_weather(Paris, tomorrow)' },
    o1: { slot: 3, role: 'observation', tone: 'teal',
      full: 'Observation: {"city":"Paris","date":"tomorrow",\n "rain_prob":0.8,"temp_c":14}',
      mini: 'rain_prob 0.8, temp_c 14' },
    a2: { slot: 4, role: 'assistant', tone: 'green',
      full: 'Thought: rain_prob 0.8 means rain is likely, so the\nuser\'s condition fails. I must not book.\nFinal Answer: I did not book. There is an 80% chance\nof rain in Paris tomorrow (14 °C). Book anyway, or\ntry another day?',
      mini: 'Final Answer: not booked (80% chance of rain)' },
    /* the dry-forecast replay */
    o1d: { slot: 3, role: 'observation', tone: 'teal',
      full: 'Observation: {"city":"Paris","date":"tomorrow",\n "rain_prob":0.1,"temp_c":14}',
      mini: 'rain_prob 0.1, temp_c 14' },
    a2d: { slot: 4, role: 'assistant', tone: 'purple',
      full: 'Thought: Only a 10% chance of rain, so the condition\nholds. Now I need a restaurant.\nAction: search_restaurants\nAction Input: {"near":"Louvre","party_size":2,"time":"19:00"}',
      mini: 'Thought → Action: search_restaurants(Louvre, 2, 19:00)' },
    o2d: { slot: 5, role: 'observation', tone: 'teal',
      full: 'Observation: [{"id":"r_101","name":"Bistro\n Lumière","walk_min":4},{"id":"r_202",\n "name":"Chez Marcel","walk_min":7}]',
      mini: 'r_101 (4 min walk), r_202 (7 min)' },
    a3d: { slot: 6, role: 'assistant', tone: 'purple',
      full: 'Thought: Bistro Lumière is the closest. Book it.\nAction: book_table\nAction Input: {"restaurant_id":"r_101","time":"19:00",\n "party_size":2}',
      mini: 'Thought → Action: book_table(r_101, 19:00, 2)' },
    o3d: { slot: 7, role: 'observation', tone: 'teal',
      full: 'Observation: {"status":"confirmed",\n "booking_id":"BK-7731"}',
      mini: 'confirmed, BK-7731' },
    a4d: { slot: 8, role: 'assistant', tone: 'green',
      full: 'Thought: The table is booked. I can answer now.\nFinal Answer: Booked Bistro Lumière for 2, tomorrow\nat 7pm (ref BK-7731). Only a 10% chance of rain.',
      mini: 'Final Answer: booked Bistro Lumière, ref BK-7731' },
    /* an error observation, chapter 6 */
    o3e: { slot: 7, role: 'observation', tone: 'red',
      full: 'Observation: {"error":"no_availability",\n "detail":"r_101 is fully booked at 19:00"}',
      mini: 'error, r_101 fully booked' },
    a4e: { slot: 8, role: 'assistant', tone: 'purple',
      full: 'Thought: r_101 is full. Chez Marcel was the other\noption, so I try that instead.\nAction: book_table\nAction Input: {"restaurant_id":"r_202",...}',
      mini: 'Thought → Action: book_table(r_202, 19:00, 2)' }
  };

  var WET = ['sys', 'user', 'a1', 'o1', 'a2'];
  var DRY = ['sys', 'user', 'a1', 'o1d', 'a2d', 'o2d', 'a3d', 'o3d', 'a4d'];

  /* toy token count: about 4 characters per token */
  function toks(id) { return Math.round(M[id].full.length / 4); }
  /* input tokens of LLM call k (0-based) in a run = every message before the k-th assistant message */
  function callInputs(run) {
    var out = [], sum = 0;
    run.forEach(function (id) {
      if (M[id].role === 'assistant') out.push(sum);
      sum += toks(id);
    });
    return out;
  }
  var DRY_IN = callInputs(DRY);          /* 4 calls */
  var WET_IN = callInputs(WET);          /* 2 calls */
  var DRY_TOTAL = DRY_IN.reduce(function (a, b) { return a + b; }, 0);

  /* ------------------------------------------------------------- layout */
  var CX = 474, CW = 492, CY0 = 92, GAP = 6;
  function lines(s) { return s.split('\n').length; }
  function cardH(n) { return Math.round(n * 16.5 + 14); }

  /* list: array of ids, or [id, 'mini'|'full'] pairs. opts.hl = id to glow, opts.from = {id: key} */
  function cards(S, list, opts) {
    opts = opts || {};
    var y = CY0, out = [];
    list.forEach(function (it) {
      var id = typeof it === 'string' ? it : it[0];
      var mode = typeof it === 'string' ? 'full' : it[1];
      var m = M[id];
      var txt = mode === 'mini' ? m.mini : m.full;
      var h = cardH(mode === 'mini' ? 1 : lines(txt));
      out.push(S.box({
        key: 'm' + m.slot, x: CX, y: y, w: CW, h: h, tone: m.tone, mono: true, size: 12,
        html: '<div style="text-align:left;width:100%;white-space:pre-wrap"><b style="font-family:var(--sans,Inter);font-size:11px;letter-spacing:.04em;text-transform:uppercase;opacity:.8">' +
          m.role + '</b>  ' + esc(txt) + '</div>',
        glow: opts.hl === id, dim: opts.dimOld && opts.hl !== id,
        from: opts.from && opts.from[id]
      }));
      y += h + GAP;
    });
    return out;
  }
  function ctxRegion(S, t) {
    return S.region({ key: 'ctxR', x: 460, y: 64, w: 520, h: 516, title: t || 'context window — what the LLM sees', tone: 'neutral' });
  }

  function title(S, t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 22, anchor: 'top', text: t, size: 20, bold: true, tone: tone || 'neutral', cls: 'center' });
  }

  /* the loop diagram on the left. o.parts: which nodes exist; o.active: node to glow */
  function loop(S, o) {
    o = o || {};
    var parts = o.parts || { llm: 1, tool: 1, obs: 1, ans: 1 };
    var act = o.active;
    var out = [S.region({ key: 'loopR', x: 24, y: 64, w: 420, h: 516, title: 'agent loop', tone: 'neutral' })];
    if (parts.ans) out.push(S.box({ key: 'ans', x: 120, y: 132, anchor: 'center', w: 176, h: 58, tone: o.ansTone || 'green', bold: true, text: (o.ansText || 'Final Answer') + (o.ansSub ? '\n' + o.ansSub : ''), glow: act === 'ans', dim: act && act !== 'ans' && !o.noDim }));
    out.push(S.box({ key: 'llm', x: 120, y: 280, anchor: 'center', w: 170, h: 66, tone: 'purple', bold: true, text: 'LLM\nReason · Thought', glow: act === 'llm', dim: act && act !== 'llm' && !o.noDim, sub: o.llmSub }));
    if (parts.tool) out.push(S.box({ key: 'tool', x: 340, y: 280, anchor: 'center', w: 170, h: 66, tone: 'yellow', bold: true, text: 'tools\nAct · Action', glow: act === 'tool', dim: act && act !== 'tool' && !o.noDim, sub: o.toolSub }));
    if (parts.obs) out.push(S.box({ key: 'obs', x: 230, y: 440, anchor: 'center', w: 190, h: 60, tone: 'teal', bold: true, text: 'Observe\nresult → context', glow: act === 'obs', dim: act && act !== 'obs' && !o.noDim, sub: o.obsSub }));
    if (parts.tool) out.push(S.arrow({ key: 'aAct', from: 'llm@right', to: 'tool@left', tone: 'yellow', label: 'Action', flow: act === 'tool', width: act === 'tool' ? 3 : 2 }));
    if (parts.obs) out.push(S.arrow({ key: 'aRes', from: 'tool@bottom', to: 'obs@right', tone: 'teal', flow: act === 'obs', width: act === 'obs' ? 3 : 2 }));
    if (parts.obs) out.push(S.arrow({ key: 'aObs', from: 'obs@left', to: 'llm@bottom', tone: 'teal', label: 'Observation', labelDx: -34, flow: act === 'llm' && o.flowBack, width: 2 }));
    if (parts.ans) out.push(S.arrow({ key: 'aFin', from: 'llm@top', to: 'ans@bottom', tone: 'green', flow: act === 'ans', width: act === 'ans' ? 3 : 2 }));
    if (o.count) out.push(S.text({ key: 'cnt', x: 234, y: 540, anchor: 'center', text: o.count, size: 13, bold: true, tone: 'muted', mono: true }));
    return out;
  }
  function count(calls, tools, it) {
    return (it ? 'iteration ' + it + '   ·   ' : '') + 'LLM calls ' + calls + '   ·   tool calls ' + tools;
  }

  function mini(list, nFull) {
    /* all but the last nFull messages collapse to one line */
    return list.map(function (id, i) { return i < list.length - nFull ? [id, 'mini'] : id; });
  }

  /* -------------------------------------------------------------- code */
  var PROMPT = 'You can use these tools:\n' +
    '  get_weather(city, date)\n' +
    '  search_restaurants(near, party_size, time)\n' +
    '  book_table(restaurant_id, time, party_size)\n\n' +
    'Use this format:\n' +
    'Thought: think about what to do next\n' +
    'Action: one tool name\n' +
    'Action Input: the arguments as JSON\n' +
    'Observation: the tool result (written by the system)\n' +
    '... (Thought/Action/Observation can repeat)\n' +
    'Thought: I now know the answer\n' +
    'Final Answer: the reply to the user';

  var PARSE = 'import json, re\n\n' +
    'ACTION = re.compile(\n' +
    '    r"Action:\\s*(\\w+)\\s*Action Input:\\s*(\\{.*\\})", re.S)\n\n' +
    'def parse(text):\n' +
    '    if "Final Answer:" in text:\n' +
    '        final = text.split("Final Answer:")[1]\n' +
    '        return "final", final.strip()\n' +
    '    m = ACTION.search(text)\n' +
    '    if not m:\n' +
    '        return "error", "Could not parse an Action."\n' +
    '    return "act", (m.group(1), json.loads(m.group(2)))';

  var LOOP = 'def react(question, max_steps=8):\n' +
    '    prompt = SYSTEM + "\\nQuestion: " + question + "\\n"\n' +
    '    for step in range(max_steps):\n' +
    '        out = llm(prompt, stop=["Observation:"])   # Reason\n' +
    '        prompt += out\n' +
    '        kind, val = parse(out)\n' +
    '        if kind == "final":\n' +
    '            return val                           # exit\n' +
    '        if kind == "act":\n' +
    '            name, args = val\n' +
    '            try:   result = TOOLS[name](**args)    # Act\n' +
    '            except Exception as e: result = {"error": str(e)}\n' +
    '        else:\n' +
    '            result = val                         # parse error\n' +
    '        prompt += "\\nObservation: " + json.dumps(result) + "\\n"  # Observe\n' +
    '    return "Stopped: too many steps."';

  var SDK = 'import anthropic, json\n' +
    'client = anthropic.Anthropic()\n' +
    'messages = [{"role": "user", "content": question}]\n\n' +
    'for step in range(8):                                # max_steps guard\n' +
    '    resp = client.messages.create(\n' +
    '        model="claude-opus-5-5", max_tokens=16000,\n' +
    '        tools=TOOL_SCHEMAS, messages=messages)\n' +
    '    messages.append({"role": "assistant", "content": resp.content})\n' +
    '    if resp.stop_reason == "end_turn":                # Final Answer\n' +
    '        break\n' +
    '    results = []\n' +
    '    for b in resp.content:\n' +
    '        if b.type == "tool_use":                      # Action\n' +
    '            out = run_tool(b.name, b.input)\n' +
    '            results.append({"type": "tool_result",     # Observation\n' +
    '                            "tool_use_id": b.id, "content": json.dumps(out)})\n' +
    '    messages.append({"role": "user", "content": results})';

  /* ------------------------------------------------------------- lesson */
  LV.create({
    glossary: {
      'agent': 'An LLM running in a loop: it decides an action, your code carries it out, the result is fed back, and it decides again — until it reaches the goal or a stopping rule.',
      'ReAct': 'Reason + Act (Yao et al., 2022). A prompting pattern where the model alternates a written Thought with a tool Action, and reads back an Observation, over and over.',
      'Thought': 'Free text the model writes before acting: what it knows so far and what it should do next. It is not executed; it steers the next action.',
      'Action': 'The tool the model wants to call plus its arguments, written in a format your code can parse. The model only writes it — your code runs it.',
      'Observation': 'The result of running an action, pasted back into the context so the model can read it on the next call.',
      'Final Answer': 'The marker that ends the loop: the model has enough information and writes its reply to the user instead of another action.',
      'stop sequence': 'A string that makes the LLM stop generating as soon as it would produce it. ReAct uses "Observation:" so the model cannot invent the tool result itself.',
      'context window': 'Everything the model is given on one call — system prompt, user message and every earlier thought, action and observation. The model sees nothing else.',
      'stateless': 'The LLM keeps no memory between calls. Each call must resend the whole conversation; the loop\'s "memory" is just this growing list of messages.',
      'hallucination': 'Fluent text that is not grounded in fact — for example, a model claiming it booked a table when it has no way to book anything.',
      'max_steps': 'A hard cap on loop iterations. It is the safety net that stops an agent that keeps calling tools without ever finishing.',
      'tool_use block': 'In native tool-calling APIs, the structured content block in the model\'s reply that names a tool and gives its JSON arguments — the modern form of "Action:".',
      'tool_result block': 'The structured block your code sends back with the output of a tool_use, matched by id — the modern form of "Observation:".',
      'trajectory': 'The full sequence of thoughts, actions and observations one run of an agent produced.'
    },

    steps: [
      /* ====================== 1. Why a loop ====================== */
      {
        chapter: 'Why a loop',
        title: 'A task one reply cannot finish',
        text: '<p>On the right is the <span class="term">context window</span>: every message the model will see. It holds one <span class="c-accent">user</span> request — the running task for this section.</p>' +
          '<p>On the left is a lone <span class="c-purple">LLM</span>. To do this task it must <b>find out</b> tomorrow\'s weather, <b>find</b> a restaurant, and <b>book</b> it. None of that is in its weights, and none of it can be done by writing text alone.</p>' +
          '<p>In the last lesson the model learned to request one tool call. This lesson is about what happens when one call is not enough.</p>',
        scene: function (S) {
          return [title(S, 'The task needs facts and actions, not just words')]
            .concat(loop(S, { parts: { llm: 1 } }))
            .concat([ctxRegion(S)]).concat(cards(S, ['user'], { hl: 'user' }));
        }
      },
      {
        chapter: 'Why a loop',
        title: 'Without tools, the model makes it up',
        text: '<p>Ask a plain LLM and it will still produce a fluent reply — because producing fluent text is all it does. The <span class="c-red">red</span> box is a typical answer: a confident booking that never happened.</p>' +
          '<p>This is <span class="term">hallucination</span>. The model has no forecast and no booking system, so it predicts what a helpful answer usually looks like.</p>' +
          '<div class="note warn">The problem is not that the model is "lying". It has no way to know. The fix is not a better prompt, it is giving it a way to <i>look things up and act</i> — and a loop to do that more than once.</div>',
        scene: function (S) {
          return [title(S, 'One shot, no tools → a confident guess', 'red')]
            .concat(loop(S, { parts: { llm: 1, ans: 1 }, ansTone: 'red', ansText: '"Done! Booked for\n7pm at Le Café."', active: 'ans', noDim: true }))
            .concat([ctxRegion(S)]).concat(cards(S, ['user']));
        }
      },
      {
        chapter: 'Why a loop',
        title: 'ReAct: reason, act, observe',
        text: '<p><span class="term">ReAct</span> — short for <b>Rea</b>son + <b>Act</b> — closes the loop. Each turn the model writes:</p>' +
          '<ul><li>a <span class="term">Thought</span> (<span class="c-purple">purple</span>): what it knows and what to do next;</li>' +
          '<li>an <span class="term">Action</span> (<span class="c-yellow">yellow</span>): one tool call that your code runs;</li></ul>' +
          '<p>and then reads an <span class="term">Observation</span> (<span class="c-teal">teal</span>): the tool\'s result, pasted back in. Then it thinks again with the new fact in hand.</p>' +
          '<div class="note analogy">A detective does not solve a case in one sentence. They think ("the butler had a key"), check something (ask the maid), learn something, and think again. ReAct writes that down.</div>',
        scene: function (S) {
          return [title(S, 'Thought → Action → Observation → Thought …')]
            .concat(loop(S, { parts: { llm: 1, tool: 1, obs: 1 } }))
            .concat([ctxRegion(S)]).concat(cards(S, ['user']));
        }
      },
      {
        chapter: 'Why a loop',
        title: 'Every loop needs an exit',
        text: '<p>The loop ends in one of two ways:</p>' +
          '<ol><li>the model writes <span class="c-green">Final Answer</span> instead of an action — it believes it is done;</li>' +
          '<li>your code hits <span class="term">max_steps</span> — a hard cap, because a model can get stuck calling tools forever.</li></ol>' +
          '<p>That gives the full definition of an <span class="term">agent</span> from lesson 1, now concrete: an LLM, tools, a loop, and a stopping condition.</p>',
        deeper: '<p>The paper that named this pattern — <i>ReAct: Synergizing Reasoning and Acting in Language Models</i> (Yao et al., 2022) — compared it with "reason only" (chain-of-thought, no tools) and "act only" (tools, no written thoughts). Reasoning alone hallucinated facts; acting alone chose poor actions because it never wrote down why. Interleaving the two did better on question answering, fact checking and interactive tasks.</p>',
        scene: function (S) {
          return [title(S, 'Two exits: a Final Answer, or the step limit')]
            .concat(loop(S, { active: 'ans', noDim: true, ansSub: 'or: max_steps reached' }))
            .concat([ctxRegion(S)]).concat(cards(S, ['user']));
        }
      },

      /* ====================== 2. The text format ====================== */
      {
        chapter: 'The format',
        title: 'The system prompt teaches the format',
        text: '<p>The original ReAct is <b>just a prompt</b>. The system message lists the tools and a strict text format: <code>Thought:</code>, <code>Action:</code>, <code>Action Input:</code>, then <code>Observation:</code>, repeated, and finally <code>Final Answer:</code>.</p>' +
          '<p>On the right the <span class="c-muted">system</span> message has joined the context, above the user\'s request. On the left is its full text.</p>' +
          '<p>Why a rigid format? Because your <b>code</b> has to read the model\'s output and find the tool name and arguments. Free prose cannot be parsed reliably.</p>',
        scene: function (S) {
          return [title(S, 'The prompt defines the loop\'s vocabulary'),
            S.code({ key: 'cd', x: 30, y: 74, w: 418, h: 300, title: 'system prompt (abridged)', lang: 'py', plain: true, hl: [7, 8, 9, 10, 13], code: PROMPT, size: 11.5 }),
            S.text({ key: 'cdn', x: 239, y: 392, anchor: 'top', w: 400, cls: 'wrap center neutraltext', size: 13, text: 'Highlighted: the five markers that structure every turn. "Observation:" is written by your code, never by the model.' }),
            ctxRegion(S)].concat(cards(S, ['sys', 'user'], { hl: 'sys' }));
        }
      },
      {
        chapter: 'The format',
        title: 'The model writes a Thought and an Action',
        text: '<p>Given that prompt, the model\'s first reply is ordinary text in the required shape (left). It reasons that the booking hinges on the weather, then names a tool and its JSON arguments.</p>' +
          '<p>Nothing has run yet. <code>get_weather</code> is just characters the model generated — the same next-token prediction from the LLM section, steered by the format.</p>',
        scene: function (S) {
          return [title(S, 'Output = Thought + Action, as plain text'),
            S.code({ key: 'cd', x: 30, y: 74, w: 418, h: 150, title: 'LLM output (call 1)', lang: 'py', plain: true, hl: [3, 4], code: 'Thought: The booking depends on the weather,\n  so I check that first.\nAction: get_weather\nAction Input: {"city":"Paris","date":"tomorrow"}', size: 12 }),
            S.box({ key: 'stopx', x: 239, y: 290, anchor: 'center', w: 380, h: 64, tone: 'orange', mono: true, size: 13, text: 'Observation:  ← the model would write this next…' }),
            ctxRegion(S)].concat(cards(S, ['sys', 'user']));
        }
      },
      {
        chapter: 'The format',
        title: 'A stop sequence cuts it off',
        text: '<p>Left alone, the model would carry on and write <code>Observation:</code> followed by a <b>made-up</b> forecast — it has seen this pattern and will happily complete it.</p>' +
          '<p>So the harness passes <code>"Observation:"</code> as a <span class="term">stop sequence</span>. The moment the model is about to emit it, generation stops. Control returns to your code, which runs the real tool and writes the real observation.</p>' +
          '<div class="note warn">The single most common misunderstanding: <b>the model never runs a tool.</b> It writes a request; your code decides whether and how to run it. That is also where you enforce permissions (lesson 8).</div>',
        code: 'out = llm(prompt, stop=["Observation:"])\n# out ends right after the Action Input line',
        scene: function (S) {
          return [title(S, 'stop=["Observation:"] — the model hands control back'),
            S.code({ key: 'cd', x: 30, y: 74, w: 418, h: 150, title: 'LLM output (call 1)', lang: 'py', plain: true, hl: [3, 4], code: 'Thought: The booking depends on the weather,\n  so I check that first.\nAction: get_weather\nAction Input: {"city":"Paris","date":"tomorrow"}', size: 12 }),
            S.box({ key: 'stopx', x: 239, y: 290, anchor: 'center', w: 380, h: 64, tone: 'red', mono: true, size: 13, text: 'Observation: ✂  generation stopped here' }),
            S.text({ key: 'stopn', x: 239, y: 352, anchor: 'top', w: 390, cls: 'wrap center neutraltext', size: 13, text: 'The observation will be written by code that actually called the weather service.' }),
            ctxRegion(S)].concat(cards(S, ['sys', 'user']));
        }
      },
      {
        chapter: 'The format',
        title: 'Parsing the action',
        text: '<p>Your code now reads the text. Three outcomes, each handled:</p>' +
          '<ul><li><code>Final Answer:</code> present → return it, the loop ends;</li>' +
          '<li>an <code>Action</code> + <code>Action Input</code> → tool name and a JSON dict of arguments;</li>' +
          '<li>neither (the model broke the format) → send a parse error back <i>as the observation</i>, so the model can fix itself on the next turn.</li></ul>' +
          '<p>For call 1 the parser returns <code>("act", ("get_weather", {"city": "Paris", "date": "tomorrow"}))</code>.</p>',
        scene: function (S) {
          return [title(S, 'Text in → (tool, arguments) out'),
            S.code({ key: 'cd', x: 30, y: 74, w: 418, h: 280, title: 'parse.py', lang: 'py', hl: [13], code: PARSE, size: 11 }),
            S.token({ key: 'parsed', x: 239, y: 396, anchor: 'center', tone: 'yellow', size: 13, text: 'get_weather  {"city":"Paris","date":"tomorrow"}' }),
            S.text({ key: 'stopn', x: 239, y: 424, anchor: 'top', w: 390, cls: 'wrap center neutraltext', size: 13, text: 'Name + arguments: exactly what is needed to call a Python function.' }),
            ctxRegion(S)].concat(cards(S, ['sys', 'user']));
        }
      },

      /* ====================== 3. Iteration 1 ====================== */
      {
        chapter: 'Iteration 1',
        title: 'Call 1: the model sees two messages',
        text: '<p>Back to the loop. LLM call 1 is made with the context on the right: the <span class="c-muted">system</span> prompt and the <span class="c-accent">user</span> request — 2 messages, about <b>' + WET_IN[0] + ' tokens</b> in this toy (counted as characters ÷ 4).</p>' +
          '<p>The <span class="c-purple">LLM</span> glows: it is generating.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 1 · Reason')]
            .concat(loop(S, { active: 'llm', count: count(1, 0, 1), llmSub: 'input ≈ ' + WET_IN[0] + ' tokens' }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user']));
        }
      },
      {
        chapter: 'Iteration 1',
        title: 'The assistant message is appended',
        text: '<p>The model\'s output — <span class="c-purple">Thought</span> plus <span class="c-yellow">Action</span> — becomes a new <b>assistant</b> message at the bottom of the context. It is kept: the next call must see what the model already decided.</p>' +
          '<p>Notice the thought gives a reason (<i>"depends on the weather"</i>). That reason is what makes the next choice sensible, and it lets <b>you</b> debug the agent by reading it.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 1 · the Thought + Action land in the context')]
            .concat(loop(S, { active: 'llm', count: count(1, 0, 1) }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1'], { hl: 'a1', from: { a1: 'llm' } }));
        }
      },
      {
        chapter: 'Iteration 1',
        title: 'Your code runs the tool',
        text: '<p>The parser found <code>get_weather</code>. Your code calls the real function — here, a weather API — with <code>city="Paris", date="tomorrow"</code>. The <span class="c-yellow">tools</span> box glows.</p>' +
          '<p>This is ordinary software: an HTTP request, a timeout, maybe a retry. The LLM is idle and knows nothing about it.</p>',
        code: 'def get_weather(city, date):\n    r = requests.get(WEATHER_URL, params={"q": city, "day": date}, timeout=10)\n    return r.json()   # {"city":"Paris","date":"tomorrow","rain_prob":0.8,"temp_c":14}',
        scene: function (S) {
          return [title(S, 'Iteration 1 · Act')]
            .concat(loop(S, { active: 'tool', count: count(1, 1, 1), toolSub: 'get_weather(Paris, tomorrow)' }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1'], { hl: 'a1' }));
        }
      },
      {
        chapter: 'Iteration 1',
        title: 'The result becomes an Observation',
        text: '<p>The tool returns <code>' + esc(J(WEATHER_WET)) + '</code>. Your code writes it into the context after the marker <code>Observation:</code> — a new <span class="c-teal">teal</span> message.</p>' +
          '<p>The JSON is pasted as text. To the model an observation is just more tokens to read, exactly like the user\'s message.</p>' +
          '<div class="note">Keep observations short. A tool that returns 40 KB of HTML puts 40 KB into every later call. Real harnesses trim or summarise big results before appending them.</div>',
        scene: function (S) {
          return [title(S, 'Iteration 1 · Observe')]
            .concat(loop(S, { active: 'obs', count: count(1, 1, 1), obsSub: 'rain_prob ' + WEATHER_WET.rain_prob + ', temp_c ' + WEATHER_WET.temp_c }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1', 'o1'], { hl: 'o1', from: { o1: 'obs' } }));
        }
      },
      {
        chapter: 'Iteration 1',
        title: 'Call 2 resends everything',
        text: '<p>Now LLM call 2. The model is <span class="term">stateless</span>: it does not remember call 1. So the whole context is sent again — all <b>4 messages</b>, about <b>' + WET_IN[1] + ' tokens</b> versus ' + WET_IN[0] + ' last time.</p>' +
          '<p>The arrow from Observe back to the LLM <i>is</i> that resend. The agent\'s "memory" of what it has done is nothing more than this list.</p>' +
          '<div class="note key">One iteration = one LLM call + (usually) one tool call. The context only ever grows: thought, action, observation, appended each time.</div>',
        scene: function (S) {
          return [title(S, 'Iteration 2 · the model rereads all of it')]
            .concat(loop(S, { active: 'llm', flowBack: true, count: count(2, 1, 2), llmSub: 'input ≈ ' + WET_IN[1] + ' tokens' }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1', 'o1']));
        }
      },

      /* ====================== 4. Deciding ====================== */
      {
        chapter: 'Deciding',
        title: 'The Thought reads the Observation',
        text: '<p>Call 2\'s reply starts with a thought that uses the new fact: <i>"rain_prob 0.8 means rain is likely, so the user\'s condition fails."</i></p>' +
          '<p>This is the step a fixed script cannot do well. <code>0.8</code> is a probability, the user said "if it won\'t rain" — someone has to <b>interpret</b> that. In ReAct, the model does, in writing, where you can read it.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 2 · the observation changes the plan')]
            .concat(loop(S, { active: 'llm', count: count(2, 1, 2) }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1', 'o1', 'a2'], { hl: 'a2', from: { a2: 'llm' } }));
        }
      },
      {
        chapter: 'Deciding',
        title: 'Final Answer: the loop exits',
        text: '<p>The reply ends with <code>Final Answer:</code>, not <code>Action:</code>. The parser returns <code>"final"</code>, the loop returns the text, and the <span class="c-green">answer</span> goes to the user.</p>' +
          '<p>Nothing was booked — correctly. The user asked for a booking <b>only</b> if it would stay dry.</p>',
        scene: function (S) {
          return [title(S, 'Final Answer → return to the user', 'green')]
            .concat(loop(S, { active: 'ans', count: count(2, 1), ansSub: 'not booked: 80% rain' }))
            .concat([ctxRegion(S)]).concat(cards(S, ['sys', 'user', 'a1', 'o1', 'a2'], { hl: 'a2' }));
        }
      },
      {
        chapter: 'Deciding',
        title: 'The whole trajectory',
        text: '<p>Here is the complete <span class="term">trajectory</span> for the real forecast, collapsed to one line per message:</p>' +
          '<p><b>2</b> LLM calls, <b>1</b> tool call, <b>5</b> messages. The inputs were about ' + WET_IN[0] + ' and ' + WET_IN[1] + ' tokens.</p>' +
          '<p>The agent never called <code>search_restaurants</code> or <code>book_table</code>. Nobody wrote an <code>if</code> for that; the model decided it from the observation. The same loop code will take a very different path when the observation is different.</p>',
        scene: function (S) {
          return [title(S, 'Real forecast: 2 LLM calls, 1 tool call')]
            .concat(loop(S, { count: count(2, 1) }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(WET, 0)));
        }
      },
      {
        chapter: 'Deciding',
        title: 'Try it: change the forecast',
        text: '<p>Drag the slider to change the <code>rain_prob</code> the weather tool returns. The context on the right changes, and so does the path the agent takes.</p>' +
          '<p>This toy agent reads "won\'t rain" as <code>rain_prob</code> below <b>' + THRESH + '</b>. A real model makes that judgement inside its Thought — which is exactly why you want the Thought written down.</p>' +
          '<div class="note key">The loop code is identical in both paths. <b>The observations decide the trajectory.</b> That is the difference between an agent and a script.</div>',
        scene: function (S, ctx) {
          var p = ctx.state.rain == null ? WEATHER_WET.rain_prob : ctx.state.rain;
          var dry = p < THRESH;
          var list = dry ? DRY : WET;
          return [title(S, dry ? 'Dry enough → search, book, answer' : 'Too wet → answer without booking', dry ? 'green' : 'orange'),
            S.region({ key: 'loopR', x: 24, y: 64, w: 420, h: 516, title: 'what if the forecast were different?', tone: 'neutral' }),
            S.html({ key: 'ui', x: 54, y: 110, w: 360, h: 80, html:
              '<div style="font-size:13px;font-weight:600;margin-bottom:6px">get_weather → rain_prob = <span id="rv">0.80</span></div>' +
              '<input id="rs" type="range" min="0" max="1" step="0.05" value="0.8" style="width:100%">' +
              '<div style="font-size:11.5px;color:var(--muted);margin-top:3px">dry ← 0 · · · · · · · · · 1 → certain rain</div>' }),
            S.box({ key: 'pathA', x: 234, y: 260, anchor: 'center', w: 340, h: 52, tone: dry ? 'neutral' : 'orange', glow: !dry, dim: dry, text: 'get_weather → Final Answer\n2 LLM calls · 1 tool call' }),
            S.box({ key: 'pathB', x: 234, y: 350, anchor: 'center', w: 340, h: 70, tone: dry ? 'green' : 'neutral', glow: dry, dim: !dry, text: 'get_weather → search_restaurants\n→ book_table → Final Answer\n4 LLM calls · 3 tool calls' }),
            S.text({ key: 'pn', x: 234, y: 420, anchor: 'top', w: 380, cls: 'wrap center neutraltext', size: 13, text: 'Total input sent to the model on this path ≈ ' + (dry ? DRY_TOTAL : WET_IN[0] + WET_IN[1]) + ' tokens (toy count).' }),
            ctxRegion(S)].concat(cards(S, mini(list, 1)));
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui'); if (!el) return;
          var s = el.querySelector('#rs'), v = el.querySelector('#rv');
          var p = ctx.state.rain == null ? WEATHER_WET.rain_prob : ctx.state.rain;
          s.value = String(p); v.textContent = p.toFixed(2);
          function on() { ctx.state.rain = parseFloat(s.value); v.textContent = ctx.state.rain.toFixed(2); ctx.refresh(); }
          s.addEventListener('input', on);
          return function () { s.removeEventListener('input', on); };
        }
      },

      /* ====================== 5. A dry day ====================== */
      {
        chapter: 'A full trace',
        title: 'Replay: same agent, dry forecast',
        text: '<p>To see a long trajectory, replay the same agent with one change: suppose the weather tool had returned <code>rain_prob 0.1</code>. (The real forecast in this course is 0.8; this run is the "what if".)</p>' +
          '<p>Iteration 1 is identical up to the observation — same prompt, same thought, same action. Only message 4 differs. Older messages now collapse to one line so the whole context fits.</p>',
        scene: function (S) {
          return [title(S, 'What if: rain_prob = 0.1')]
            .concat(loop(S, { active: 'obs', count: count(1, 1, 1), obsSub: 'rain_prob 0.1, temp_c 14' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d'], 1), { hl: 'o1d' }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'Iteration 2: search for a restaurant',
        text: '<p>Call 2 (input ≈ ' + DRY_IN[1] + ' tokens). This time the thought concludes the condition <b>holds</b>, so instead of answering, the model takes another action: <code>search_restaurants</code> near the Louvre, for 2, at 19:00.</p>' +
          '<p>The model filled the arguments from the <b>user\'s</b> message: "2", "Louvre", "7pm" became <code>party_size: 2</code>, <code>near: "Louvre"</code>, <code>time: "19:00"</code>.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 2 · Thought → search_restaurants')]
            .concat(loop(S, { active: 'tool', count: count(2, 2, 2), toolSub: 'search_restaurants(Louvre, 2, 19:00)' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d', 'a2d'], 1), { hl: 'a2d', from: { a2d: 'llm' } }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'Observation: two restaurants',
        text: '<p>The search tool returns two candidates: <code>r_101</code> Bistro Lumière (4 minutes\' walk) and <code>r_202</code> Chez Marcel (7 minutes). It becomes message 6.</p>' +
          '<p>Note the <b>ids</b>. The next tool needs a <code>restaurant_id</code>, and the only place the model can get one is this observation. Information flows from one tool\'s output into the next tool\'s input <i>through the context</i>.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 2 · Observe')]
            .concat(loop(S, { active: 'obs', count: count(2, 2, 2), obsSub: 'r_101 (4 min), r_202 (7 min)' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d', 'a2d', 'o2d'], 2), { hl: 'o2d', from: { o2d: 'obs' } }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'Iteration 3: book the closest',
        text: '<p>Call 3 (input ≈ ' + DRY_IN[2] + ' tokens). The thought picks the closest option and acts: <code>book_table(restaurant_id="r_101", time="19:00", party_size=2)</code>.</p>' +
          '<p>The id <code>r_101</code> was copied from message 6; the time and party size were copied from message 2. The model is stitching together facts that arrived at different times.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 3 · Thought → book_table')]
            .concat(loop(S, { active: 'tool', count: count(3, 3, 3), toolSub: 'book_table(r_101, 19:00, 2)' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d', 'a2d', 'o2d', 'a3d'], 2), { hl: 'a3d', from: { a3d: 'llm' } }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'Observation: confirmed',
        text: '<p>The booking system replies <code>' + esc(J(BOOKED)) + '</code>. Message 8.</p>' +
          '<p>This tool had a <b>side effect</b> in the real world — a table now exists. Tools that only read (weather, search) are safe to retry; tools that write (book, pay, send) are not. Lesson 8 covers asking a human before calls like this.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 3 · Observe')]
            .concat(loop(S, { active: 'obs', count: count(3, 3, 3), obsSub: 'confirmed · BK-7731' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d', 'a2d', 'o2d', 'a3d', 'o3d'], 2), { hl: 'o3d', from: { o3d: 'obs' } }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'Iteration 4: Final Answer',
        text: '<p>Call 4 (input ≈ ' + DRY_IN[3] + ' tokens). The thought sees the confirmation and decides it is done: <code>Final Answer:</code> with the restaurant, the time and the booking reference.</p>' +
          '<p>Every fact in that answer can be traced to an observation above it. That traceability is the practical payoff of ReAct over a model answering from memory.</p>',
        scene: function (S) {
          return [title(S, 'Iteration 4 · Final Answer', 'green')]
            .concat(loop(S, { active: 'ans', count: count(4, 3, 4), ansSub: 'booked · BK-7731' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(DRY, 2), { hl: 'a4d', from: { a4d: 'llm' } }));
        }
      },
      {
        chapter: 'A full trace',
        title: 'The full context window',
        text: '<p>The finished trajectory: <b>9 messages</b> — system, user, then four assistant turns interleaved with three observations. <b>4</b> LLM calls, <b>3</b> tool calls.</p>' +
          '<p>Read it top to bottom and you have the agent\'s complete reasoning, every fact it used and where that fact came from. This list is also the only thing you need to log to debug a run.</p>' +
          '<div class="note scale">Real agents run dozens to hundreds of iterations — a coding agent fixing a bug might read 30 files and run tests 10 times. The trace looks exactly like this one, just much longer.</div>',
        scene: function (S) {
          return [title(S, 'Dry-day run: 9 messages, 4 LLM calls, 3 tool calls')]
            .concat(loop(S, { count: count(4, 3) }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(DRY, 0)));
        }
      },

      /* ====================== 6. In practice ====================== */
      {
        chapter: 'In practice',
        title: 'Each call pays for the whole history',
        text: '<p>The bars are the input size of each LLM call in the dry-day run: ' + DRY_IN.join(', ') + ' tokens. Every call resends everything before it, so the total input is <b>' + DRY_TOTAL + '</b> tokens — more than twice the final context of ' + DRY_IN[3] + '.</p>' +
          '<p>Cost grows roughly with the <i>square</i> of the number of iterations. That is why long-running agents cache the unchanged prefix, trim old observations, or summarise (lesson 5, memory).</p>',
        deeper: '<p>Prompt caching makes the repeated prefix much cheaper: the provider stores the processed prefix and later calls that start with the same bytes reuse it. The loop is perfect for this because it only ever <i>appends</i> — nothing earlier changes.</p>',
        scene: function (S) {
          return [title(S, 'Input tokens per LLM call (toy count ≈ chars ÷ 4)'),
            S.bars({ key: 'tb', x: 60, y: 120, w: 350, h: 330, values: DRY_IN, labels: ['call 1', 'call 2', 'call 3', 'call 4'], max: Math.ceil(DRY_IN[3] / 50) * 50, tone: 'purple', hl: 3, digits: 0, label: 'tokens sent per call' }),
            S.text({ key: 'tbn', x: 235, y: 500, anchor: 'top', w: 380, cls: 'wrap center neutraltext', size: 13.5, text: 'sum of all inputs = ' + DRY_IN.join(' + ') + ' = ' + DRY_TOTAL }),
            ctxRegion(S)].concat(cards(S, mini(DRY, 0)));
        }
      },
      {
        chapter: 'In practice',
        title: 'Errors are observations too',
        text: '<p>What if <code>book_table</code> fails? The loop does not crash. The <code>try/except</code> turns the exception into an observation — the <span class="c-red">red</span> message — and the model reads it like any other fact.</p>' +
          '<p>Its next thought adapts: r_101 is full, Chez Marcel was the other option, try that. Recovering from failure comes for free from the same loop.</p>' +
          '<div class="note warn">Return errors as clear text the model can act on (<code>"r_101 is fully booked at 19:00"</code>), not a stack trace or an empty string. A vague error leads to the model retrying the exact same call.</div>',
        scene: function (S) {
          return [title(S, 'A failed tool call becomes a red Observation', 'red')]
            .concat(loop(S, { active: 'llm', count: count(4, 3, 4), obsSub: 'error: no_availability' }))
            .concat([ctxRegion(S)]).concat(cards(S, mini(['sys', 'user', 'a1', 'o1d', 'a2d', 'o2d', 'a3d', 'o3e', 'a4e'], 2), { hl: 'o3e' }));
        }
      },
      {
        chapter: 'In practice',
        title: 'The loop in code, with guards',
        text: '<p>The whole text-format ReAct agent is about fifteen lines. Each line maps to a part of the diagram: <code>llm(..., stop=...)</code> is Reason, <code>TOOLS[name](**args)</code> is Act, the appended <code>Observation:</code> is Observe.</p>' +
          '<p>The guards are what make it safe to run: <span class="term">max_steps</span> (line 3), exceptions turned into observations (line 12), and parse errors fed back (line 14).</p>',
        deeper: '<p>Other guards real harnesses add: detect the same action with the same arguments repeated three times and stop; a token or cost budget; a wall-clock timeout; and an allow-list so the model can only call tools you registered — <code>TOOLS[name]</code> raises <code>KeyError</code> for anything else, which becomes an observation.</p>',
        scene: function (S) {
          return [title(S, 'react.py — the text-format loop'),
            S.code({ key: 'cd', x: 40, y: 70, w: 920, h: 400, title: 'react.py', lang: 'py', hl: [3, 12, 14], code: LOOP, size: 13 }),
            S.text({ key: 'cdn', x: 500, y: 492, anchor: 'top', w: 860, cls: 'wrap center neutraltext', size: 13.5, text: 'Highlighted: the three guards. Without max_steps, a model that keeps choosing actions would loop until your bill stops it.' })];
        }
      },
      {
        chapter: 'In practice',
        title: 'Modern APIs build the format in',
        text: '<p>Today\'s models are trained for tool use, so you rarely write the text format yourself. The same three ideas arrive as structured content blocks:</p>' +
          '<ul><li><span class="c-purple">Thought</span> → ordinary text (or a thinking block) in the reply;</li>' +
          '<li><span class="c-yellow">Action</span> → a <span class="term">tool_use block</span> with a name, JSON input and an id;</li>' +
          '<li><span class="c-teal">Observation</span> → a <span class="term">tool_result block</span> you send back with the matching id.</li></ul>' +
          '<p>No regex, no stop sequence: the API returns <code>stop_reason: "tool_use"</code> when it wants a tool, and <code>"end_turn"</code> when it has a final answer.</p>',
        scene: function (S) {
          var rows = [
            ['Thought:', 'text / thinking block', 'purple', 'Th'],
            ['Action: + Action Input:', 'tool_use block  {name, input, id}', 'yellow', 'Ac'],
            ['Observation:', 'tool_result block  {tool_use_id, content}', 'teal', 'Ob'],
            ['Final Answer:', 'stop_reason = "end_turn"', 'green', 'Fi']
          ];
          var out = [title(S, 'Same loop, structured blocks'),
            S.text({ key: 'hL', x: 230, y: 92, anchor: 'center', text: 'ReAct text format (2022)', size: 14, bold: true, tone: 'muted' }),
            S.text({ key: 'hR', x: 700, y: 92, anchor: 'center', text: 'native tool calling (today)', size: 14, bold: true, tone: 'muted' })];
          rows.forEach(function (r, i) {
            var y = 160 + i * 100;
            out.push(S.box({ key: 'L' + r[3], x: 230, y: y, anchor: 'center', w: 300, h: 56, tone: r[2], mono: true, size: 14, text: r[0] }));
            out.push(S.box({ key: 'R' + r[3], x: 700, y: y, anchor: 'center', w: 400, h: 56, tone: r[2], mono: true, size: 14, text: r[1] }));
            out.push(S.arrow({ key: 'X' + r[3], from: 'L' + r[3], to: 'R' + r[3], tone: 'muted' }));
          });
          return out;
        }
      },
      {
        chapter: 'In practice',
        title: 'ReAct with the Anthropic SDK',
        text: '<p>The same loop with native tool calling. It is shorter because the API does the format and the parsing. Compare it to <code>react.py</code>: <code>max_steps</code> is still there, the assistant message is still appended, results are still sent back — as <code>tool_result</code> blocks inside a user message.</p>' +
          '<div class="note">If the model asks for several tools at once (parallel tool use), run them all and return every <code>tool_result</code> in <b>one</b> user message — that is why <code>results</code> is a list.</div>' +
          '<div class="note scale">SDKs also ship a "tool runner" that hides this loop entirely: you give it Python functions and it iterates for you. It is still exactly this loop underneath.</div>',
        scene: function (S) {
          return [title(S, 'react_sdk.py — the same loop, native blocks'),
            S.code({ key: 'cd', x: 40, y: 70, w: 920, h: 420, title: 'react_sdk.py', lang: 'py', hl: [9, 13, 15], code: SDK, size: 13 })];
        }
      },
      {
        chapter: 'In practice',
        title: 'When ReAct is the right tool',
        text: '<p>ReAct is the default agent loop because it is simple and adaptive: every step is chosen with the latest facts in view. Its weaknesses are the flip side of that:</p>' +
          '<ul><li><b>Myopic</b> — it picks one step at a time and can wander on long tasks;</li>' +
          '<li><b>Expensive</b> — one full-context LLM call per step;</li>' +
          '<li><b>Sequential</b> — independent lookups (weather and restaurants) still run one after another.</li></ul>' +
          '<p>The next lesson fixes these by <b>planning</b> first: decompose the goal, run what can run, and replan only when something fails.</p>',
        scene: function (S) {
          var cols = [
            ['reason only', 'chain-of-thought,\nno tools', '✗ invents facts\n(no forecast)', 'red', 'c1'],
            ['act only', 'tools, no\nwritten thoughts', '✗ poor choices\n(never says why)', 'orange', 'c2'],
            ['ReAct', 'thought + action,\nrepeated', '✓ grounded and\nadaptive', 'green', 'c3']
          ];
          var out = [title(S, 'Reasoning and acting work better together')];
          cols.forEach(function (c, i) {
            var x = 180 + i * 320;
            out.push(S.box({ key: c[4] + 'h', x: x, y: 150, anchor: 'center', w: 250, h: 56, tone: c[3], bold: true, size: 17, text: c[0] }));
            out.push(S.box({ key: c[4] + 'm', x: x, y: 270, anchor: 'center', w: 250, h: 70, tone: 'neutral', size: 14, text: c[1] }));
            out.push(S.box({ key: c[4] + 'r', x: x, y: 400, anchor: 'center', w: 250, h: 70, tone: c[3], size: 14, text: c[2] }));
            out.push(S.arrow({ key: c[4] + 'a', from: c[4] + 'm', to: c[4] + 'r', tone: 'muted' }));
          });
          out.push(S.text({ key: 'cmpn', x: 500, y: 490, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 13.5, text: 'Next lesson: plan-and-execute keeps the loop, but decides the steps up front — and replans when an observation breaks the plan.' }));
          return out;
        }
      }
    ],

    summary: [
      'A <b>ReAct</b> agent repeats <span class="c-purple">Thought</span> → <span class="c-yellow">Action</span> → <span class="c-teal">Observation</span> until it writes a <span class="c-green">Final Answer</span> or hits <code>max_steps</code>.',
      'The model only <b>writes</b> actions. Your code parses them, runs the tool, and appends the result; the <code>"Observation:"</code> stop sequence stops the model inventing results.',
      'The LLM is stateless: every call resends the whole growing context, so total input grows roughly with the square of the number of steps.',
      'The same loop code produced a 2-call trace (rain_prob 0.8, no booking) and a 4-call trace (rain_prob 0.1, booked) — <b>observations decide the trajectory</b>.',
      'Errors go back as observations, so the model can recover (r_101 full → try r_202).',
      'Native tool calling is the same loop with structured blocks: <code>tool_use</code> = Action, <code>tool_result</code> = Observation, <code>end_turn</code> = Final Answer.'
    ],

    quiz: [
      {
        q: 'Why does a text-format ReAct harness pass <code>stop=["Observation:"]</code> to the model?',
        options: ['To save tokens on long answers', 'So the model cannot write a made-up tool result; generation halts and your code supplies the real one', 'Because the model cannot read observations', 'To force the model to give a Final Answer'],
        answer: 1,
        why: 'Left alone, the model would continue the pattern and invent an observation. Stopping at the marker returns control to your code, which runs the real tool and writes the real result.'
      },
      {
        q: 'In the real run (rain_prob 0.8) the agent never called <code>book_table</code>. What made that decision?',
        options: ['An <code>if rain_prob &gt; 0.3</code> in the loop code', 'The max_steps guard', 'The model\'s Thought after reading the weather observation', 'The weather tool refused the booking'],
        answer: 2,
        why: 'The loop code is identical in both runs. The model read the observation, judged that the condition "if it won\'t rain" failed, and wrote a Final Answer instead of another Action.'
      },
      {
        q: 'In the dry-day run, call 3 sends about ' + DRY_IN[2] + ' input tokens while call 1 sent about ' + DRY_IN[0] + '. Why?',
        options: ['The model gets more verbose over time', 'Each call resends the whole context — every earlier thought, action and observation — because the model is stateless', 'Tool results are sent twice', 'The system prompt grows each step'],
        answer: 1,
        why: 'The model remembers nothing between calls, so the harness resends the full message list. Each iteration appends a thought/action and an observation, so each call is bigger than the last.'
      },
      {
        q: '<code>book_table</code> raises "fully booked". What should a well-built loop do?',
        options: ['Crash and show the error to the user', 'Silently retry the same call until it works', 'Return the error text as the Observation so the model can choose another action', 'Delete the failed step from the context'],
        answer: 2,
        why: 'Errors are just observations. A clear message lets the model adapt — here, booking the other restaurant. Retrying blindly repeats the failure, and deleting history hides what happened from the model.'
      },
      {
        q: 'With native tool calling, which piece corresponds to ReAct\'s <code>Observation:</code>?',
        options: ['The <code>tool_use</code> block in the model\'s reply', 'A <code>tool_result</code> block your code sends back, matched by <code>tool_use_id</code>', 'The system prompt', '<code>stop_reason: "end_turn"</code>'],
        answer: 1,
        why: '<code>tool_use</code> is the Action the model requests; <code>tool_result</code> is the Observation you return; <code>end_turn</code> plays the role of Final Answer.'
      }
    ]
  });
})();
