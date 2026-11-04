/* Planning & Task Decomposition — plan-and-execute, sub-tasks, re-planning.
   Same running task as the ReAct lesson: "Book a table for 2 near the Louvre
   tomorrow at 7pm if it won't rain."  The real forecast (rain_prob 0.8) makes
   the checkpoint fail and the replanner drops the booking. Chapter 5 replays a
   dry forecast (0.1) where book_table fails and the plan is repaired. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ data */
  var WEATHER = { city: 'Paris', date: 'tomorrow', rain_prob: 0.8, temp_c: 14 };
  var REST = [{ id: 'r_101', name: 'Bistro Lumière', walk_min: 4 }, { id: 'r_202', name: 'Chez Marcel', walk_min: 7 }];

  /* the plan, as the planner emits it. deps are derived from uses/after. */
  var PLAN = [
    { id: 1, kind: 'tool', a: '1 · get_weather', b: 'Paris, tomorrow', deps: [] },
    { id: 2, kind: 'tool', a: '2 · search_restaurants', b: 'Louvre, 2 people, 19:00', deps: [] },
    { id: 3, kind: 'check', a: '3 · check  (LLM)', b: 'go on only if no rain  ← #1', deps: [1] },
    { id: 4, kind: 'tool', a: '4 · book_table', b: 'best of #2, 19:00, 2 people', deps: [2, 3] },
    { id: 5, kind: 'llm', a: '5 · reply to user  (LLM)', b: 'uses #1 and #4', deps: [1, 4] }
  ];
  /* topological "waves": a step runs in the first wave after all its deps */
  var WAVE = {};
  PLAN.forEach(function (s) {
    WAVE[s.id] = s.deps.length ? Math.max.apply(null, s.deps.map(function (d) { return WAVE[d]; })) + 1 : 0;
  });
  var NWAVES = Math.max.apply(null, PLAN.map(function (s) { return WAVE[s.id]; })) + 1;
  var KIND_TONE = { tool: 'yellow', check: 'purple', llm: 'purple' };

  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

  /* ------------------------------------------------------------- helpers */
  function title(S, t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 20, anchor: 'top', text: t, size: 20, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function goal(S, o) {
    o = o || {};
    return S.box({ key: 'goal', x: 500, y: 80, anchor: 'center', w: o.w || 660, h: 40, tone: 'accent', size: 14, bold: true,
      text: 'Book a table for 2 near the Louvre tomorrow at 7pm if it won\'t rain.', glow: o.glow });
  }

  /* --- DAG view (chapter 2) --- */
  var DAGPOS = { 1: [150, 230], 2: [150, 420], 3: [400, 230], 4: [640, 330], 5: [870, 330] };
  function dag(S, o) {
    o = o || {};
    var out = [];
    PLAN.forEach(function (s) {
      if (o.only && o.only.indexOf(s.id) < 0) return;
      var p = DAGPOS[s.id];
      var hl = o.hl && o.hl.indexOf(s.id) >= 0;
      out.push(S.box({ key: 's' + s.id, x: p[0], y: p[1], anchor: 'center', w: 200, h: 62, tone: hl ? 'orange' : KIND_TONE[s.kind],
        size: 13, text: s.a + '\n' + s.b, glow: hl, dim: o.hl && !hl && !o.noDim, from: o.from }));
    });
    if (o.edges) {
      PLAN.forEach(function (s) {
        s.deps.forEach(function (d) {
          if (s.id === 5 && d === 1) return;   /* drawn as a note: keeps the picture readable */
          out.push(S.arrow({ key: 'e' + d + s.id, from: 's' + d, to: 's' + s.id, tone: 'muted', width: 2 }));
        });
      });
    }
    if (o.waves) {
      for (var w = 0; w < NWAVES; w++) {
        var ids = PLAN.filter(function (s) { return WAVE[s.id] === w; });
        var x = ids.reduce(function (a, s) { return a + DAGPOS[s.id][0]; }, 0) / ids.length;
        out.push(S.token({ key: 'wv' + w, x: x, y: 530, anchor: 'center', tone: w === 0 ? 'orange' : 'neutral', size: 13, text: 'wave ' + (w + 1) + ': #' + ids.map(function (s) { return s.id; }).join(' + #') }));
      }
    }
    return out;
  }

  /* --- board view (chapters 3-5) --- */
  var ROWY = [148, 228, 308, 388, 468], CARD_H = 62;
  /* st: {1:'done',...}; text overrides: o.text = {4:['a','b']}; o.res = {1:['text', tone]} */
  var STATUS_TONE = { pending: null, run: 'orange', done: 'green', fail: 'red', skip: 'muted', new: 'orange' };
  function board(S, o) {
    o = o || {};
    var st = o.st || {}, out = [];
    out.push(S.region({ key: 'llmR', x: 24, y: 112, w: 246, h: 468, title: 'LLM calls', tone: 'purple' }));
    out.push(S.box({ key: 'planner', x: 147, y: 178, anchor: 'center', w: 200, h: 62, tone: 'purple', bold: true, text: 'planner\nwrites the plan once', glow: o.active === 'planner', dim: o.active && o.active !== 'planner' }));
    out.push(S.box({ key: 'replan', x: 147, y: 318, anchor: 'center', w: 200, h: 62, tone: o.replanTone || 'purple', bold: true, text: 'replanner\nat checks & failures', glow: o.active === 'replan', dim: o.active && o.active !== 'replan' }));
    out.push(S.text({ key: 'cnt', x: 147, y: 500, anchor: 'center', w: 210, cls: 'center', mono: true, size: 13, bold: true, tone: 'muted', text: 'LLM calls  ' + (o.llm || 0) + '\ntool calls ' + (o.tools || 0) }));
    out.push(S.region({ key: 'planR', x: 286, y: 112, w: 424, h: 468, title: o.planTitle || 'plan v1', tone: 'neutral' }));
    out.push(S.region({ key: 'execR', x: 726, y: 112, w: 254, h: 468, title: 'executor results', tone: 'teal' }));
    PLAN.forEach(function (s, i) {
      if (o.only && o.only.indexOf(s.id) < 0) return;
      var status = st[s.id] || 'pending';
      var t = (o.text && o.text[s.id]) || [s.a, s.b];
      var tone = STATUS_TONE[status] || KIND_TONE[s.kind];
      out.push(S.box({ key: 's' + s.id, x: 302, y: ROWY[i], w: 392, h: CARD_H, tone: tone, size: 13,
        text: t[0] + '\n' + t[1] + (status === 'done' ? '   ✓' : status === 'fail' ? '   ✗' : ''),
        glow: status === 'run' || status === 'new', dim: status === 'skip', from: o.from }));
      var r = o.res && o.res[s.id];
      if (r) out.push(S.box({ key: 'r' + s.id, x: 740, y: ROWY[i], w: 226, h: CARD_H, tone: r[1] || 'teal', mono: true, size: 12, text: r[0], from: r[2] }));
    });
    return out;
  }

  /* results text */
  var R1 = ['rain_prob 0.8\ntemp_c 14', 'teal'];
  var R1D = ['rain_prob 0.1\ntemp_c 14', 'teal'];
  var R2 = ['r_101 · 4 min walk\nr_202 · 7 min walk', 'teal'];

  /* -------------------------------------------------------------- code */
  var PLAN_JSON = '{"steps": [\n' +
    '  {"id": 1, "tool": "get_weather",\n' +
    '   "args": {"city": "Paris", "date": "tomorrow"}},\n' +
    '  {"id": 2, "tool": "search_restaurants",\n' +
    '   "args": {"near": "Louvre", "party_size": 2, "time": "19:00"}},\n' +
    '  {"id": 3, "check": "Continue only if it will not rain",\n' +
    '   "uses": [1]},\n' +
    '  {"id": 4, "tool": "book_table", "after": [3],\n' +
    '   "args": {"restaurant_id": "$2[0].id", "time": "19:00",\n' +
    '            "party_size": 2}},\n' +
    '  {"id": 5, "reply": "Tell the user the outcome",\n' +
    '   "uses": [1, 4]}\n' +
    ']}';

  var VALIDATE = 'def validate(plan, tools):\n' +
    '    seen = set()\n' +
    '    for s in plan["steps"]:\n' +
    '        if "tool" in s and s["tool"] not in tools:\n' +
    '            raise PlanError(f"unknown tool {s[\'tool\']}")\n' +
    '        for ref in refs(s):            # "$2[0].id" -> 2\n' +
    '            if ref not in seen:\n' +
    '                raise PlanError(f"step {s[\'id\']} uses #{ref} too early")\n' +
    '        seen.add(s["id"])';

  var PLANNER = 'import anthropic, json\n' +
    'client = anthropic.Anthropic()\n\n' +
    'resp = client.messages.create(\n' +
    '    model="claude-opus-5-5", max_tokens=16000,\n' +
    '    system=PLANNER_PROMPT + tool_descriptions(TOOLS),\n' +
    '    messages=[{"role": "user", "content": goal}],\n' +
    '    output_config={"format": {"type": "json_schema",\n' +
    '                              "schema": PLAN_SCHEMA}})\n\n' +
    'text = next(b.text for b in resp.content if b.type == "text")\n' +
    'plan = json.loads(text)          # guaranteed to match PLAN_SCHEMA\n' +
    'validate(plan, TOOLS)';

  var EXEC = 'def run(goal, max_replans=3):\n' +
    '    plan, results = make_plan(goal), {}\n' +
    '    for attempt in range(max_replans + 1):\n' +
    '        try:\n' +
    '            for wave in waves(plan):                  # deps first\n' +
    '                run_parallel(wave, results)           # tools: no LLM\n' +
    '                for s in wave:\n' +
    '                    if "check" in s:\n' +
    '                        verdict = replan(goal, plan, results)\n' +
    '                        if verdict.new_plan:          # check failed\n' +
    '                            raise Replan(verdict.new_plan)\n' +
    '            return results[last(plan)]\n' +
    '        except (ToolError, Replan) as e:\n' +
    '            plan = e.new_plan if isinstance(e, Replan) \\\n' +
    '                   else replan(goal, plan, results, error=e).new_plan\n' +
    '    return ask_user(goal, results)              # give up gracefully';

  /* interactive outcome for chapter 5 */
  function outcome(a101, a202) {
    if (a101) return { llm: 3, tools: 3, rows: { 4: ['done', ['4 · book_table', 'r_101, 19:00, 2 people']], 5: 'done' }, r4: ['confirmed\nBK-7731', 'green'], replans: 0, msg: 'First choice works. No replan needed.' };
    if (a202) return { llm: 4, tools: 4, rows: { 4: ['done', ['4\u2032 · book_table', 'r_202, 19:00, 2 people']], 5: 'done' }, r4: ['r_101 full ✗\nr_202 confirmed', 'green'], replans: 1, msg: 'r_101 failed → replanner swaps in r_202 → confirmed.' };
    return { llm: 4, tools: 4, rows: { 4: ['fail', ['4\u2033 · ask the user', '19:30 instead? or another area?']], 5: 'skip' }, r4: ['r_101 full ✗\nr_202 full ✗', 'red'], replans: 2, msg: 'Both full → the replanner will not silently change the time. It asks the user.' };
  }

  /* ------------------------------------------------------------- lesson */
  LV.create({
    glossary: {
      'plan-and-execute': 'An agent design where an LLM first writes a complete multi-step plan, then ordinary code carries the steps out, calling the LLM again only at checkpoints or when something fails.',
      'task decomposition': 'Breaking one goal into smaller sub-tasks, each simple enough to be one tool call or one clear decision.',
      'sub-task': 'One step of a plan: a single tool call, a check, or a piece of writing, with known inputs.',
      'planner': 'The LLM call that turns the user\'s goal into a structured plan (a list of steps with their arguments and dependencies).',
      'executor': 'The code that runs a plan step by step. For tool steps it needs no LLM at all.',
      'replanner': 'The LLM call made at a checkpoint or after a failure. It sees the goal, the plan and the results so far, and returns either "carry on" or a revised plan.',
      'dependency': 'Step B depends on step A when B needs A\'s result (or must wait for A\'s decision) before it can run.',
      'DAG': 'Directed acyclic graph: boxes joined by one-way arrows with no loops. Plans with dependencies form a DAG.',
      'wave': 'A group of steps whose dependencies are all finished, so they can run at the same time.',
      'checkpoint': 'A plan step where the LLM looks at the results so far and decides whether the rest of the plan still makes sense.',
      'myopic': 'Short-sighted: choosing each step by looking only one step ahead.',
      'placeholder': 'A reference such as "$2[0].id" in a plan, meaning "fill this in from step 2\'s result when it is available".'
    },

    steps: [
      /* ====================== 1. Why plan ====================== */
      {
        chapter: 'Why plan',
        title: 'ReAct thinks one step at a time',
        text: '<p>In the last lesson the ReAct agent booked the table on a dry day with <b>4 LLM calls</b>, each deciding only the <i>next</i> action: weather → search → book → answer.</p>' +
          '<p>Each call reread the whole history and chose one move. That works well for four steps. The boxes below are those four calls, strictly in a row.</p>',
        scene: function (S) {
          var calls = ['call 1\n→ get_weather', 'call 2\n→ search', 'call 3\n→ book_table', 'call 4\n→ answer'];
          var out = [title(S, 'ReAct: decide, act, look, decide again …'), goal(S)];
          calls.forEach(function (c, i) {
            out.push(S.box({ key: 'rc' + i, x: 150 + i * 233, y: 300, anchor: 'center', w: 170, h: 70, tone: i === 3 ? 'green' : 'purple', size: 14, text: c }));
            if (i) out.push(S.arrow({ key: 'ra' + i, from: 'rc' + (i - 1), to: 'rc' + i, tone: 'muted' }));
          });
          out.push(S.text({ key: 'rn', x: 500, y: 410, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'Only one move is ever decided at a time. Nothing is written down about the moves after it.' }));
          return out;
        }
      },
      {
        chapter: 'Why plan',
        title: 'Where step-by-step struggles',
        text: '<p>On long tasks — twenty or fifty steps — the one-step-at-a-time loop shows three weaknesses:</p>' +
          '<ul><li><b>It is <span class="term">myopic</span>.</b> With no written plan, the agent can wander, redo work, or forget part of the goal deep into a long context.</li>' +
          '<li><b>It is expensive.</b> Even a trivial step (call a tool with known arguments) costs a full LLM call over the whole history.</li>' +
          '<li><b>It is sequential.</b> Weather and restaurant search do not depend on each other, yet ReAct runs them one after the other.</li></ul>',
        scene: function (S) {
          var probs = [['myopic', 'no view of the whole task;\ndrifts on long runs', 'p0'], ['expensive', 'one full-context LLM call\nfor every single step', 'p1'], ['sequential', 'independent lookups\nwait for each other', 'p2']];
          var out = [title(S, 'Three costs of deciding one step at a time'), goal(S)];
          probs.forEach(function (p, i) {
            out.push(S.box({ key: p[2], x: 180 + i * 320, y: 280, anchor: 'center', w: 260, h: 120, tone: 'red', size: 14, html: '<div><b style="font-size:17px">' + p[0] + '</b><br>' + p[1].replace('\n', '<br>') + '</div>' }));
          });
          out.push(S.text({ key: 'rn', x: 500, y: 410, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'None of these matter much for 4 steps. All of them matter for 40.' }));
          return out;
        }
      },
      {
        chapter: 'Why plan',
        title: 'Plan first, then execute',
        text: '<p><span class="term">Plan-and-execute</span> splits the work in two. First one LLM call writes the <b>whole plan</b>. Then plain code runs it, step by step, and the LLM is only consulted again when a decision or a repair is needed.</p>' +
          '<div class="note analogy">Cooking from a recipe. You read it once, line up the steps, start the oven while you chop — and only stop to rethink if something goes wrong ("no eggs: what can I substitute?"). You do not reread the whole cookbook before every stir.</div>',
        scene: function (S) {
          return [title(S, 'Think once, up front; act many times'), goal(S),
            S.box({ key: 'ph1', x: 260, y: 290, anchor: 'center', w: 300, h: 110, tone: 'purple', size: 15, html: '<div><b style="font-size:18px">1 · plan</b><br>one LLM call writes<br>every step</div>' }),
            S.box({ key: 'ph2', x: 740, y: 290, anchor: 'center', w: 300, h: 110, tone: 'yellow', size: 15, html: '<div><b style="font-size:18px">2 · execute</b><br>code runs the steps;<br>no LLM for tool calls</div>' }),
            S.arrow({ key: 'pha', from: 'ph1', to: 'ph2', tone: 'muted', width: 3, label: 'the plan (JSON)' }),
            S.arrow({ key: 'phb', points: ['ph2@bottom', [740, 440], [260, 440], 'ph1@bottom'], tone: 'red', dashed: true, label: 'only if a check or a step fails', labelDy: 14 })];
        }
      },
      {
        chapter: 'Why plan',
        title: 'Three roles',
        text: '<p>That gives three parts, which the rest of the lesson keeps on screen:</p>' +
          '<ul><li>the <span class="term">planner</span> (<span class="c-purple">purple</span>): an LLM call that turns the goal into steps;</li>' +
          '<li>the <span class="term">executor</span> (<span class="c-teal">teal</span> results): ordinary code that runs the steps and collects results;</li>' +
          '<li>the <span class="term">replanner</span> (<span class="c-purple">purple</span>): an LLM call made at checkpoints and failures, which keeps or rewrites the rest of the plan.</li></ul>' +
          '<p>The plan itself sits in the middle. It is <b>data</b> — a list you can print, check and edit — not text hidden inside a prompt.</p>',
        scene: function (S) {
          return [title(S, 'Planner · plan · executor · replanner'), goal(S)].concat(board(S, { only: [] }));
        }
      },

      /* ====================== 2. Decomposition ====================== */
      {
        chapter: 'Decomposition',
        title: 'Start from the goal',
        text: '<p><span class="term">Task decomposition</span> is the planner\'s real job: turning one sentence into steps simple enough to execute.</p>' +
          '<p>Read the goal as a checklist of what must be true at the end, and what is needed to get there: a forecast, a restaurant, a decision, a booking, and a reply.</p>',
        scene: function (S) {
          return [title(S, 'One sentence, several hidden jobs'), goal(S, { glow: true }),
            S.text({ key: 'gn', x: 500, y: 200, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 15,
              html: '"<b class="c-yellow">near the Louvre</b>" → need restaurants · "<b class="c-yellow">for 2 … at 7pm</b>" → booking details · "<b class="c-purple">if it won\'t rain</b>" → a forecast and a decision · "<b class="c-green">book</b>" → a side effect · and the user expects a <b class="c-green">reply</b>.' })];
        }
      },
      {
        chapter: 'Decomposition',
        title: 'Five sub-tasks',
        text: '<p>The planner breaks the goal into five <span class="term">sub-tasks</span>:</p>' +
          '<ol><li><span class="c-yellow">get_weather</span> for Paris, tomorrow;</li><li><span class="c-yellow">search_restaurants</span> near the Louvre for 2 at 19:00;</li>' +
          '<li>a <span class="c-purple">check</span>: carry on only if no rain is expected;</li><li><span class="c-yellow">book_table</span> at the best result;</li><li>a <span class="c-purple">reply</span> to the user.</li></ol>' +
          '<p>Three are tool calls; two need judgement or writing, so they will use the LLM.</p>',
        scene: function (S) {
          return [title(S, 'The goal, decomposed'), goal(S)].concat(dag(S, { from: 'goal' }));
        }
      },
      {
        chapter: 'Decomposition',
        title: 'Dependencies form a graph',
        text: '<p>Arrows show <span class="term">dependency</span>: a step cannot start until the steps pointing at it are done.</p>' +
          '<ul><li>#3 (check) needs the forecast from #1.</li><li>#4 (book) needs a restaurant id from #2 <b>and</b> a "yes" from #3.</li><li>#5 (reply) needs #4\'s outcome (and #1, for the forecast — not drawn, to keep it readable).</li></ul>' +
          '<p>Boxes with one-way arrows and no cycles: a <span class="term">DAG</span>. Every plan with dependencies is one.</p>',
        scene: function (S) {
          return [title(S, 'Who needs whose result?'), goal(S)].concat(dag(S, { edges: true }));
        }
      },
      {
        chapter: 'Decomposition',
        title: 'Independent steps run together',
        text: '<p>Group the steps into <span class="term">waves</span>: a step joins the first wave after all its dependencies finish. Computed from the arrows, that gives ' + NWAVES + ' waves.</p>' +
          '<p>#1 and #2 depend on nothing, so they form wave 1 and run <b>in parallel</b>. The forecast and the restaurant search happen at the same time — something ReAct never did.</p>' +
          '<div class="note scale">With 10 independent lookups (prices from 10 sites, 10 files to read) running them as one wave is the difference between 1 round of waiting and 10. Systems like LLMCompiler are built around exactly this.</div>',
        scene: function (S) {
          return [title(S, NWAVES + ' waves — #1 and #2 run at the same time'), goal(S)].concat(dag(S, { edges: true, waves: true, hl: [1, 2], noDim: true }));
        }
      },
      {
        chapter: 'Decomposition',
        title: 'How big should a step be?',
        text: '<p>A good sub-task is <b>one tool call or one clear decision</b>, with inputs that are either known now or produced by an earlier step.</p>' +
          '<div class="note warn">Too coarse — "find and book a nice dinner" — is just the original goal again; the executor cannot run it. Too fine — "open an HTTP connection", "parse JSON" — is the tool\'s job, not the plan\'s. If a step cannot be checked off as done or failed, it is the wrong size.</div>',
        scene: function (S) {
          return [title(S, 'One tool call or one decision per step'), goal(S),
            S.box({ key: 'gz0', x: 180, y: 300, anchor: 'center', w: 270, h: 110, tone: 'red', size: 14, html: '<div><b>too coarse</b><br>"find and book a<br>nice dinner"</div>' }),
            S.box({ key: 'gz1', x: 500, y: 300, anchor: 'center', w: 270, h: 110, tone: 'green', size: 14, html: '<div><b>right size</b><br>book_table(r_101,<br>19:00, 2 people)</div>', glow: true }),
            S.box({ key: 'gz2', x: 820, y: 300, anchor: 'center', w: 270, h: 110, tone: 'red', size: 14, html: '<div><b>too fine</b><br>"open connection",<br>"encode the JSON body"</div>' }),
            S.text({ key: 'gzn', x: 500, y: 410, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'The test: can the executor run it, and can you tell afterwards whether it worked?' })];
        }
      },

      /* ====================== 3. The plan as data ====================== */
      {
        chapter: 'The plan as data',
        title: 'The planner writes JSON',
        text: '<p>The <span class="c-purple">planner</span> is one LLM call: the system prompt describes the tools and asks for a plan in a fixed JSON shape; the user message is the goal.</p>' +
          '<p>The output (left) is the DAG from the last chapter, written down. Each step has an <code>id</code>, and either a <code>tool</code> with <code>args</code>, a <code>check</code>, or a <code>reply</code>.</p>',
        scene: function (S) {
          return [title(S, 'The plan is a JSON document'), goal(S),
            S.code({ key: 'pj', x: 40, y: 124, w: 560, h: 330, title: 'planner output — plan v1', lang: 'json', code: PLAN_JSON, size: 12.5 }),
            S.box({ key: 'planner', x: 800, y: 210, anchor: 'center', w: 260, h: 70, tone: 'purple', bold: true, text: 'planner\n1 LLM call', glow: true }),
            S.arrow({ key: 'pja', from: 'planner@left', to: 'pj@right', tone: 'purple', flow: true, width: 2.5 }),
            S.text({ key: 'pjn', x: 800, y: 280, anchor: 'top', w: 290, cls: 'wrap center neutraltext', size: 13.5, text: 'The planner never runs anything. It only decides what should happen and in what order.' })];
        }
      },
      {
        chapter: 'The plan as data',
        title: 'Placeholders link the steps',
        text: '<p>How can step 4 name a restaurant before the search has run? It uses a <span class="term">placeholder</span>: <code>"$2[0].id"</code> means "the <code>id</code> of the first result of step 2". The executor fills it in when step 2 finishes.</p>' +
          '<p><code>"uses"</code> and <code>"after"</code> state the remaining dependencies explicitly. Together they are the arrows of the DAG — the executor computes the waves from them.</p>',
        scene: function (S) {
          return [title(S, '"$2[0].id" — fill in from step 2 later'), goal(S),
            S.code({ key: 'pj', x: 40, y: 124, w: 560, h: 330, title: 'planner output — plan v1', lang: 'json', code: PLAN_JSON, size: 12.5, hl: [7, 8, 9] }),
            S.token({ key: 'ph', x: 800, y: 190, anchor: 'center', tone: 'orange', size: 16, text: '"$2[0].id"' }),
            S.token({ key: 'ph2', x: 800, y: 340, anchor: 'center', tone: 'teal', size: 16, text: '"r_101"', sub: 'after step 2 has run' }),
            S.arrow({ key: 'pha', from: 'ph', to: 'ph2', tone: 'teal', label: 'executor substitutes' })];
        }
      },
      {
        chapter: 'The plan as data',
        title: 'Check the plan before running it',
        text: '<p>Because the plan is data, your code can <b>check it</b> before anything happens: does every tool exist? Does every reference point to an <i>earlier</i> step?</p>' +
          '<p>An LLM can write <code>"tool": "reserve_table"</code> when the tool is called <code>book_table</code>. Catch that here and send the error straight back to the planner, before any side effects.</p>' +
          '<div class="note key">A visible plan can be validated, shown to a human for approval, logged and replayed. A plan that lives only inside a ReAct agent\'s thoughts can do none of these.</div>',
        scene: function (S) {
          return [title(S, 'validate(plan) — before any side effects'), goal(S),
            S.code({ key: 'pj', x: 40, y: 124, w: 600, h: 230, title: 'validate.py', lang: 'py', code: VALIDATE, size: 12.5, hl: [4, 7] }),
            S.box({ key: 'vok', x: 820, y: 200, anchor: 'center', w: 260, h: 56, tone: 'green', mono: true, size: 13, text: 'plan v1: 5 steps ✓' }),
            S.box({ key: 'vbad', x: 820, y: 300, anchor: 'center', w: 260, h: 56, tone: 'red', mono: true, size: 13, text: 'unknown tool\nreserve_table ✗' }),
            S.text({ key: 'vn', x: 500, y: 400, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: 'Cheap, deterministic checks in code catch a whole class of LLM mistakes before they reach a real booking system.' })];
        }
      },
      {
        chapter: 'The plan as data',
        title: 'The plan on the board',
        text: '<p>The five steps move onto the board. From here on: <span class="c-purple">LLM calls</span> on the left, the <b>plan</b> in the middle, the <span class="c-teal">executor\'s results</span> on the right.</p>' +
          '<p>Counters so far: <b>1 LLM call</b> (the planner), <b>0 tool calls</b>. Card colours mean <span class="c-yellow">tool step</span> or <span class="c-purple">LLM step</span>; once a step runs it turns <span class="c-orange">orange</span>, then <span class="c-green">green</span> (done) or <span class="c-red">red</span> (failed).</p>',
        scene: function (S) {
          return [title(S, 'Plan v1, ready to run'), goal(S)].concat(board(S, { llm: 1, tools: 0, active: 'planner' }));
        }
      },

      /* ====================== 4. Executing (real forecast) ====================== */
      {
        chapter: 'Executing',
        title: 'Wave 1: two tools at once',
        text: '<p>The executor runs wave 1: <code>get_weather</code> and <code>search_restaurants</code> start <b>together</b> (both orange).</p>' +
          '<p>No LLM is involved. The arguments are already in the plan, so this is two ordinary function calls — in Python, for example, two tasks under <code>asyncio.gather</code>.</p>',
        code: 'weather, places = await asyncio.gather(\n    get_weather(city="Paris", date="tomorrow"),\n    search_restaurants(near="Louvre", party_size=2, time="19:00"))',
        scene: function (S) {
          return [title(S, 'Wave 1 · #1 and #2 in parallel'), goal(S)].concat(board(S, { llm: 1, tools: 2, st: { 1: 'run', 2: 'run' } }));
        }
      },
      {
        chapter: 'Executing',
        title: 'Results come back',
        text: '<p>Both return. The forecast is the course\'s toy result: <code>rain_prob ' + WEATHER.rain_prob + '</code>, <code>temp_c ' + WEATHER.temp_c + '</code>. The search finds <code>r_101</code> ' + esc(REST[0].name) + ' (' + REST[0].walk_min + ' min) and <code>r_202</code> ' + esc(REST[1].name) + ' (' + REST[1].walk_min + ' min).</p>' +
          '<p>Steps 1 and 2 turn green. The results are stored by step id, which is how <code>$2[0].id</code> will be resolved.</p>',
        scene: function (S) {
          return [title(S, 'Wave 1 done'), goal(S)].concat(board(S, { llm: 1, tools: 2, st: { 1: 'done', 2: 'done' }, res: { 1: R1, 2: R2 } }));
        }
      },
      {
        chapter: 'Executing',
        title: 'The checkpoint asks the replanner',
        text: '<p>Wave 2 is step 3, a <span class="term">checkpoint</span>. The executor cannot decide "will it rain?" on its own, so it calls the <span class="c-purple">replanner</span> with the goal, the plan and all results so far.</p>' +
          '<p>The replanner reads <code>rain_prob 0.8</code> against "if it won\'t rain" and concludes the condition <b>fails</b>. LLM calls: 2.</p>',
        scene: function (S) {
          return [title(S, 'Wave 2 · check: will it rain?'), goal(S)].concat(board(S, { llm: 2, tools: 2, active: 'replan', st: { 1: 'done', 2: 'done', 3: 'run' }, res: { 1: R1, 2: R2, 3: ['80% rain:\ncondition fails', 'red'] } }))
            .concat([S.arrow({ key: 'rpa', from: 'replan@right', to: 's3@left', tone: 'purple', flow: true })]);
        }
      },
      {
        chapter: 'Executing',
        title: 'Replan: drop the booking',
        text: '<p>The replanner does not just say "no". It returns a <b>revised plan</b> — plan v2 — for the remaining steps:</p>' +
          '<ul><li>#4 <code>book_table</code> is <span class="c-muted">removed</span> (dimmed): booking would break the user\'s condition;</li>' +
          '<li>#5 becomes "<span class="c-orange">tell the user it will probably rain; offer to book anyway or try another day</span>".</li></ul>' +
          '<p>Finished steps are kept as they are. Replanning only rewrites the future.</p>',
        scene: function (S) {
          return [title(S, 'Plan v2 — the rest of the plan is rewritten', 'orange'), goal(S)].concat(board(S, {
            llm: 2, tools: 2, active: 'replan', planTitle: 'plan v2', st: { 1: 'done', 2: 'done', 3: 'fail', 4: 'skip', 5: 'new' },
            text: { 4: ['4 · book_table', 'removed: condition failed'], 5: ['5 · reply  (LLM)', 'not booked: 80% rain; offer options'] },
            res: { 1: R1, 2: R2, 3: ['80% rain:\ncondition fails', 'red'] } }))
            .concat([S.arrow({ key: 'rpa', from: 'replan@right', to: 's5@left', tone: 'orange', flow: true })]);
        }
      },
      {
        chapter: 'Executing',
        title: 'The reply, and the bill',
        text: '<p>Step 5 runs: one LLM call writes <i>"I didn\'t book: there\'s an 80% chance of rain in Paris tomorrow (14 °C). Book anyway, or try another day?"</i></p>' +
          '<p>Totals: <b>3 LLM calls</b> (planner, replanner, reply) and <b>2 tool calls</b>. The ReAct agent did this case in 2 LLM calls and 1 tool call.</p>' +
          '<div class="note warn">Planning is not automatically cheaper. Here the search in wave 1 was wasted work — it ran in parallel <i>before</i> the forecast said no. The payoff is on long tasks, where most steps are tool calls that no longer need an LLM call each.</div>',
        scene: function (S) {
          return [title(S, 'Real forecast: 3 LLM calls, 2 tool calls', 'green'), goal(S)].concat(board(S, {
            llm: 3, tools: 2, planTitle: 'plan v2', st: { 1: 'done', 2: 'done', 3: 'fail', 4: 'skip', 5: 'done' },
            text: { 4: ['4 · book_table', 'removed: condition failed'], 5: ['5 · reply  (LLM)', 'not booked: 80% rain; offer options'] },
            res: { 1: R1, 2: R2, 3: ['80% rain:\ncondition fails', 'red'], 5: ['"I didn\'t book:\n80% rain …"', 'green'] } }));
        }
      },

      /* ====================== 5. Re-planning on failure ====================== */
      {
        chapter: 'When a step fails',
        title: 'Replay: a dry forecast',
        text: '<p>As in the ReAct lesson, replay the same plan with a "what if" forecast of <code>rain_prob 0.1</code>. (The course\'s real forecast is 0.8.)</p>' +
          '<p>Wave 1 is identical except for the number. At the checkpoint the replanner now answers "carry on" — plan v1 stands. That was still an LLM call: <b>2 so far</b>.</p>',
        scene: function (S) {
          return [title(S, 'What if: rain_prob = 0.1 → check passes'), goal(S)].concat(board(S, {
            llm: 2, tools: 2, active: 'replan', st: { 1: 'done', 2: 'done', 3: 'done' },
            res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'] } }));
        }
      },
      {
        chapter: 'When a step fails',
        title: 'book_table fails',
        text: '<p>Wave 3: the executor resolves <code>$2[0].id</code> → <code>"r_101"</code> and calls <code>book_table("r_101", "19:00", 2)</code>.</p>' +
          '<p>The booking system replies <code>{"error": "no_availability", "detail": "r_101 is fully booked at 19:00"}</code>. Step 4 turns <span class="c-red">red</span>.</p>' +
          '<p>Plans are made before the facts are known. Some will meet facts that break them; that is normal, not a bug.</p>',
        scene: function (S) {
          return [title(S, 'Wave 3 · book_table(r_101) → no availability', 'red'), goal(S)].concat(board(S, {
            llm: 2, tools: 3, st: { 1: 'done', 2: 'done', 3: 'done', 4: 'fail' },
            text: { 4: ['4 · book_table', 'r_101, 19:00, 2 people'] },
            res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'], 4: ['error:\nfully booked', 'red'] } }));
        }
      },
      {
        chapter: 'When a step fails',
        title: 'The executor does not improvise',
        text: '<p>The executor is plain code, and that is a feature: it does <b>not</b> guess what to do next. It stops and calls the <span class="c-purple">replanner</span> with three things — the goal, the plan with every result so far, and the error.</p>' +
          '<p>This is the division of labour: code for doing what was decided, the LLM for deciding what to do when the decision no longer holds.</p>',
        scene: function (S) {
          return [title(S, 'Failure → hand it back to the replanner'), goal(S)].concat(board(S, {
            llm: 3, tools: 3, active: 'replan', st: { 1: 'done', 2: 'done', 3: 'done', 4: 'fail' },
            text: { 4: ['4 · book_table', 'r_101, 19:00, 2 people'] },
            res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'], 4: ['error:\nfully booked', 'red'] } }))
            .concat([S.arrow({ key: 'rpa', from: 's4@left', to: 'replan@right', tone: 'red', flow: true, label: 'goal + plan + error' })]);
        }
      },
      {
        chapter: 'When a step fails',
        title: 'Repair only what broke',
        text: '<p>The replanner keeps everything the user asked for — 2 people, 7pm, near the Louvre, no rain — and changes the one thing that failed: the restaurant. Step 2 already found a second option, so the repaired plan (v2 of this run) is:</p>' +
          '<ul><li>#4′ <code>book_table("r_202", "19:00", 2)</code>;</li><li>#5 reply, unchanged.</li></ul>' +
          '<p>Steps 1–3 are not rerun. Their results are still valid, and redoing them would waste calls (and could change the forecast under it).</p>',
        scene: function (S) {
          return [title(S, 'Plan v2 — swap in r_202, keep the rest', 'orange'), goal(S)].concat(board(S, {
            llm: 3, tools: 3, active: 'replan', planTitle: 'plan v2', st: { 1: 'done', 2: 'done', 3: 'done', 4: 'new' },
            text: { 4: ['4\u2032 · book_table', 'r_202, 19:00, 2 people'] },
            res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'], 4: ['error:\nfully booked', 'red'] } }))
            .concat([S.arrow({ key: 'rpa', from: 'replan@right', to: 's4@left', tone: 'orange', flow: true })]);
        }
      },
      {
        chapter: 'When a step fails',
        title: 'Booked, with an honest reply',
        text: '<p>#4′ returns <code>{"status": "confirmed", "booking_id": "BK-7732"}</code>. #5 writes the reply — and mentions the substitution: <i>"Bistro Lumière was full at 7pm, so I booked Chez Marcel (7 min from the Louvre), ref BK-7732."</i></p>' +
          '<p>Totals: <b>4 LLM calls</b> (planner, check, repair, reply) and <b>4 tool calls</b>.</p>' +
          '<div class="note">Telling the user what changed matters. The plan was repaired on their behalf; they should not discover the different restaurant at the door.</div>',
        scene: function (S) {
          return [title(S, 'Dry day with a failure: 4 LLM calls, 4 tool calls', 'green'), goal(S)].concat(board(S, {
            llm: 4, tools: 4, planTitle: 'plan v2', st: { 1: 'done', 2: 'done', 3: 'done', 4: 'done', 5: 'done' },
            text: { 4: ['4\u2032 · book_table', 'r_202, 19:00, 2 people'] },
            res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'], 4: ['confirmed\nBK-7732', 'green'], 5: ['"…full, so I booked\nChez Marcel"', 'green'] } }));
        }
      },
      {
        chapter: 'When a step fails',
        title: 'Try it: which restaurants have a table?',
        text: '<p>Tick which restaurants still have a table at 19:00 (dry forecast). The board shows what the executor and replanner do in each case.</p>' +
          '<p>Note the last case. With both full, the only ways forward break a constraint the user stated (a different time or area). A good replanner <b>asks</b> instead of deciding that for them.</p>' +
          '<div class="note key">Re-planning is bounded: <code>max_replans</code> caps how many repairs are tried, just like <code>max_steps</code> in ReAct, and the fallback is always "hand it to the human".</div>',
        scene: function (S, ctx) {
          var a101 = ctx.state.a101 == null ? false : ctx.state.a101;
          var a202 = ctx.state.a202 == null ? true : ctx.state.a202;
          var oc = outcome(a101, a202);
          var st = { 1: 'done', 2: 'done', 3: 'done', 4: oc.rows[4][0], 5: oc.rows[5] };
          return [title(S, oc.msg, a101 ? 'green' : a202 ? 'orange' : 'red'),
            S.html({ key: 'ui', x: 300, y: 60, w: 400, h: 44, html:
              '<label style="font-size:13.5px;font-weight:600;margin-right:22px"><input type="checkbox" id="c101"> r_101 has a table</label>' +
              '<label style="font-size:13.5px;font-weight:600"><input type="checkbox" id="c202"> r_202 has a table</label>' })]
            .concat(board(S, {
              llm: oc.llm, tools: oc.tools, planTitle: 'plan v' + (1 + oc.replans), st: st,
              text: { 4: oc.rows[4][1], 5: ['5 · reply  (LLM)', a101 || a202 ? 'uses #1 and #4' : 'skipped: waiting for the user'] },
              res: { 1: R1D, 2: R2, 3: ['10% rain:\ncarry on', 'green'], 4: oc.r4 } }));
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui'); if (!el) return;
          var c1 = el.querySelector('#c101'), c2 = el.querySelector('#c202');
          c1.checked = ctx.state.a101 == null ? false : ctx.state.a101;
          c2.checked = ctx.state.a202 == null ? true : ctx.state.a202;
          function on() { ctx.state.a101 = c1.checked; ctx.state.a202 = c2.checked; ctx.refresh(); }
          c1.addEventListener('change', on); c2.addEventListener('change', on);
          return function () { c1.removeEventListener('change', on); c2.removeEventListener('change', on); };
        }
      },

      /* ====================== 6. In practice ====================== */
      {
        chapter: 'In practice',
        title: 'ReAct or plan-and-execute?',
        text: '<p>Neither wins everywhere. The deciding question is <b>how much you can know up front</b>.</p>' +
          '<ul><li>Exploratory tasks ("why is this test failing?") — the next step depends on what you just saw. ReAct fits.</li>' +
          '<li>Structured tasks with many tool steps ("collect prices from 12 suppliers and compare") — the shape is known. Plan-and-execute fits: parallel, auditable, fewer LLM calls.</li></ul>' +
          '<p>Most production agents mix them: a plan for the overall shape, and a small ReAct loop inside a step when that step needs exploring.</p>',
        scene: function (S) {
          var rows = [
            ['decides', 'one step at a time', 'all steps up front'],
            ['LLM calls', 'one per step', 'plan + checks + repairs'],
            ['parallel tools', 'no', 'yes, by wave'],
            ['adapts to surprises', 'every step', 'at checks and failures'],
            ['plan visible / checkable', 'no — inside thoughts', 'yes — it is data']
          ];
          var out = [title(S, 'Two loops, different strengths'),
            S.text({ key: 'th1', x: 500, y: 90, anchor: 'center', text: 'ReAct', size: 16, bold: true, tone: 'purple' }),
            S.text({ key: 'th2', x: 790, y: 90, anchor: 'center', text: 'plan-and-execute', size: 16, bold: true, tone: 'orange' })];
          rows.forEach(function (r, i) {
            var y = 160 + i * 82;
            out.push(S.text({ key: 'tr' + i, x: 70, y: y, anchor: 'left', text: r[0], size: 15, bold: true, tone: 'neutral' }));
            out.push(S.box({ key: 'ta' + i, x: 500, y: y, anchor: 'center', w: 260, h: 54, tone: 'purple', size: 14, text: r[1] }));
            out.push(S.box({ key: 'tb' + i, x: 790, y: y, anchor: 'center', w: 260, h: 54, tone: 'orange', size: 14, text: r[2] }));
          });
          return out;
        }
      },
      {
        chapter: 'In practice',
        title: 'The planner in code',
        text: '<p>The planner is a single request with <b>structured output</b>: <code>output_config.format</code> holds a JSON Schema for the plan, so the reply is guaranteed to parse into that shape. Then <code>validate()</code> checks what a schema cannot — that the tools exist and references point backwards.</p>' +
          '<p>The tool list goes into the system prompt as descriptions. The planner does not call tools; it only needs to know what exists.</p>',
        scene: function (S) {
          return [title(S, 'planner.py — goal in, validated plan out'),
            S.code({ key: 'cd', x: 60, y: 70, w: 880, h: 330, title: 'planner.py', lang: 'py', code: PLANNER, size: 13.5, hl: [8, 9, 13] }),
            S.text({ key: 'cdn', x: 500, y: 420, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: 'Schema = the shape is right. validate() = the content makes sense. You want both before a single tool runs.' })];
        }
      },
      {
        chapter: 'In practice',
        title: 'The executor and the replan loop',
        text: '<p>The executor runs wave by wave. Tool steps are plain calls (line 6, no LLM). A check step calls the replanner (line 9); a <code>ToolError</code> also goes to the replanner (line 15). Either way the loop continues with the new plan, keeping <code>results</code> from finished steps.</p>' +
          '<p><code>max_replans</code> bounds the repairs, and the last line is the honest fallback: hand it to the user.</p>',
        scene: function (S) {
          return [title(S, 'executor.py — plan, run, repair, repeat'),
            S.code({ key: 'cd', x: 60, y: 66, w: 880, h: 400, title: 'executor.py', lang: 'py', code: EXEC, size: 13.5, hl: [6, 9, 15, 16] })];
        }
      },
      {
        chapter: 'In practice',
        title: 'Variations you will meet',
        text: '<ul><li><b>ReWOO</b> (Reasoning WithOut Observation): plan once with placeholders like <code>#E1</code>, run every tool, then one final LLM call. No replanning, so very few LLM calls.</li>' +
          '<li><b>LLMCompiler</b>: the planner emits a DAG and a scheduler streams independent calls in parallel — the waves from chapter 2.</li>' +
          '<li><b>Hierarchical planning</b>: a top-level plan whose steps are themselves goals for a sub-agent (lesson 7, multi-agent systems).</li>' +
          '<li><b>To-do lists in context</b>: coding agents keep a checklist as a tool the model updates, ticking items off and adding new ones as it learns — planning and ReAct in one loop.</li></ul>',
        scene: function (S) {
          var v = [['ReWOO', 'plan once, no replan\nfewest LLM calls', 'v0'], ['LLMCompiler', 'DAG + parallel\nscheduler', 'v1'], ['hierarchical', 'steps are goals\nfor sub-agents', 'v2'], ['to-do list', 'a living plan the\nagent edits', 'v3']];
          var out = [title(S, 'Same idea, different trade-offs')];
          v.forEach(function (c, i) {
            var x = 140 + i * 240;
            out.push(S.box({ key: c[2], x: x, y: 290, anchor: 'center', w: 210, h: 130, tone: i === 3 ? 'green' : 'orange', size: 14, html: '<div><b style="font-size:17px">' + c[0] + '</b><br><br>' + c[1].replace('\n', '<br>') + '</div>' }));
          });
          out.push(S.text({ key: 'vn', x: 500, y: 410, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: 'They differ in one question: when, and how often, is the LLM allowed to change the plan?' }));
          return out;
        }
      },
      {
        chapter: 'In practice',
        title: 'Plans in real agents',
        text: '<p>In practice the plan is often kept <b>in the context window</b> as a short checklist the model rewrites as it goes:</p>' +
          '<p><code>[✓] get forecast &nbsp; [✓] find restaurants &nbsp; [✗] book r_101 &nbsp; [ ] book r_202 &nbsp; [ ] reply</code></p>' +
          '<p>That keeps the goal in view on long runs (fixing myopia), gives the human something to read and approve, and costs only a few tokens.</p>' +
          '<div class="note scale">Agents that run for hours — refactoring a codebase, doing a research report — rely on this: a plan of 20–50 items, revised dozens of times, with most of the actual work done in small ReAct loops under each item.</div>',
        scene: function (S) {
          var items = [['✓', 'get the forecast for Paris, tomorrow', 'green'], ['✓', 'find restaurants near the Louvre', 'green'], ['✓', 'check: no rain expected', 'green'], ['✗', 'book r_101 at 19:00 — fully booked', 'red'], ['✓', 'book r_202 at 19:00 — BK-7732', 'green'], ['…', 'reply to the user, mention the swap', 'orange']];
          var out = [title(S, 'The plan as a living checklist'), goal(S)];
          items.forEach(function (it, i) {
            out.push(S.box({ key: 'td' + i, x: 500, y: 150 + i * 66, anchor: 'top', w: 560, h: 50, tone: it[2], size: 15, glow: i === 5, html: '<div style="text-align:left;width:100%"><b>[' + it[0] + ']</b>&nbsp;&nbsp;' + it[1] + '</div>' }));
          });
          return out;
        }
      }
    ],

    summary: [
      '<b>Plan-and-execute</b>: one LLM call writes the whole plan, plain code runs it, and the LLM is called again only at checkpoints and failures.',
      '<b>Decomposition</b> turns the goal into sub-tasks of the right size — one tool call or one decision — linked by dependencies into a <b>DAG</b>.',
      'Steps with no unfinished dependencies form a <b>wave</b> and run in parallel (weather and restaurant search together).',
      'The plan is <b>data</b> (JSON with placeholders like <code>$2[0].id</code>), so it can be validated, shown, logged and approved before anything runs.',
      '<b>Replanning</b> rewrites only the future: 80% rain removed the booking; a full restaurant was swapped for the next option; when no option fits the constraints, ask the user.',
      'Planning is not free (3 LLM calls vs ReAct\'s 2 on the rainy run); it pays off on long, structured tasks. Real agents mix both.'
    ],

    quiz: [
      {
        q: 'Why can <code>get_weather</code> and <code>search_restaurants</code> run at the same time, but <code>book_table</code> cannot join them?',
        options: ['book_table is slower', 'book_table depends on a restaurant id from search and on the rain check, so it must wait for both', 'Only two tools can run at once', 'The planner forgot to mark it parallel'],
        answer: 1,
        why: 'Steps 1 and 2 depend on nothing, so they share wave 1. Step 4 needs <code>$2[0].id</code> and the "yes" from step 3 — it can only start once both are finished.'
      },
      {
        q: 'In the plan, step 4 has <code>"restaurant_id": "$2[0].id"</code>. What is that?',
        options: ['A bug: the planner should have written a real id', 'A placeholder the executor fills in with the first result\'s id from step 2, once step 2 has run', 'An instruction for the LLM to search again', 'A variable that the booking API understands'],
        answer: 1,
        why: 'The planner writes the plan before any tool has run, so it cannot know the id yet. Placeholders let later steps refer to earlier results; the executor substitutes them at run time.'
      },
      {
        q: 'On the dry day, <code>book_table("r_101")</code> fails. What does a good plan-and-execute agent do?',
        options: ['Rerun the whole plan from step 1', 'Have the executor try a random other restaurant', 'Send the goal, the plan with its results, and the error to the replanner, which rewrites only the remaining steps', 'Report failure to the user immediately'],
        answer: 2,
        why: 'Finished results (forecast, search) are still valid, so they are kept. The replanner repairs the future — here, booking r_202 — while keeping the user\'s constraints.'
      },
      {
        q: 'On the rainy run, plan-and-execute used 3 LLM calls; ReAct used 2. What does that tell you?',
        options: ['Plan-and-execute is always worse', 'Planning has overhead; it pays off on longer, structured tasks where many tool steps no longer each need an LLM call', 'ReAct cannot handle conditions', 'The counts are the same in practice'],
        answer: 1,
        why: 'The planner and checkpoint calls are fixed overhead, and speculative parallel work (the search) can be wasted. With many tool steps, the executor saves one LLM call per step and the trade reverses.'
      },
      {
        q: 'Both restaurants are fully booked at 19:00. Why should the replanner ask the user instead of booking 19:30?',
        options: ['Because the API only allows one retry', 'Because changing the time breaks a constraint the user stated; that choice belongs to the user', 'Because max_steps has been reached', 'Because the replanner cannot call tools'],
        answer: 1,
        why: 'Repairs should keep the user\'s explicit constraints. When none of the remaining options does, the honest fallback is to ask rather than to silently change what the user asked for.'
      }
    ]
  });
})();
