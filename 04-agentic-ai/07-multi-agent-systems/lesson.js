/* Multi-Agent Systems
   Running task (shared with the rest of section 04):
   "Book a table for 2 near the Louvre tomorrow at 7pm if it won't rain."
   Every token count and latency below is computed from the inputs at the top,
   so the steps cannot disagree with each other. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the data                                                            */
  /* ------------------------------------------------------------------ */
  var TASK = 'Book a table for 2 near the Louvre tomorrow at 7pm if it won’t rain.';
  var WEATHER = '{"city":"Paris","date":"tomorrow","rain_prob":0.8,"temp_c":14}';
  var RAIN = 0.8;
  var THRESH = 0.5;                       /* "won't rain" means rain_prob < 0.5 */
  var REST = [
    { id: 'r_42', name: 'Bistro Rivoli', walk: 3 },
    { id: 'r_17', name: 'Café Lumière', walk: 6 },
    { id: 'r_08', name: 'Chez Margot', walk: 9 }
  ];

  /* token sizes of each piece of every context window (toy, but consistent) */
  var TK = {
    /* single agent */
    sSys: 400, sTools: 4 * 150, user: 25, sCalls: 60, wRes: 30, rRes: 180, sFinal: 70,
    /* orchestrator */
    oSys: 500, oTool: 120, oCalls: 90, oFinal: 70,
    /* weather sub-agent */
    wSys: 250, wTool: 150, wBrief: 40, wCall: 30, wRep: 25,
    /* restaurant sub-agent */
    rSys: 250, rTool: 180, rBrief: 50, rCall: 35, rRep: 60
  };
  function sum(a) { return a.reduce(function (s, v) { return s + v; }, 0); }

  /* single agent: two LLM calls; each call re-reads the whole context */
  var S1 = TK.sSys + TK.sTools + TK.user;                         /* call 1 input */
  var S2 = S1 + TK.sCalls + TK.wRes + TK.rRes;                    /* call 2 input */
  var SINGLE_IN = S1 + S2;
  /* multi-agent: six LLM calls */
  var O1 = TK.oSys + TK.oTool + TK.user;
  var W1 = TK.wSys + TK.wTool + TK.wBrief;
  var W2 = W1 + TK.wCall + TK.wRes;
  var R1 = TK.rSys + TK.rTool + TK.rBrief;
  var R2 = R1 + TK.rCall + TK.rRes;
  var O2 = O1 + TK.oCalls + TK.wRep + TK.rRep;
  var MULTI_IN = O1 + W1 + W2 + R1 + R2 + O2;

  /* latency: every LLM call 1.0 s, tools as below */
  var LLM = 1.0, T_W = 0.3, T_R = 0.8;
  var LAT_W = LLM + T_W + LLM;                                   /* weather agent */
  var LAT_R = LLM + T_R + LLM;                                   /* restaurant agent */
  var LAT_SEQ = LLM + LAT_W + LAT_R + LLM;
  var LAT_PAR = LLM + Math.max(LAT_W, LAT_R) + LLM;
  var LAT_SINGLE = LLM + Math.max(T_W, T_R) + LLM;

  /* the big concierge and the research example */
  var BIG_TOOLS = 30, BIG_SCHEMA = 250, BIG_SCHEMAS = BIG_TOOLS * BIG_SCHEMA;
  var READ = 30000, NREAD = 3, SUMMARY = 300;
  var RESEARCH_SINGLE = 1000 + NREAD * READ;                     /* system + all pages */
  var RESEARCH_ORCH = 1000 + NREAD * SUMMARY;

  function f1(v) { return v.toFixed(1); }
  function n(v) { return v.toLocaleString('en-US'); }

  /* ------------------------------------------------------------------ */
  /* shared drawing helpers                                              */
  /* ------------------------------------------------------------------ */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function foot(t, y) {
    return LV.S.text({ key: 'foot', x: 500, y: y || 512, anchor: 'top', w: 880, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function taskStrip(o) {
    o = o || {};
    return LV.S.box({ key: 'task', x: 500, y: 66, anchor: 'top', w: 720, h: 38, text: TASK, tone: 'accent', size: 14.5, bold: true, dim: o.dim });
  }

  /* the team diagram. `s` maps keys -> overrides; `left` squeezes it into the left 58% */
  var POS = {
    full: {
      orch: [500, 172], wA: [190, 300], rA: [500, 300], bA: [810, 300],
      tW: [190, 420], tR: [500, 420], tB: [810, 420]
    },
    left: {
      orch: [290, 172], wA: [110, 300], rA: [290, 300], bA: [470, 300],
      tW: [110, 420], tR: [290, 420], tB: [470, 420]
    }
  };
  var LABEL = {
    orch: 'orchestrator', wA: 'weather agent', rA: 'restaurant agent', bA: 'booking agent',
    tW: 'get_weather', tR: 'search_restaurants', tB: 'book_table'
  };
  function team(s, layout) {
    var S = LV.S, P = POS[layout || 'full'], narrow = layout === 'left';
    s = s || {};
    function o(k, prop, d) { return s[k] && s[k][prop] != null ? s[k][prop] : d; }
    var out = [];
    out.push(S.box({
      key: 'orch', x: P.orch[0], y: P.orch[1], anchor: 'center', w: narrow ? 200 : 240, h: 62,
      text: o('orch', 'text', LABEL.orch), tone: o('orch', 'tone', 'purple'), bold: true, size: 16,
      dim: o('orch', 'dim', false), glow: o('orch', 'glow', false), sub: o('orch', 'sub', null)
    }));
    ['wA', 'rA', 'bA'].forEach(function (k) {
      out.push(S.box({
        key: k, x: P[k][0], y: P[k][1], anchor: 'center', w: narrow ? 160 : 210, h: 56,
        text: o(k, 'text', LABEL[k]), tone: o(k, 'tone', 'purple'), bold: true, size: narrow ? 13.5 : 15,
        dim: o(k, 'dim', false), glow: o(k, 'glow', false), pulse: o(k, 'pulse', false)
      }));
    });
    ['tW', 'tR', 'tB'].forEach(function (k) {
      out.push(S.box({
        key: k, x: P[k][0], y: P[k][1], anchor: 'center', w: narrow ? 172 : 200, h: 40,
        text: LABEL[k] + '()', tone: o(k, 'tone', 'yellow'), mono: true, size: narrow ? 12.5 : 14,
        dim: o(k, 'dim', false), glow: o(k, 'glow', false)
      }));
    });
    var A = s.arrows || {};
    [['dW', 'orch', 'wA'], ['dR', 'orch', 'rA'], ['dB', 'orch', 'bA']].forEach(function (a) {
      var st = A[a[0]] || {};
      out.push(S.arrow({ key: a[0], from: a[1] + '@bottom', to: a[2] + '@top', tone: st.tone || 'muted', flow: !!st.flow, dashed: st.dashed, width: st.width || 2, label: st.label, labelDx: st.labelDx, labelDy: st.labelDy, opacity: st.dim ? 0.3 : 1 }));
    });
    [['uW', 'wA', 'tW'], ['uR', 'rA', 'tR'], ['uB', 'bA', 'tB']].forEach(function (a) {
      var st = A[a[0]] || {};
      out.push(S.arrow({ key: a[0], from: a[1] + '@bottom', to: a[2] + '@top', tone: st.tone || 'muted', flow: !!st.flow, dashed: st.dashed, width: st.width || 2, both: true, opacity: st.dim ? 0.3 : 1 }));
    });
    return out;
  }

  /* a context window drawn as a stack of message chips */
  function ctxStack(key, x, y, w, items, ttl, tone, total) {
    var S = LV.S, out = [], h = 30, gap = 6;
    var H = items.length * (h + gap) + 44 + (total ? 30 : 0);
    out.push(S.region({ key: key, x: x, y: y, w: w, h: H, title: ttl, tone: tone || 'neutral' }));
    items.forEach(function (it, i) {
      out.push(S.box({
        key: key + '.' + (it.k || i), x: x + 12, y: y + 30 + i * (h + gap), w: w - 24, h: h,
        text: it.t + '   ' + n(it.n) + ' tok', tone: it.tone || 'neutral', size: 13, mono: true,
        glow: !!it.glow, dim: !!it.dim, delay: it.delay
      }));
    });
    if (total) {
      out.push(S.text({ key: key + '.tot', x: x + w / 2, y: y + 30 + items.length * (h + gap) + 4, anchor: 'top', text: total, size: 13.5, bold: true, tone: 'neutral' }));
    }
    return out;
  }

  function orchCtx(stage) {
    var it = [
      { k: 'sys', t: 'system prompt', n: TK.oSys, tone: 'purple' },
      { k: 'tool', t: 'delegate() schema', n: TK.oTool, tone: 'yellow' },
      { k: 'user', t: 'user task', n: TK.user, tone: 'accent' }
    ];
    if (stage >= 1) it.push({ k: 'calls', t: '2 × delegate(...)', n: TK.oCalls, tone: 'orange' });
    if (stage >= 2) {
      it.push({ k: 'wrep', t: 'weather report', n: TK.wRep, tone: 'green', glow: stage === 2 });
      it.push({ k: 'rrep', t: 'restaurant report', n: TK.rRep, tone: 'green', glow: stage === 2 });
    }
    var tot = sum(it.map(function (v) { return v.n; }));
    return ctxStack('octx', 600, 120, 370, it, 'orchestrator’s context window', 'purple', 'next call reads ' + n(tot) + ' tokens');
  }

  /* ------------------------------------------------------------------ */
  /* pattern mini-diagrams (chapter "Other shapes"): keys pa..pe reused  */
  /* ------------------------------------------------------------------ */
  function patBox(key, x, y, text, tone, extra) {
    var p = { key: key, x: x, y: y, anchor: 'center', w: 180, h: 56, text: text, tone: tone, bold: true, size: 14.5 };
    for (var k in (extra || {})) p[k] = extra[k];
    return LV.S.box(p);
  }

  /* ------------------------------------------------------------------ */
  /* the lesson                                                          */
  /* ------------------------------------------------------------------ */
  LV.create({
    glossary: {
      'agent': 'An LLM running in a loop: it reads its context, either answers or calls a tool, sees the result, and repeats until it is done.',
      'multi-agent system': 'Several agents, each with its own prompt, tools and context window, that cooperate on one goal by passing messages to each other.',
      'orchestrator': 'The agent that owns the user’s goal. It splits the goal into sub-tasks, hands them to other agents, and combines what comes back.',
      'sub-agent': 'An agent that is started by another agent to do one sub-task. It has its own fresh context and returns only a short report.',
      'context window': 'Everything the model can see on one call: system prompt, tool schemas, messages and tool results. Measured in tokens, with a hard limit.',
      'tool schema': 'The JSON description of a tool (name, purpose, arguments) that is placed in the context so the model knows the tool exists and how to call it.',
      'brief': 'The task message an orchestrator writes for a sub-agent. The sub-agent sees nothing else from the conversation, so the brief must be self-contained.',
      'context isolation': 'Keeping each agent’s working material (long tool results, failed attempts) inside its own context, so other agents only see the summary.',
      'fan-out': 'Starting several independent sub-tasks at the same time instead of one after another.',
      'fan-in': 'Collecting the results of parallel sub-tasks back into one place before deciding what to do next.',
      'hand-off': 'One agent transfers the whole conversation, and control, to another agent. The first agent is no longer involved.',
      'critic': 'An agent whose only job is to review another agent’s output against criteria and send back specific feedback.',
      'side effect': 'An action that changes the world outside the model — a booking, a payment, an email — and cannot simply be undone by trying again.'
    },

    steps: [
      /* ============================ 1. one agent, many jobs ============================ */
      {
        chapter: 'One agent, many jobs',
        title: 'The task, and one agent with four tools',
        text: '<p>This is the running task of the section: <span class="c-accent">' + TASK + '</span></p>' +
          '<p>In the earlier lessons one <span class="term">agent</span> solved it. One model, one loop, four ' +
          '<span class="c-yellow">tools</span> it can call. That is the baseline this lesson measures everything against.</p>' +
          '<p>A <span class="term">multi-agent system</span> replaces that one agent with a small team. Before building one, we need to ' +
          'be honest about when that is worth it — because for this task, it is not.</p>',
        scene: function (S) {
          return [
            title('One agent, one loop, four tools'),
            taskStrip(),
            S.box({ key: 'single', x: 500, y: 200, anchor: 'center', w: 240, h: 66, text: 'single agent', tone: 'purple', bold: true, size: 17, sub: 'one context window' }),
            S.box({ key: 'st0', x: 140, y: 380, anchor: 'center', w: 190, h: 42, text: 'get_weather()', tone: 'yellow', mono: true, size: 14 }),
            S.box({ key: 'st1', x: 380, y: 380, anchor: 'center', w: 220, h: 42, text: 'search_restaurants()', tone: 'yellow', mono: true, size: 14 }),
            S.box({ key: 'st2', x: 620, y: 380, anchor: 'center', w: 190, h: 42, text: 'book_table()', tone: 'yellow', mono: true, size: 14 }),
            S.box({ key: 'st3', x: 860, y: 380, anchor: 'center', w: 190, h: 42, text: 'calculator()', tone: 'yellow', mono: true, size: 14 }),
            S.arrow({ key: 'sa0', from: 'single@bottom', to: 'st0@top', tone: 'muted', both: true }),
            S.arrow({ key: 'sa1', from: 'single@bottom', to: 'st1@top', tone: 'muted', both: true }),
            S.arrow({ key: 'sa2', from: 'single@bottom', to: 'st2@top', tone: 'muted', both: true }),
            S.arrow({ key: 'sa3', from: 'single@bottom', to: 'st3@top', tone: 'muted', both: true }),
            foot('The agent sees the task, the four tool schemas and every tool result in a single context window, and decides every step itself.')
          ];
        }
      },
      {
        chapter: 'One agent, many jobs',
        title: 'For this task, one agent is enough',
        text: '<p>Here is the single agent’s whole run. On its first call it asks for <code>get_weather</code> and ' +
          '<code>search_restaurants</code> together (one model turn can contain several tool calls). On its second call it reads ' +
          '<code>rain_prob: 0.8</code>, sees that it <i>will</i> probably rain, and does not book.</p>' +
          '<p>Two model calls. Each call re-reads the whole <span class="term">context window</span>: <b>' + n(S1) + '</b> tokens, then <b>' +
          n(S2) + '</b>. Total: <b>' + n(SINGLE_IN) + '</b> input tokens and about <b>' + f1(LAT_SINGLE) + ' s</b>.</p>' +
          '<div class="note key">Keep these two numbers. At the end of the lesson we will put the multi-agent version next to them.</div>',
        deeper: '<p>Where the numbers come from: system prompt ' + TK.sSys + ' + four tool schemas at 150 each (' + TK.sTools + ') + the user message ' + TK.user +
          ' = ' + n(S1) + '. The second call adds the two tool calls (' + TK.sCalls + '), the weather result (' + TK.wRes + ') and three restaurants (' + TK.rRes +
          '), giving ' + n(S2) + '. Latency assumes 1.0 s per model call and runs the two tools in parallel, so the slower one (' + T_R + ' s) counts.</p>',
        scene: function (S) {
          return [
            title('The single-agent run: 2 model calls'),
            taskStrip({ dim: true }),
            S.box({ key: 'single', x: 500, y: 200, anchor: 'center', w: 240, h: 66, text: 'single agent', tone: 'purple', bold: true, size: 17, sub: 'one context window', glow: true }),
            S.box({ key: 'st0', x: 140, y: 380, anchor: 'center', w: 190, h: 42, text: 'get_weather()', tone: 'yellow', mono: true, size: 14, glow: true }),
            S.box({ key: 'st1', x: 380, y: 380, anchor: 'center', w: 220, h: 42, text: 'search_restaurants()', tone: 'yellow', mono: true, size: 14, glow: true }),
            S.box({ key: 'st2', x: 620, y: 380, anchor: 'center', w: 190, h: 42, text: 'book_table()', tone: 'yellow', mono: true, size: 14, dim: true }),
            S.box({ key: 'st3', x: 860, y: 380, anchor: 'center', w: 190, h: 42, text: 'calculator()', tone: 'yellow', mono: true, size: 14, dim: true }),
            S.arrow({ key: 'sa0', from: 'single@bottom', to: 'st0@top', tone: 'orange', both: true, flow: true, width: 2.5 }),
            S.arrow({ key: 'sa1', from: 'single@bottom', to: 'st1@top', tone: 'orange', both: true, flow: true, width: 2.5 }),
            S.arrow({ key: 'sa2', from: 'single@bottom', to: 'st2@top', tone: 'muted', both: true, opacity: 0.3 }),
            S.arrow({ key: 'sa3', from: 'single@bottom', to: 'st3@top', tone: 'muted', both: true, opacity: 0.3 }),
            S.box({ key: 'sstat', x: 500, y: 478, anchor: 'top', w: 560, h: 46, text: '2 calls  ·  ' + n(S1) + ' + ' + n(S2) + ' = ' + n(SINGLE_IN) + ' tokens  ·  ~' + f1(LAT_SINGLE) + ' s', tone: 'green', mono: true, size: 15, bold: true, label: 'cost of the single agent' })
          ];
        }
      },
      {
        chapter: 'One agent, many jobs',
        title: 'Scale it up and the one context gets crowded',
        text: '<p>Now imagine the same agent is a full travel concierge: weather, maps, restaurants, bookings, flights, hotels, calendar, email, ' +
          'payments… <b>' + BIG_TOOLS + ' tools</b>.</p>' +
          '<p>Each <span class="term">tool schema</span> is about ' + BIG_SCHEMA + ' tokens, so <b>' + BIG_TOOLS + ' × ' + BIG_SCHEMA + ' = ' + n(BIG_SCHEMAS) +
          ' tokens</b> of tool descriptions are re-read on <i>every</i> call, before the model has looked at a single word of the task.</p>' +
          '<p>Worse than the cost: with 30 options the model picks the wrong tool more often, and every long tool result it has ever seen stays in its context, ' +
          'competing for attention with the part that matters.</p>',
        scene: function (S) {
          var out = [title('One agent, ' + BIG_TOOLS + ' tools: ' + n(BIG_SCHEMAS) + ' tokens of schemas per call'), taskStrip({ dim: true })];
          out.push(S.box({ key: 'single', x: 500, y: 160, anchor: 'center', w: 240, h: 66, text: 'single agent', tone: 'purple', bold: true, size: 17, sub: 'one context window' }));
          var names = ['weather', 'dining', 'book', 'calc', 'maps', 'transit', 'flights', 'hotels', 'calendar', 'email', 'sms', 'pay', 'refund', 'currency', 'translate',
            'reviews', 'events', 'museums', 'tickets', 'taxi', 'car hire', 'visa', 'insurance', 'contacts', 'notes', 'files', 'search', 'news', 'loyalty', 'support'];
          for (var i = 0; i < BIG_TOOLS; i++) {
            var r = Math.floor(i / 10), c = i % 10;
            out.push(S.box({ key: 'bt' + i, x: 95 + c * 90, y: 268 + r * 54, anchor: 'center', w: 82, h: 40, text: names[i], tone: 'yellow', size: 12, mono: true, delay: i * 18, dim: i < 4 ? false : false }));
          }
          out.push(foot('Every one of these tool schemas sits in the same context window as the task, the plan and every tool result so far. More tools means more tokens per call and more ways to pick the wrong one.', 450));
          return out;
        }
      },
      {
        chapter: 'One agent, many jobs',
        title: 'Three reasons to split the work',
        text: '<p>Multi-agent systems exist to relieve three specific pressures on a single agent:</p>' +
          '<ul><li><b class="c-orange">Context.</b> Each agent sees only the tools and material for its own job, so no single context window overflows.</li>' +
          '<li><b class="c-orange">Specialisation.</b> Each agent gets its own system prompt, its own small tool set, even its own permissions — the booking agent can spend money, the weather agent cannot.</li>' +
          '<li><b class="c-orange">Parallelism.</b> Independent sub-tasks can run at the same time.</li></ul>' +
          '<div class="note analogy">A restaurant kitchen. The head chef does not cook every dish. They read the order, call out tasks to the grill, the sauce and the pastry stations, and check each plate before it leaves. Each station has its own tools and only needs to know its own part of the order.</div>',
        scene: function (S) {
          return [
            title('Why split one agent into several'),
            S.box({ key: 'why0', x: 190, y: 250, anchor: 'center', w: 260, h: 120, text: 'Context\n\neach agent sees only\nwhat its job needs', tone: 'orange', size: 15 }),
            S.box({ key: 'why1', x: 500, y: 250, anchor: 'center', w: 260, h: 120, text: 'Specialisation\n\nown prompt, own tools,\nown permissions', tone: 'orange', size: 15 }),
            S.box({ key: 'why2', x: 810, y: 250, anchor: 'center', w: 260, h: 120, text: 'Parallelism\n\nindependent sub-tasks\nrun at the same time', tone: 'orange', size: 15 }),
            S.box({ key: 'why3', x: 500, y: 420, anchor: 'center', w: 560, h: 56, text: 'The price: more model calls, more tokens, more ways to fail', tone: 'red', size: 15, bold: true }),
            foot('Hold on to the red box. A multi-agent system is a trade, not an upgrade.', 480)
          ];
        }
      },

      /* ============================ 2. orchestrator and workers ============================ */
      {
        chapter: 'Orchestrator & workers',
        title: 'Meet the team',
        text: '<p>The most common shape is <b>orchestrator–workers</b>.</p>' +
          '<p>The <span class="term">orchestrator</span> (top) owns the user’s goal. It never touches a real tool. Below it are three ' +
          '<span class="term">sub-agent</span>s, each an ordinary agent from lesson 1 with its <b>own</b> system prompt, its <b>own</b> single ' +
          '<span class="c-yellow">tool</span>, and its <b>own</b> context window.</p>' +
          '<p>All four are <span class="c-purple">purple</span> because all four are the model. Often it is literally the same LLM, just started four times with four different prompts.</p>',
        scene: function () {
          return [title('Orchestrator–workers'), taskStrip()].concat(team({ orch: { glow: true } }),
            [foot('Arrows from the orchestrator are delegations. Arrows between a sub-agent and its tool are the ordinary call-and-result of tool calling.', 470)]);
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'The orchestrator plans first',
        text: '<p>The orchestrator’s first job is the planning from lesson 4: break the goal into sub-tasks and notice which ones depend on which.</p>' +
          '<ol><li><span class="c-orange">Weather</span> — will it rain in Paris tomorrow?</li>' +
          '<li><span class="c-orange">Restaurants</span> — what is near the Louvre with a table for 2 at 19:00?</li>' +
          '<li><span class="c-orange">Booking</span> — only if (1) says no rain, and using a result of (2).</li></ol>' +
          '<p>The first two do not depend on each other. The third depends on both. That shape decides everything that follows.</p>',
        scene: function (S) {
          return [title('Three sub-tasks, one dependency'), taskStrip({ dim: true })].concat(
            team({ orch: { glow: true, text: 'orchestrator: plan' }, bA: { dim: true }, tB: { dim: true }, tW: { dim: true }, tR: { dim: true },
              arrows: { dB: { dashed: true, dim: true }, uW: { dim: true }, uR: { dim: true }, uB: { dim: true } } }),
            [S.token({ key: 'dep', x: 810, y: 238, anchor: 'center', text: 'waits for 1 + 2', tone: 'red', size: 13 }),
              S.token({ key: 'n1', x: 190, y: 240, anchor: 'center', text: '1', tone: 'orange', size: 14, bold: true }),
              S.token({ key: 'n2', x: 500, y: 240, anchor: 'center', text: '2', tone: 'orange', size: 14, bold: true }),
              foot('1 and 2 are independent, so they can run side by side. 3 is gated: it needs the weather to say "no rain" and needs a restaurant id.', 470)]);
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'Delegating is just a tool call',
        text: '<p>How does an agent "start" another agent? With nothing new at all. The orchestrator is given one tool, <code>delegate(agent, task)</code>. ' +
          'When it calls that tool, <i>your code</i> runs a whole sub-agent loop and returns that agent’s final answer as the tool result.</p>' +
          '<p>From the orchestrator’s point of view a sub-agent is a slow, clever tool. Everything from lesson 2 about schemas, tool calls and tool results still applies.</p>',
        code: 'DELEGATE = {\n  "name": "delegate",\n  "description": "Give a self-contained sub-task to a specialist agent. "\n                 "Returns that agent\'s short final report.",\n  "input_schema": {\n    "type": "object",\n    "properties": {\n      "agent": {"type": "string",\n                "enum": ["weather", "restaurants", "booking"]},\n      "task":  {"type": "string",\n                "description": "Everything the specialist needs to know."}\n    },\n    "required": ["agent", "task"]\n  }\n}',
        codeTitle: 'the orchestrator’s only tool',
        scene: function (S) {
          return [title('A sub-agent is a tool whose body is another agent'), taskStrip({ dim: true })].concat(
            team({ orch: { glow: true }, rA: { dim: true }, bA: { dim: true }, tR: { dim: true }, tB: { dim: true }, tW: { dim: true },
              arrows: { dW: { tone: 'orange', flow: true, width: 3, label: 'delegate(...)', labelDx: -64 }, dR: { dim: true }, dB: { dim: true }, uW: { dim: true }, uR: { dim: true }, uB: { dim: true } } }),
            [S.code({ key: 'dcall', x: 590, y: 222, w: 380, h: 50, lang: 'json', code: '{"agent":"weather","task":"Will it rain in Paris tomorrow? ..."}' }),
              foot('The JSON in the orchestrator’s tool call is the whole interface. The weather agent will never see the user’s message, only this.', 470)]);
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'The brief must stand on its own',
        text: '<p>The <code>task</code> string is the sub-agent’s <span class="term">brief</span>. It is the <b>only</b> thing the sub-agent knows about the conversation.</p>' +
          '<p>A lazy brief, <span class="c-red">"find restaurants"</span>, loses every constraint the user gave: where, how many, when. The restaurant agent will return something, and it will be wrong.</p>' +
          '<p>A good brief restates every constraint, says what to return and in what shape, and says when to stop.</p>' +
          '<div class="note warn">The orchestrator has read the whole conversation, so "find restaurants" feels complete to it. It is not. Sub-agents start from an empty context — they share the model, not the memory.</div>',
        scene: function (S) {
          return [
            title('Bad brief vs good brief'),
            S.box({ key: 'bad', x: 260, y: 210, anchor: 'center', w: 420, h: 110, text: '"find restaurants"', tone: 'red', mono: true, size: 17, label: 'lazy brief: 3 tokens' }),
            S.box({
              key: 'good', x: 740, y: 230, anchor: 'center', w: 440, h: 170, mono: true, size: 13, tone: 'green', label: 'self-contained brief: ' + TK.rBrief + ' tokens',
              text: 'Find up to 3 restaurants within a\n10-minute walk of the Louvre, Paris,\nwith a free table for 2 people\ntomorrow at 19:00.\nReturn: id, name, walking minutes.\nDo not book anything.'
            }),
            S.box({ key: 'badr', x: 260, y: 400, anchor: 'center', w: 420, h: 60, text: 'returns 3 places in Lyon, for any time', tone: 'red', size: 14 }),
            S.box({ key: 'goodr', x: 740, y: 400, anchor: 'center', w: 440, h: 60, text: REST.map(function (r) { return r.id; }).join(', ') + ' — all near the Louvre, 19:00 free', tone: 'green', size: 14 }),
            S.arrow({ key: 'ba', from: 'bad', to: 'badr', tone: 'red' }),
            S.arrow({ key: 'ga', from: 'good', to: 'goodr', tone: 'green' }),
            foot('The good brief costs ' + TK.rBrief + ' tokens instead of 3. That is the cheapest insurance in the whole system.', 470)
          ];
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'Each sub-agent starts with a fresh context',
        text: '<p>Here is the weather agent’s entire context window when it starts. Three things, <b>' + n(W1) + ' tokens</b>:</p>' +
          '<ul><li>its own system prompt ("You are a weather specialist…") — ' + TK.wSys + '</li>' +
          '<li>one tool schema, <code>get_weather</code> — ' + TK.wTool + '</li>' +
          '<li>the brief from the orchestrator — ' + TK.wBrief + '</li></ul>' +
          '<p>No restaurant tools, no booking tool, no user chat history. It cannot book a table even if it wanted to: <code>book_table</code> is not in its world.</p>',
        scene: function (S) {
          return [title('The weather agent’s context: ' + n(W1) + ' tokens')].concat(
            team({ wA: { glow: true, tone: 'orange' }, orch: { dim: true }, rA: { dim: true }, bA: { dim: true }, tR: { dim: true }, tB: { dim: true },
              arrows: { dW: { tone: 'orange', width: 3 }, dR: { dim: true }, dB: { dim: true }, uR: { dim: true }, uB: { dim: true } } }, 'left'),
            ctxStack('wctx', 600, 150, 370, [
              { k: 'sys', t: 'system prompt', n: TK.wSys, tone: 'purple' },
              { k: 'tool', t: 'get_weather schema', n: TK.wTool, tone: 'yellow' },
              { k: 'brief', t: 'brief', n: TK.wBrief, tone: 'accent', glow: true }
            ], 'weather agent’s context window', 'orange', 'first call reads ' + n(W1) + ' tokens'),
            [foot('Compare the single agent’s first call: ' + n(S1) + ' tokens, four tools. Smaller context, fewer tools, fewer ways to go wrong.', 470)]);
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'The sub-agent runs its own loop',
        text: '<p>Inside, the weather agent is a completely normal agent. It calls <code>get_weather("Paris", "tomorrow")</code>, ' +
          'and the <span class="c-yellow">tool</span> answers:</p>' +
          '<div class="formula">' + WEATHER + '</div>' +
          '<p>Its context grows exactly as in the ReAct loop of lesson 3: tool call (' + TK.wCall + ') and tool result (' + TK.wRes + ') are appended, so its second call reads <b>' + n(W2) + '</b> tokens.</p>',
        scene: function (S) {
          return [title('Inside the weather agent: an ordinary ReAct loop')].concat(
            team({ wA: { glow: true, tone: 'orange' }, tW: { glow: true }, orch: { dim: true }, rA: { dim: true }, bA: { dim: true }, tR: { dim: true }, tB: { dim: true },
              arrows: { uW: { tone: 'yellow', flow: true, width: 3 }, dR: { dim: true }, dB: { dim: true }, uR: { dim: true }, uB: { dim: true } } }, 'left'),
            ctxStack('wctx', 600, 150, 370, [
              { k: 'sys', t: 'system prompt', n: TK.wSys, tone: 'purple', dim: true },
              { k: 'tool', t: 'get_weather schema', n: TK.wTool, tone: 'yellow', dim: true },
              { k: 'brief', t: 'brief', n: TK.wBrief, tone: 'accent', dim: true },
              { k: 'call', t: 'get_weather(...)', n: TK.wCall, tone: 'orange', glow: true },
              { k: 'res', t: 'rain_prob 0.8, 14°C', n: TK.wRes, tone: 'yellow', glow: true, delay: 300 }
            ], 'weather agent’s context window', 'orange', 'second call reads ' + n(W2) + ' tokens'),
            [foot('The orchestrator sees none of this. It is waiting for its delegate() tool call to return.', 470)]);
        }
      },
      {
        chapter: 'Orchestrator & workers',
        title: 'Only the report goes back',
        text: '<p>The weather agent finishes with a short final answer: <span class="c-green">"Rain likely: 80% chance, 14 °C."</span> — ' + TK.wRep + ' tokens.</p>' +
          '<p>That report, and only that report, becomes the result of the orchestrator’s <code>delegate</code> call. The sub-agent’s system prompt, ' +
          'its tool schema and the raw JSON are thrown away with its context.</p>' +
          '<p>This is <span class="term">context isolation</span>, and it is the single biggest reason multi-agent systems exist.</p>' +
          '<div class="note key">A sub-agent is a compression step. It may read 30,000 tokens of messy material and hand back 300 clean ones. The orchestrator’s context stays small no matter how much work happens underneath.</div>',
        scene: function (S) {
          return [title('A ' + n(W2) + '-token context becomes a ' + TK.wRep + '-token report')].concat(
            team({ wA: { tone: 'green' }, orch: { glow: true }, rA: { dim: true }, bA: { dim: true }, tR: { dim: true }, tB: { dim: true }, tW: { dim: true },
              arrows: { dW: { tone: 'green', flow: true, width: 3 }, dR: { dim: true }, dB: { dim: true }, uR: { dim: true }, uB: { dim: true }, uW: { dim: true } } }, 'left'),
            [S.token({ key: 'wrep', x: 200, y: 236, anchor: 'center', text: '"Rain likely: 80%, 14°C"', tone: 'green', size: 13, from: 'wA', glow: true }),
              S.box({ key: 'discard', x: 785, y: 260, anchor: 'center', w: 330, h: 150, tone: 'muted', size: 13.5, dim: true,
                text: 'discarded with the sub-agent:\n\nsystem prompt ' + TK.wSys + '\nget_weather schema ' + TK.wTool + '\nraw JSON + tool call ' + (TK.wCall + TK.wRes) }),
              foot('Kept: ' + TK.wRep + ' tokens. Discarded: ' + n(W2 - TK.wBrief) + ' tokens of working material.', 470)]);
        }
      },

      /* ============================ 3. fan-out and fan-in ============================ */
      {
        chapter: 'Fan-out & fan-in',
        title: 'Independent sub-tasks run at the same time',
        text: '<p>Back to the plan: weather and restaurants do not depend on each other. So the orchestrator emits <b>both</b> delegate calls in one turn, ' +
          'and your code starts both sub-agents at once. This is <span class="term">fan-out</span>.</p>' +
          '<p>The booking agent stays idle. Its sub-task is gated on both results, so starting it now would be a guess.</p>',
        code: 'import asyncio\n\nasync def fan_out(calls):\n    # calls = the orchestrator\'s delegate() tool calls from ONE turn\n    reports = await asyncio.gather(*[\n        run_agent(AGENTS[c.input["agent"]], c.input["task"])\n        for c in calls\n    ])\n    return [tool_result(c.id, r) for c, r in zip(calls, reports)]',
        codeTitle: 'fan-out in your code',
        scene: function () {
          return [title('Fan-out: two sub-agents, one moment'), taskStrip({ dim: true })].concat(
            team({ wA: { glow: true, tone: 'orange' }, rA: { glow: true, tone: 'orange' }, tW: { glow: true }, tR: { glow: true }, bA: { dim: true }, tB: { dim: true },
              arrows: { dW: { tone: 'orange', flow: true, width: 3 }, dR: { tone: 'orange', flow: true, width: 3 }, dB: { dim: true, dashed: true }, uW: { tone: 'yellow', flow: true }, uR: { tone: 'yellow', flow: true }, uB: { dim: true } } }),
            [foot('Both sub-agents run their own loops in parallel. Each has its own context window; neither can see the other.', 470)]);
        }
      },
      {
        chapter: 'Fan-out & fan-in',
        title: 'Parallel beats sequential: ' + f1(LAT_PAR) + ' s vs ' + f1(LAT_SEQ) + ' s',
        text: '<p>Assume every model call takes 1.0 s, <code>get_weather</code> takes ' + T_W + ' s and <code>search_restaurants</code> takes ' + T_R + ' s. Each sub-agent makes two model calls with its tool in between:</p>' +
          '<ul><li>weather agent: 1.0 + ' + T_W + ' + 1.0 = <b>' + f1(LAT_W) + ' s</b></li>' +
          '<li>restaurant agent: 1.0 + ' + T_R + ' + 1.0 = <b>' + f1(LAT_R) + ' s</b></li></ul>' +
          '<p>One after another: 1.0 (plan) + ' + f1(LAT_W) + ' + ' + f1(LAT_R) + ' + 1.0 (answer) = <b>' + f1(LAT_SEQ) + ' s</b>. ' +
          'In parallel, only the slower one counts: 1.0 + ' + f1(LAT_R) + ' + 1.0 = <b class="c-green">' + f1(LAT_PAR) + ' s</b>.</p>',
        scene: function (S) {
          var X0 = 210, PX = 95, out = [title('Wall-clock time, sequential vs parallel')];
          function bar(key, row, t0, dur, text, tone, y0) {
            return S.box({ key: key, x: X0 + t0 * PX, y: y0 + row * 46, w: dur * PX - 4, h: 36, text: text, tone: tone, size: 12.5, bold: true });
          }
          out.push(S.text({ key: 'lseq', x: 40, y: 120, text: 'sequential', size: 15, bold: true, tone: 'red' }));
          out.push(bar('q0', 0, 0, LLM, 'plan', 'purple', 110));
          out.push(bar('q1', 0, LLM, LAT_W, 'weather agent ' + f1(LAT_W), 'orange', 110));
          out.push(bar('q2', 0, LLM + LAT_W, LAT_R, 'restaurants ' + f1(LAT_R), 'orange', 110));
          out.push(bar('q3', 0, LLM + LAT_W + LAT_R, LLM, 'answer', 'purple', 110));
          out.push(S.text({ key: 'tseq', x: X0 + LAT_SEQ * PX + 10, y: 128, anchor: 'left', text: f1(LAT_SEQ) + ' s', size: 15, bold: true, tone: 'red' }));

          out.push(S.text({ key: 'lpar', x: 40, y: 270, text: 'parallel', size: 15, bold: true, tone: 'green' }));
          out.push(bar('p0', 0, 0, LLM, 'plan', 'purple', 260));
          out.push(bar('p1', 0, LLM, LAT_W, 'weather ' + f1(LAT_W), 'orange', 260));
          out.push(bar('p2', 1, LLM, LAT_R, 'restaurants ' + f1(LAT_R), 'orange', 260));
          out.push(bar('p3', 0, LLM + LAT_R, LLM, 'answer', 'purple', 260));
          out.push(S.text({ key: 'tpar', x: X0 + LAT_PAR * PX + 10, y: 278, anchor: 'left', text: f1(LAT_PAR) + ' s', size: 15, bold: true, tone: 'green' }));
          out.push(S.text({ key: 'wait', x: X0 + (LLM + LAT_W) * PX + 4, y: 327, text: 'waits', size: 12, italic: true, tone: 'muted' }));

          for (var t = 0; t <= 7; t++) {
            out.push(S.text({ key: 'tick' + t, x: X0 + t * PX, y: 380, anchor: 'top', text: t + ' s', size: 12, tone: 'muted' }));
          }
          out.push(S.arrow({ key: 'axis', points: [[X0, 372], [X0 + 7.4 * PX, 372]], tone: 'muted', width: 1.5 }));
          out.push(foot('With fan-out, total time is set by the slowest branch, not the sum of the branches. The answer step has to wait for both.', 450));
          return out;
        }
      },
      {
        chapter: 'Fan-out & fan-in',
        title: 'Fan-in: two reports land in the orchestrator',
        text: '<p>Both delegate calls return. The orchestrator’s context now holds the two short reports — this is <span class="term">fan-in</span>.</p>' +
          '<ul><li><span class="c-green">weather</span>: "Rain likely: 80%, 14 °C." (' + TK.wRep + ' tokens)</li>' +
          '<li><span class="c-green">restaurants</span>: ' + REST.map(function (r) { return r.name + ' (' + r.id + ', ' + r.walk + ' min)'; }).join(', ') + ' — all free at 19:00. (' + TK.rRep + ' tokens)</li></ul>' +
          '<p>Its second call reads ' + n(O1) + ' + ' + TK.oCalls + ' + ' + TK.wRep + ' + ' + TK.rRep + ' = <b>' + n(O2) + ' tokens</b>. ' +
          'The 180-token raw restaurant list never reached it; the restaurant agent compressed it to ' + TK.rRep + '.</p>',
        scene: function (S) {
          return [title('The orchestrator’s context after fan-in')].concat(
            team({ orch: { glow: true }, wA: { tone: 'green' }, rA: { tone: 'green' }, bA: { dim: true }, tW: { dim: true }, tR: { dim: true }, tB: { dim: true },
              arrows: { dW: { tone: 'green', flow: true, width: 3 }, dR: { tone: 'green', flow: true, width: 3 }, dB: { dim: true, dashed: true }, uW: { dim: true }, uR: { dim: true }, uB: { dim: true } } }, 'left'),
            orchCtx(2),
            [foot('Six chips, ' + n(O2) + ' tokens. However much the sub-agents read, the orchestrator only ever pays for their reports.', 470)]);
        }
      },
      {
        chapter: 'Fan-out & fan-in',
        title: 'The gate says: do not book',
        text: '<p>The user said <i>"if it won’t rain"</i>. The orchestrator compares the report against that condition: ' +
          '<code>rain_prob = ' + RAIN + '</code>, and ' + RAIN + ' ≥ ' + THRESH + ', so it <b>will</b> probably rain.</p>' +
          '<p>The booking agent is never started. The orchestrator answers the user directly:</p>' +
          '<p class="c-green"><b>"It’s 80% likely to rain in Paris tomorrow, so I didn’t book. Bistro Rivoli (3 min from the Louvre) has a table for 2 at 19:00 if you want it anyway."</b></p>' +
          '<div class="note">Notice the restaurant search was not wasted: it was cheap, read-only, and let the final answer offer a useful alternative. Running read-only work speculatively is fine. Running the booking speculatively would not be.</div>',
        scene: function (S) {
          return [title('rain_prob ' + RAIN + ' ≥ ' + THRESH + '  →  no booking', 'red'), taskStrip({ dim: true })].concat(
            team({ orch: { glow: true, tone: 'green', text: 'orchestrator: answer' }, wA: { dim: true }, rA: { dim: true }, bA: { tone: 'red', text: 'booking agent: skipped' }, tW: { dim: true }, tR: { dim: true }, tB: { tone: 'red', dim: true },
              arrows: { dW: { dim: true }, dR: { dim: true }, dB: { tone: 'red', dashed: true, label: 'blocked by the condition', labelDx: 90 }, uW: { dim: true }, uR: { dim: true }, uB: { dim: true } } }),
            [S.box({ key: 'final', x: 500, y: 478, anchor: 'top', w: 820, h: 56, tone: 'green', size: 14, from: 'orch',
              text: '"80% chance of rain tomorrow, so I didn’t book. Bistro Rivoli (3 min) has a table for 2 at 19:00 if you want it anyway."' })]);
        }
      },
      {
        chapter: 'Fan-out & fan-in',
        title: 'Try it: change the forecast',
        text: '<p>Drag the slider to change what <code>get_weather</code> returns. The orchestrator’s rule is simple: book only if ' +
          '<code>rain_prob &lt; ' + THRESH + '</code>.</p>' +
          '<p>Below the threshold, the orchestrator makes a <b>third</b> delegation: the booking agent calls <code>book_table("r_42", "19:00", 2)</code>. ' +
          'That is a <span class="term">side effect</span> — it changes the world — so it is the one step that must not happen on a guess.</p>' +
          '<p>Above it, the booking agent is never started.</p>',
        scene: function (S, ctx) {
          var p = ctx.state.rain == null ? RAIN : ctx.state.rain;
          var book = p < THRESH;
          var spec = book ?
            { orch: { glow: true, tone: 'green' }, bA: { glow: true, tone: 'orange' }, tB: { glow: true }, wA: { dim: true }, rA: { dim: true }, tW: { dim: true }, tR: { dim: true },
              arrows: { dB: { tone: 'orange', flow: true, width: 3 }, uB: { tone: 'yellow', flow: true }, dW: { dim: true }, dR: { dim: true }, uW: { dim: true }, uR: { dim: true } } } :
            { orch: { glow: true, tone: 'green' }, bA: { tone: 'red' }, tB: { dim: true, tone: 'red' }, wA: { dim: true }, rA: { dim: true }, tW: { dim: true }, tR: { dim: true },
              arrows: { dB: { tone: 'red', dashed: true }, dW: { dim: true }, dR: { dim: true }, uW: { dim: true }, uR: { dim: true }, uB: { dim: true } } };
          return [title('What happens at rain_prob = ' + p.toFixed(2) + '?', book ? 'green' : 'red')].concat(
            team(spec),
            [S.html({ key: 'ui', x: 40, y: 72, w: 330, h: 74,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">rain_prob from get_weather = <span id="rv">0.80</span></div>' +
                '<input id="rain" type="range" min="0" max="1" step="0.05" value="0.8" style="width:100%">' +
                '<div style="font-size:11.5px;color:var(--muted);margin-top:3px">book only if rain_prob &lt; ' + THRESH + '</div>' }),
              S.box({ key: 'final', x: 500, y: 478, anchor: 'top', w: 820, h: 56, tone: book ? 'green' : 'red', size: 14,
                text: book ? '"Booked: Bistro Rivoli, tomorrow 19:00, table for 2. Only ' + Math.round(p * 100) + '% chance of rain."' :
                  '"' + Math.round(p * 100) + '% chance of rain tomorrow, so I didn’t book. Bistro Rivoli has a table at 19:00 if you want it anyway."' })]);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#rain'), out = el.querySelector('#rv');
          if (!s) return;
          var p = ctx.state.rain == null ? RAIN : ctx.state.rain;
          s.value = String(p); out.textContent = p.toFixed(2);
          function onInput() { ctx.state.rain = parseFloat(s.value); out.textContent = ctx.state.rain.toFixed(2); ctx.refresh(); }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },

      /* ============================ 4. other shapes ============================ */
      {
        chapter: 'Other shapes',
        title: 'Pattern: hand-off',
        text: '<p>Orchestrator–workers is one shape. The second most common is the <span class="term">hand-off</span>.</p>' +
          '<p>A <b>triage</b> agent reads the user’s first message, decides which specialist should own it, and transfers the <b>whole conversation</b> to that agent. ' +
          'The triage agent then steps out. The specialist talks to the user directly from then on.</p>' +
          '<div class="note warn">Hand-off is not delegation. In delegation the orchestrator keeps control and gets a report back. In a hand-off control moves, and nothing comes back to the first agent.</div>',
        code: 'from agents import Agent, Runner   # OpenAI Agents SDK\n\nbooking = Agent(name="Booking", instructions="You book restaurant tables...",\n                tools=[search_restaurants, book_table])\nweather = Agent(name="Weather", instructions="You answer weather questions...",\n                tools=[get_weather])\ntriage  = Agent(name="Triage",\n                instructions="Route the user to the right specialist.",\n                handoffs=[booking, weather])\n\nresult = Runner.run_sync(triage, "Book a table for 2 near the Louvre...")',
        codeTitle: 'hand-offs in a real SDK',
        scene: function (S) {
          return [title('Hand-off: control moves to the specialist'),
            S.box({ key: 'pu', x: 130, y: 260, anchor: 'center', w: 150, h: 56, text: 'user', tone: 'accent', bold: true, size: 15 }),
            patBox('pa', 410, 160, 'triage agent', 'purple', { dim: true }),
            patBox('pb', 410, 360, 'booking agent', 'orange', { glow: true }),
            patBox('pc', 760, 160, 'weather agent', 'purple', { dim: true }),
            S.arrow({ key: 'pa1', from: 'pa@bottom', to: 'pb@top', tone: 'orange', width: 3, label: 'hand-off: full history', labelDx: 92 }),
            S.arrow({ key: 'pa2', from: 'pa@right', to: 'pc@left', tone: 'muted', dashed: true, label: 'not chosen', labelDy: -12, opacity: 0.5 }),
            S.arrow({ key: 'pa3', from: 'pu@right', to: 'pb@left', tone: 'accent', both: true, flow: true, width: 2.5, label: 'talks directly now', labelDy: 18 }),
            S.arrow({ key: 'pa4', from: 'pu@right', to: 'pa@left', tone: 'muted', dashed: true, label: 'first message', labelDy: -14, opacity: 0.5 }),
            foot('Use a hand-off when the job is "figure out who should handle this", like a support desk routing billing vs technical questions.', 470)];
        }
      },
      {
        chapter: 'Other shapes',
        title: 'Pattern: pipeline',
        text: '<p>A <b>pipeline</b> (or chain) is a fixed sequence: each agent’s output is the next agent’s input, and the order is decided by <i>your code</i>, not by a model.</p>' +
          '<p>For a restaurant recommendation that could be: <span class="c-purple">search</span> → <span class="c-purple">rank by reviews</span> → <span class="c-purple">write the reply</span>.</p>' +
          '<p>Pipelines are the easiest shape to test and debug, because the path never changes. Their weakness is the same thing: they cannot adapt when a step finds something unexpected.</p>',
        scene: function (S) {
          return [title('Pipeline: a fixed order, set by your code'),
            S.box({ key: 'pu', x: 90, y: 260, anchor: 'center', w: 110, h: 56, text: 'task', tone: 'accent', bold: true, size: 15 }),
            patBox('pa', 290, 260, 'search agent', 'purple'),
            patBox('pb', 510, 260, 'rank agent', 'purple'),
            patBox('pc', 730, 260, 'writer agent', 'purple'),
            S.box({ key: 'pd', x: 905, y: 260, anchor: 'center', w: 110, h: 56, text: 'reply', tone: 'green', bold: true, size: 15 }),
            S.arrow({ key: 'pa1', from: 'pu@right', to: 'pa@left', tone: 'muted', flow: true }),
            S.arrow({ key: 'pa2', from: 'pa@right', to: 'pb@left', tone: 'muted', flow: true }),
            S.arrow({ key: 'pa3', from: 'pb@right', to: 'pc@left', tone: 'muted', flow: true }),
            S.arrow({ key: 'pa4', from: 'pc@right', to: 'pd@left', tone: 'green', flow: true }),
            foot('No agent here decides what runs next. That makes the system predictable, and makes it brittle when the input is unusual.', 400)];
        }
      },
      {
        chapter: 'Other shapes',
        title: 'Pattern: generator and critic',
        text: '<p>Two agents in a loop. A <b>generator</b> drafts an answer; a <span class="term">critic</span> checks it against explicit criteria and sends back specific feedback; the generator revises.</p>' +
          '<p>Here the critic checks the draft reply against the user’s constraints: <i>party of 2? 19:00? near the Louvre? respected the rain condition?</i> ' +
          'A draft that says "Booked for 4 at 20:00" fails and goes back.</p>' +
          '<p>It works because checking is easier than generating, and because the critic starts with a fresh context, so it is not anchored on the generator’s reasoning.</p>',
        scene: function (S) {
          return [title('Generator + critic: draft, check, revise'),
            patBox('pa', 290, 230, 'generator', 'purple', { glow: true }),
            patBox('pb', 710, 230, 'critic', 'orange'),
            S.arrow({ key: 'pa1', points: ['pa@top', [290, 140], [710, 140], 'pb@top'], tone: 'purple', flow: true, label: 'draft', labelDy: -12 }),
            S.arrow({ key: 'pa2', points: ['pb@bottom', [710, 330], [290, 330], 'pa@bottom'], tone: 'red', flow: true, label: 'feedback: "party size is 4, user said 2"', labelDy: 16 }),
            S.box({ key: 'pd', x: 710, y: 430, anchor: 'center', w: 260, h: 50, text: 'passes all checks → send', tone: 'green', size: 14, bold: true }),
            S.arrow({ key: 'pa3', from: 'pb@right', to: 'pd@right', tone: 'green', dashed: true }),
            foot('Always cap the number of rounds. Two agents that never agree will happily loop forever.', 480)];
        }
      },
      {
        chapter: 'Other shapes',
        title: 'Who is in charge?',
        text: '<p>Every multi-agent pattern is an answer to one question: <b>who decides what happens next?</b></p>' +
          '<ul><li><b>Pipeline</b> — your code. Fixed order.</li>' +
          '<li><b>Orchestrator–workers</b> — one agent, the orchestrator, and it keeps that role to the end.</li>' +
          '<li><b>Hand-off</b> — whichever agent currently holds the conversation; control moves.</li>' +
          '<li><b>Generator–critic</b> — the critic’s verdict, inside a loop your code bounds.</li></ul>' +
          '<p>The less your code decides, the more flexible the system and the harder it is to predict. Start at the top of this list and move down only when you need to.</p>',
        scene: function (S) {
          var rows = [
            ['pipeline', 'your code', 'most predictable', 'green'],
            ['orchestrator–workers', 'the orchestrator', 'flexible, one owner', 'yellow'],
            ['generator–critic', 'the critic + a round cap', 'better quality, more calls', 'yellow'],
            ['hand-off', 'whoever holds the chat', 'most flexible, hardest to trace', 'orange']
          ], out = [title('Who decides what happens next?')];
          out.push(S.text({ key: 'h0', x: 70, y: 110, text: 'pattern', size: 13, bold: true, tone: 'muted' }));
          out.push(S.text({ key: 'h1', x: 410, y: 110, text: 'who decides', size: 13, bold: true, tone: 'muted' }));
          out.push(S.text({ key: 'h2', x: 690, y: 110, text: 'trade-off', size: 13, bold: true, tone: 'muted' }));
          rows.forEach(function (r, i) {
            var y = 140 + i * 74;
            out.push(S.box({ key: 'pr' + i, x: 70, y: y, w: 300, h: 56, text: r[0], tone: 'purple', bold: true, size: 15, delay: i * 80 }));
            out.push(S.box({ key: 'pw' + i, x: 410, y: y, w: 240, h: 56, text: r[1], tone: 'neutral', size: 14, delay: i * 80 }));
            out.push(S.box({ key: 'pt' + i, x: 690, y: y, w: 250, h: 56, text: r[2], tone: r[3], size: 13.5, delay: i * 80 }));
          });
          out.push(foot('Top: control in code. Bottom: control in the models. Real systems often mix them — a pipeline whose middle step is an orchestrator.', 450));
          return out;
        }
      },

      /* ============================ 5. what it costs ============================ */
      {
        chapter: 'What it costs',
        title: 'The bill for our task',
        text: '<p>Back to the two numbers from the start. Count every model call in the multi-agent run:</p>' +
          '<ul><li>orchestrator: ' + n(O1) + ' (plan) and ' + n(O2) + ' (answer)</li>' +
          '<li>weather agent: ' + n(W1) + ' and ' + n(W2) + '</li>' +
          '<li>restaurant agent: ' + n(R1) + ' and ' + n(R2) + '</li></ul>' +
          '<p>Six calls, <b>' + n(MULTI_IN) + '</b> input tokens, about <b>' + f1(LAT_PAR) + ' s</b> even with fan-out. The single agent did it in two calls, <b>' + n(SINGLE_IN) + '</b> tokens, ' + f1(LAT_SINGLE) + ' s.</p>' +
          '<div class="note key">For a small task, multi-agent is ' + (MULTI_IN / SINGLE_IN).toFixed(2) + '× the tokens and ' + (LAT_PAR / LAT_SINGLE).toFixed(1) + '× the time. Every sub-agent pays again for its own system prompt and its own extra round trip.</div>',
        scene: function (S) {
          return [title('Single agent vs multi-agent, same task'),
            S.bars({ key: 'cost', x: 110, y: 120, w: 340, h: 280, values: [SINGLE_IN, MULTI_IN], labels: ['single', 'multi'], max: 4000, tone: 'orange', hl: 1, digits: 0, label: 'input tokens processed' }),
            S.bars({ key: 'lat', x: 570, y: 120, w: 340, h: 280, values: [LAT_SINGLE, LAT_PAR], labels: ['single', 'multi'], max: 6, tone: 'orange', hl: 1, digits: 1, label: 'seconds, wall clock' }),
            foot('Model calls: 2 vs 6. Here the team is slower and dearer than one agent. The next step shows where that flips.', 480)];
        }
      },
      {
        chapter: 'What it costs',
        title: 'Where it pays off: lots of reading',
        text: '<p>Change the task: <i>"Compare the three restaurants from their reviews and recommend one."</i> Each restaurant has about <b>' + n(READ) + '</b> tokens of reviews.</p>' +
          '<p>A single agent must pull all three into one context: 1,000 + 3 × ' + n(READ) + ' = <b class="c-red">' + n(RESEARCH_SINGLE) + ' tokens</b>, and then reason over all of it at once.</p>' +
          '<p>With three sub-agents, each reads one restaurant’s reviews in its own context and returns a ' + SUMMARY + '-token summary. The orchestrator’s context holds 1,000 + 3 × ' + SUMMARY + ' = <b class="c-green">' + n(RESEARCH_ORCH) + ' tokens</b>.</p>' +
          '<div class="note scale">This is exactly the case where production systems use multi-agent designs. Anthropic’s research system, for example, sends parallel sub-agents to search different angles of a question, and reported that it used roughly 15× the tokens of a plain chat — worth it only because the questions were too big for one context.</div>',
        scene: function (S) {
          return [title('Reading 3 × ' + n(READ) + ' tokens of reviews'),
            S.bars({ key: 'cost', x: 110, y: 120, w: 340, h: 280, values: [RESEARCH_SINGLE, RESEARCH_ORCH], labels: ['single agent', 'orchestrator'], max: 100000, tone: 'teal', hl: 0, digits: 0, label: 'tokens in the deciding agent’s context' }),
            S.box({ key: 'rs0', x: 600, y: 150, w: 330, h: 50, text: 'sub-agent 1: reads ' + n(READ) + ' → ' + SUMMARY, tone: 'teal', size: 14, mono: true }),
            S.box({ key: 'rs1', x: 600, y: 220, w: 330, h: 50, text: 'sub-agent 2: reads ' + n(READ) + ' → ' + SUMMARY, tone: 'teal', size: 14, mono: true }),
            S.box({ key: 'rs2', x: 600, y: 290, w: 330, h: 50, text: 'sub-agent 3: reads ' + n(READ) + ' → ' + SUMMARY, tone: 'teal', size: 14, mono: true }),
            S.box({ key: 'rs3', x: 600, y: 370, w: 330, h: 50, text: 'orchestrator sees ' + n(RESEARCH_ORCH) + ' tokens', tone: 'green', size: 14, bold: true }),
            foot('Total tokens processed go up, not down. What goes down is how much any single context has to hold and reason over at once.', 470)];
        }
      },
      {
        chapter: 'What it costs',
        title: 'Failure 1: the telephone game',
        text: '<p>Every report is a summary, and every summary drops something. Suppose the restaurant agent’s report says <i>"Bistro Rivoli, free at 19:00"</i> but leaves out that the free table is <b>outdoors</b>.</p>' +
          '<p>The orchestrator never saw the raw search result, so it cannot notice. On a rainy evening it confidently recommends a terrace.</p>' +
          '<p>The fix is the brief again: tell sub-agents exactly which fields to return (<i>"include indoor/outdoor"</i>), and prefer structured reports (JSON) over prose for anything the orchestrator will make decisions on.</p>',
        scene: function (S) {
          return [title('Detail lost between agents'),
            S.box({ key: 'tg0', x: 160, y: 250, anchor: 'center', w: 230, h: 110, tone: 'yellow', mono: true, size: 12.5, text: 'search result:\nr_42 Bistro Rivoli\n19:00, party 2\nseating: outdoor' }),
            S.box({ key: 'tg1', x: 500, y: 250, anchor: 'center', w: 230, h: 110, tone: 'purple', size: 14, text: 'restaurant agent\nsummarises' }),
            S.box({ key: 'tg2', x: 840, y: 250, anchor: 'center', w: 230, h: 110, tone: 'red', size: 13.5, text: '"Bistro Rivoli,\nfree at 19:00"\n\n(outdoor? unknown)' }),
            S.arrow({ key: 'tga', from: 'tg0', to: 'tg1', tone: 'muted', flow: true }),
            S.arrow({ key: 'tgb', from: 'tg1', to: 'tg2', tone: 'red', flow: true, label: 'report', labelDy: -12 }),
            S.token({ key: 'tgx', x: 160, y: 352, anchor: 'center', text: '"outdoor" never leaves here', tone: 'red', size: 13 }),
            foot('An orchestrator can only reason about what its sub-agents chose to tell it.', 450)];
        }
      },
      {
        chapter: 'What it costs',
        title: 'Failure 2: two agents, one side effect',
        text: '<p>Suppose both the restaurant agent and the booking agent are given <code>book_table</code>, "just in case". The restaurant agent, trying to be helpful, books the table it found. Then the orchestrator delegates the booking, and the booking agent books it again.</p>' +
          '<p>Two reservations, one dinner. Parallel agents cannot see each other’s contexts, so neither knows the other already acted.</p>' +
          '<div class="note key">Read in parallel, write in one place. Give side-effect tools to exactly one agent, and have the orchestrator decide when that agent runs.</div>',
        scene: function (S) {
          return [title('Two writers → a double booking', 'red'),
            patBox('pa', 250, 180, 'restaurant agent', 'purple'),
            patBox('pb', 750, 180, 'booking agent', 'purple'),
            S.box({ key: 'pd', x: 500, y: 340, anchor: 'center', w: 230, h: 50, text: 'book_table()', tone: 'yellow', mono: true, size: 15 }),
            S.arrow({ key: 'pa1', from: 'pa@bottom', to: 'pd@left', tone: 'red', flow: true, label: 'booking #1', labelDx: -40 }),
            S.arrow({ key: 'pa2', from: 'pb@bottom', to: 'pd@right', tone: 'red', flow: true, label: 'booking #2', labelDx: 40 }),
            S.box({ key: 'pc', x: 500, y: 450, anchor: 'center', w: 380, h: 50, text: 'Bistro Rivoli: 2 reservations for 19:00', tone: 'red', size: 14.5, bold: true }),
            S.arrow({ key: 'pa3', from: 'pd@bottom', to: 'pc@top', tone: 'red' }),
            foot('Fix: only the booking agent holds book_table, and it only runs after the orchestrator’s gate.', 510)];
        }
      },
      {
        chapter: 'What it costs',
        title: 'Failure 3: runaway loops, and budgets',
        text: '<p>An orchestrator that is unhappy with a report can delegate again. A sub-agent that cannot find an answer can keep searching. A generator and a critic can disagree forever. Each extra round re-reads a growing context.</p>' +
          '<p>The defence is boring and essential: <b>budgets</b> enforced by your code, not by the prompt.</p>' +
          '<ul><li>a maximum number of turns per agent</li><li>a maximum number of delegations per task</li><li>a token or cost ceiling for the whole run</li></ul>' +
          '<p>When a budget runs out, the agent must return its best partial answer and say what it could not finish.</p>',
        code: 'async def run_agent(agent, task, max_turns=8):\n    messages = [{"role": "user", "content": task}]\n    for turn in range(max_turns):\n        resp = await client.messages.create(\n            model=MODEL, max_tokens=1024,\n            system=agent.system, tools=agent.tools, messages=messages)\n        if resp.stop_reason != "tool_use":\n            return final_text(resp)            # the short report\n        messages.append({"role": "assistant", "content": resp.content})\n        messages.append({"role": "user", "content": run_tools(resp)})\n    return "Budget exhausted after %d turns. Partial: ..." % max_turns',
        codeTitle: 'a sub-agent loop with a hard turn budget (Anthropic SDK)',
        scene: function (S) {
          return [title('Budgets live in code, not in the prompt'),
            S.code({ key: 'bcode', x: 70, y: 90, w: 860, h: 330, lang: 'py', hl: [3, 11], title: 'agents/run.py',
              code: 'async def run_agent(agent, task, max_turns=8):\n    messages = [{"role": "user", "content": task}]\n    for turn in range(max_turns):                  # hard cap\n        resp = await client.messages.create(\n            model=MODEL, max_tokens=1024,\n            system=agent.system, tools=agent.tools, messages=messages)\n        if resp.stop_reason != "tool_use":\n            return final_text(resp)                # the short report\n        messages.append({"role": "assistant", "content": resp.content})\n        messages.append({"role": "user", "content": run_tools(resp)})\n    return f"Budget exhausted after {max_turns} turns. Partial: ..."' }),
            foot('Line 3 bounds the loop. Line 11 is what the orchestrator receives when it runs out — an honest partial report, never silence.', 450)];
        }
      },

      /* ============================ 6. choosing ============================ */
      {
        chapter: 'Choosing',
        title: 'Start with one agent',
        text: '<p>A practical rule used by teams that build these systems: <b>start with one agent and split only when you can name the pressure</b>.</p>' +
          '<ul><li>Is one context window overflowing, or full of material that only one sub-task needs? → sub-agents for <span class="c-orange">context isolation</span>.</li>' +
          '<li>Are there independent sub-tasks that are slow? → <span class="c-orange">fan-out</span>.</li>' +
          '<li>Do parts of the job need different tools or permissions? → <span class="c-orange">specialists</span>.</li></ul>' +
          '<p>If none of these is true, the split only adds calls, tokens and failure points — as our booking task showed.</p>',
        scene: function (S) {
          return [title('Do you need more than one agent?'),
            S.box({ key: 'q0', x: 500, y: 110, anchor: 'center', w: 360, h: 50, text: 'start: one agent with tools', tone: 'green', bold: true, size: 15 }),
            S.box({ key: 'q1', x: 190, y: 250, anchor: 'center', w: 260, h: 80, text: 'one context is\noverflowing?', tone: 'orange', size: 14.5 }),
            S.box({ key: 'q2', x: 500, y: 250, anchor: 'center', w: 260, h: 80, text: 'slow independent\nsub-tasks?', tone: 'orange', size: 14.5 }),
            S.box({ key: 'q3', x: 810, y: 250, anchor: 'center', w: 260, h: 80, text: 'parts need different\ntools or permissions?', tone: 'orange', size: 14.5 }),
            S.box({ key: 'a1', x: 190, y: 400, anchor: 'center', w: 260, h: 50, text: 'sub-agents that summarise', tone: 'purple', size: 14 }),
            S.box({ key: 'a2', x: 500, y: 400, anchor: 'center', w: 260, h: 50, text: 'fan-out + fan-in', tone: 'purple', size: 14 }),
            S.box({ key: 'a3', x: 810, y: 400, anchor: 'center', w: 260, h: 50, text: 'specialist agents', tone: 'purple', size: 14 }),
            S.arrow({ key: 'qa1', from: 'q0', to: 'q1@top', tone: 'muted' }),
            S.arrow({ key: 'qa2', from: 'q0', to: 'q2@top', tone: 'muted' }),
            S.arrow({ key: 'qa3', from: 'q0', to: 'q3@top', tone: 'muted' }),
            S.arrow({ key: 'qb1', from: 'q1@bottom', to: 'a1@top', tone: 'purple', label: 'yes', labelDx: 18 }),
            S.arrow({ key: 'qb2', from: 'q2@bottom', to: 'a2@top', tone: 'purple', label: 'yes', labelDx: 18 }),
            S.arrow({ key: 'qb3', from: 'q3@bottom', to: 'a3@top', tone: 'purple', label: 'yes', labelDx: 18 }),
            foot('All three "no"? Stay with one agent. Our umbrella-and-booking task is in that box.', 470)];
        }
      },
      {
        chapter: 'Choosing',
        title: 'In real systems',
        text: '<p>The patterns in this lesson are the ones you will meet in practice:</p>' +
          '<ul><li><b>Coding agents</b> such as Claude Code start <span class="term">sub-agent</span>s to search a large codebase; each one reads many files in its own context and returns a short finding.</li>' +
          '<li><b>Deep-research</b> products fan out several search sub-agents in parallel and have a lead agent write the report.</li>' +
          '<li><b>Customer support</b> bots use <span class="term">hand-off</span>s from a triage agent to billing, technical and refund specialists.</li>' +
          '<li><b>Frameworks</b>: the OpenAI Agents SDK (hand-offs and agents-as-tools), LangGraph (agents as nodes in a graph your code defines), CrewAI and AutoGen (role-playing teams).</li></ul>' +
          '<div class="note scale">Under every framework is the same mechanism you saw here: a sub-agent is a tool call whose body is another agent loop, and the only thing that crosses between agents is text.</div>',
        scene: function (S) {
          return [title('Same mechanism, many products'),
            S.box({ key: 'rw0', x: 270, y: 170, anchor: 'center', w: 380, h: 80, text: 'coding agent\nsub-agents search the codebase', tone: 'purple', size: 14.5 }),
            S.box({ key: 'rw1', x: 730, y: 170, anchor: 'center', w: 380, h: 80, text: 'deep research\nparallel searchers + lead writer', tone: 'purple', size: 14.5 }),
            S.box({ key: 'rw2', x: 270, y: 300, anchor: 'center', w: 380, h: 80, text: 'support desk\ntriage → hand-off to specialists', tone: 'purple', size: 14.5 }),
            S.box({ key: 'rw3', x: 730, y: 300, anchor: 'center', w: 380, h: 80, text: 'frameworks\nAgents SDK · LangGraph · CrewAI', tone: 'neutral', size: 14.5 }),
            S.box({ key: 'rw4', x: 500, y: 430, anchor: 'center', w: 620, h: 56, text: 'underneath: delegate() = a tool call that runs another agent loop', tone: 'yellow', mono: true, size: 14 }),
            foot('Learn the mechanism once and every framework becomes a different syntax for it.', 500)];
        }
      },
      {
        chapter: 'Choosing',
        title: 'The whole run, end to end',
        text: '<p>Everything in one picture, in the order it happened:</p>' +
          '<ol><li>The <span class="c-purple">orchestrator</span> plans three sub-tasks; booking is gated.</li>' +
          '<li>It fans out two <code>delegate</code> calls with self-contained briefs.</li>' +
          '<li>Each <span class="c-purple">sub-agent</span> runs its own loop in its own context with one <span class="c-yellow">tool</span>.</li>' +
          '<li>Each returns a short <span class="c-green">report</span>; their working material is discarded.</li>' +
          '<li>The orchestrator fans in, applies <code>rain_prob &lt; ' + THRESH + '</code>, and either delegates the booking or answers directly.</li></ol>' +
          '<p>Next lesson: what stops any of these agents from doing something it should not.</p>',
        scene: function (S) {
          return [title('Plan → fan-out → isolated loops → reports → gate'), taskStrip()].concat(
            team({ orch: { glow: true },
              arrows: { dW: { tone: 'green', flow: true }, dR: { tone: 'green', flow: true }, dB: { tone: 'red', dashed: true, label: 'gated', labelDx: 30 }, uW: { tone: 'yellow', flow: true }, uR: { tone: 'yellow', flow: true } } }),
            [S.token({ key: 'n1', x: 345, y: 172, anchor: 'center', text: '1 plan', tone: 'orange', size: 13 }),
              S.token({ key: 'n2', x: 300, y: 238, anchor: 'center', text: '2 fan-out', tone: 'orange', size: 13 }),
              S.token({ key: 'n3', x: 345, y: 420, anchor: 'center', text: '3 loops', tone: 'orange', size: 13 }),
              S.token({ key: 'n4', x: 735, y: 172, anchor: 'center', text: '4-5 reports + gate', tone: 'orange', size: 13 }),
              foot('Two calls each, six in total, ' + n(MULTI_IN) + ' tokens — and no booking, because it is going to rain.', 470)]);
        }
      }
    ],

    summary: [
      'A <b>multi-agent system</b> is several agents, each with its own prompt, tools and context window, cooperating by passing <b>text</b>. Delegation is just a tool call whose body runs another agent loop.',
      'The <b>orchestrator</b> owns the goal and plans; <b>sub-agents</b> start from an empty context, so the <b>brief</b> must restate every constraint and say what to return.',
      'Sub-agents return short reports, not transcripts. This <b>context isolation</b> is the main benefit: the orchestrator’s context stays small however much its workers read.',
      'Independent sub-tasks can <b>fan out</b> in parallel (time = slowest branch, ' + f1(LAT_PAR) + ' s vs ' + f1(LAT_SEQ) + ' s here); dependent or side-effecting steps wait behind a gate.',
      'Other shapes: <b>pipeline</b> (code decides order), <b>hand-off</b> (control moves), <b>generator–critic</b> (bounded review loop).',
      'It costs more: our small task took ' + n(MULTI_IN) + ' vs ' + n(SINGLE_IN) + ' tokens. Start with one agent; split only for context, parallelism or permissions, and give side-effect tools to exactly one agent.'
    ],

    quiz: [
      {
        q: 'The orchestrator sends the restaurant agent the brief <code>"find restaurants"</code>. Why does that go wrong?',
        options: ['The restaurant agent has no tools', 'The sub-agent starts with an empty context, so it never sees "near the Louvre, 2 people, 19:00"', 'Briefs must be JSON', 'The orchestrator should have called search_restaurants itself'],
        answer: 1,
        why: 'Sub-agents share the model, not the memory. The brief is the only part of the conversation they receive, so every constraint must be restated in it.'
      },
      {
        q: 'Weather takes ' + f1(LAT_W) + ' s and restaurants ' + f1(LAT_R) + ' s, with 1.0 s of planning before and 1.0 s of answering after. How long does the run take with fan-out?',
        options: [f1(LAT_SEQ) + ' s', f1(LAT_PAR) + ' s', f1(LAT_W + LAT_R) + ' s', f1(LAT_R) + ' s'],
        answer: 1,
        why: 'In parallel only the slower branch counts: 1.0 + ' + f1(LAT_R) + ' + 1.0 = ' + f1(LAT_PAR) + ' s. Running them one after the other would take ' + f1(LAT_SEQ) + ' s.'
      },
      {
        q: 'What is the main difference between a <b>hand-off</b> and <b>delegation</b> to a sub-agent?',
        options: ['Hand-offs are faster', 'In a hand-off control and the whole conversation move to the new agent; in delegation the orchestrator keeps control and gets a report back', 'Delegation needs a different model', 'There is no difference'],
        answer: 1,
        why: 'Delegation is a tool call that returns. A hand-off transfers ownership: the first agent is out of the loop and the specialist talks to the user directly.'
      },
      {
        q: 'Our booking task cost ' + n(MULTI_IN) + ' tokens as a multi-agent system and ' + n(SINGLE_IN) + ' as a single agent. When is the extra cost worth paying?',
        options: ['Always: more agents are smarter', 'When sub-tasks need to read lots of material, so isolating it keeps the deciding context small', 'Never', 'Only when every agent uses a different model'],
        answer: 1,
        why: 'Every sub-agent re-pays for its own prompt and round trips, so small tasks get dearer. The split pays off when each sub-task reads far more than it reports, as in the 3 × 30,000-token review comparison.'
      },
      {
        q: 'Both the restaurant agent and the booking agent were given <code>book_table</code>. What is the safest fix?',
        options: ['Tell both agents in their prompts to be careful', 'Give book_table to the booking agent only, and run it only after the orchestrator’s gate', 'Run them sequentially instead of in parallel', 'Let the critic check for duplicates afterwards'],
        answer: 1,
        why: 'Parallel agents cannot see each other’s actions. Read in parallel, write in one place: a single agent holds the side-effecting tool, and code decides when it runs.'
      }
    ]
  });
})();
