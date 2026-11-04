/* From Chatbot to Agent — what turns an LLM into an agent:
   a model, tools, a loop run by your code, and a goal with a stopping condition.
   Running examples (docs/TOY-NUMBERS.md): the umbrella question and the
   "book a table near the Louvre if it won't rain" task. */

(function () {
  'use strict';

  /* ---------------- shared toy data ---------------- */
  var Q = 'Should I take an umbrella\nin Paris tomorrow?';
  var TASK = 'Book a table for 2 near the Louvre tomorrow at 7pm if it won\'t rain.';
  var WEATHER = { city: 'Paris', date: 'tomorrow', rain_prob: 0.8, temp_c: 14 };
  var RAIN_LINE = 0.5;          /* the agent's system prompt: rain_prob >= 0.5 counts as "will rain" */
  var MAX_STEPS = 10;
  var PER_STEP = 0.95;          /* chance that one lap of the loop goes right */
  var LAPS = [1, 3, 5, 10, 20];
  var RELIAB = LAPS.map(function (n) { return Math.pow(PER_STEP, n); });

  function weatherJson(p) {
    return '{"rain_prob": ' + p + ', "temp_c": ' + WEATHER.temp_c + '}';
  }

  /* ---------------- shared pieces ---------------- */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return LV.S.text({ key: 'note', x: 500, y: y || 470, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* chapter 1–2 row: you → model → reply */
  function user(o) {
    o = o || {};
    return LV.S.box({ key: 'user', x: 40, y: 110, w: 240, h: 96, text: o.text || Q, tone: 'accent', size: o.size || 15, label: 'you', dim: o.dim, pulse: o.pulse });
  }
  function llm(o) {
    o = o || {};
    return LV.S.box({ key: 'llm', x: 390, y: 118, w: 220, h: 80, text: 'LLM', tone: 'purple', bold: true, size: 22, label: 'the model', sub: o.sub, glow: o.glow, dim: o.dim });
  }
  function reply(text, tone, o) {
    o = o || {};
    return LV.S.box({ key: 'ans', x: 720, y: 110, w: 240, h: 96, text: text, tone: tone || 'green', size: o.size || 13.5, label: o.label || 'reply', glow: o.glow, dim: o.dim });
  }
  function harness(o) {
    o = o || {};
    return LV.S.box({ key: 'harness', x: 390, y: 380, w: 220, h: 72, text: 'your code', tone: 'neutral', bold: true, size: 16, sub: 'the harness', glow: o.glow, dim: o.dim });
  }
  function tool(o) {
    o = o || {};
    return LV.S.box({ key: 'tool', x: 720, y: 380, w: 240, h: 72, text: 'get_weather(city, date)', mono: true, tone: 'yellow', size: 14, label: 'a tool', sub: 'an ordinary function', glow: o.glow, dim: o.dim });
  }

  /* chapter 3 loop diagram (positions shared so the code chapter can move them) */
  function loopParts(o) {
    o = o || {};
    var S = LV.S;
    return [
      S.box({ key: 'llm', x: 390, y: 84, w: 220, h: 76, text: 'LLM', tone: 'purple', bold: true, size: 22, label: 'call the model', glow: o.on === 'llm' }),
      S.box({ key: 'decide', x: 390, y: 226, w: 220, h: 64, text: 'tool call\nor plain text?', tone: 'orange', bold: true, size: 15, glow: o.on === 'decide' }),
      S.box({ key: 'harness', x: 60, y: 226, w: 220, h: 64, text: 'your code\nruns the tool', tone: 'neutral', bold: true, size: 15, glow: o.on === 'harness' }),
      S.box({ key: 'tool', x: 60, y: 372, w: 220, h: 60, text: 'get_weather', mono: true, tone: 'yellow', size: 15 }),
      S.box({ key: 'ans', x: 720, y: 226, w: 240, h: 64, text: 'final answer\n→ stop', tone: 'green', bold: true, size: 15, glow: o.on === 'ans' }),
      S.arrow({ key: 'aLD', from: 'llm@bottom', to: 'decide@top', tone: 'purple', flow: o.flow }),
      S.arrow({ key: 'aDH', from: 'decide@left', to: 'harness@right', tone: 'orange', label: 'tool call', labelDy: -12, flow: o.flow }),
      S.arrow({ key: 'aDA', from: 'decide@right', to: 'ans@left', tone: 'green', label: 'text only', labelDy: -12 }),
      S.arrow({ key: 'aHT', from: 'harness@bottom', to: 'tool@top', tone: 'yellow', both: true }),
      S.arrow({ key: 'aHL', points: ['harness@top', [170, 122], 'llm@left'], tone: 'neutral', dashed: true, label: 'result appended,\ncall again', labelDy: -20, flow: o.flow })
    ];
  }
  var CTX_ROWS = [
    { t: 'user: Should I take an umbrella…?', tone: 'accent' },
    { t: 'assistant: get_weather("Paris", "tomorrow")', tone: 'orange' },
    { t: 'tool: {"rain_prob": 0.8, "temp_c": 14}', tone: 'yellow' },
    { t: 'assistant: Yes — 80% chance of rain…', tone: 'green' }
  ];
  function context(n, o) {
    o = o || {};
    var S = LV.S, out = [S.region({ key: 'ctx', x: 315, y: 340, w: 375, h: 226, title: 'context window — the messages so far', tone: 'neutral' })];
    for (var i = 0; i < n; i++) {
      out.push(S.token({ key: 'ctx' + i, x: 331, y: 378 + i * 44, text: CTX_ROWS[i].t, tone: CTX_ROWS[i].tone, size: 12, delay: o.stagger ? i * 140 : 0, glow: o.last && i === n - 1 }));
    }
    return out;
  }

  /* code chapter: the loop parts move into a column on the right */
  var LOOP_CODE = [
    'import anthropic, json',
    'client = anthropic.Anthropic()',
    '',
    'messages = [{"role": "user", "content": goal}]',
    'for step in range(MAX_STEPS):          # safety stop',
    '    resp = client.messages.create(',
    '        model="claude-opus-5-5", max_tokens=16000,',
    '        tools=TOOLS, messages=messages)',
    '    messages.append({"role": "assistant",',
    '                     "content": resp.content})',
    '',
    '    if resp.stop_reason != "tool_use":  # plain text',
    '        break                            # -> done',
    '',
    '    results = []',
    '    for block in resp.content:',
    '        if block.type == "tool_use":',
    '            out = run_tool(block.name, block.input)',
    '            results.append({"type": "tool_result",',
    '                "tool_use_id": block.id,',
    '                "content": json.dumps(out)})',
    '    messages.append({"role": "user", "content": results})'
  ].join('\n');
  function codeScene(hl, on) {
    var S = LV.S;
    return [
      S.code({ key: 'code', x: 30, y: 72, w: 600, h: 500, title: 'agent.py — the whole agent loop', lang: 'py', hl: hl, code: LOOP_CODE, size: 12.5, style: 'font-variant-ligatures: none' }),
      S.box({ key: 'llm', x: 690, y: 84, w: 260, h: 60, text: 'call the model', tone: 'purple', bold: true, size: 15, glow: on === 'llm', dim: on && on !== 'llm' }),
      S.box({ key: 'decide', x: 690, y: 204, w: 260, h: 60, text: 'tool call or plain text?', tone: 'orange', bold: true, size: 14, glow: on === 'decide', dim: on && on !== 'decide' }),
      S.box({ key: 'harness', x: 690, y: 324, w: 260, h: 60, text: 'run tools, append results', tone: 'neutral', bold: true, size: 14, glow: on === 'harness', dim: on && on !== 'harness' }),
      S.box({ key: 'ans', x: 690, y: 444, w: 260, h: 60, text: 'final answer → stop', tone: 'green', bold: true, size: 15, glow: on === 'ans', dim: on && on !== 'ans' }),
      S.arrow({ key: 'aLD', from: 'llm@bottom', to: 'decide@top', tone: 'purple' }),
      S.arrow({ key: 'aDH', from: 'decide@bottom', to: 'harness@top', tone: 'orange' }),
      S.arrow({ key: 'aDA', points: ['decide@right', [972, 234], [972, 474], 'ans@right'], tone: 'green' }),
      S.arrow({ key: 'aHL', points: ['harness@left', [668, 354], [668, 114], 'llm@left'], tone: 'neutral', dashed: true })
    ];
  }

  /* chapter 4: the booking trace */
  function trace(p) {
    var dry = p < RAIN_LINE;
    var pct = Math.round(p * 100);
    var rows = [
      { a: '① get_weather(\n  city="Paris", date="tomorrow")', r: weatherJson(p), tone: 'yellow' }
    ];
    if (dry) {
      rows.push({ a: '② search_restaurants(near="Louvre",\n  party_size=2, time="19:00")', r: '[{id: "r_17", Bistro Lumière},\n {id: "r_42", Chez Margot}]', tone: 'yellow' });
      rows.push({ a: '③ book_table(restaurant_id="r_17",\n  time="19:00", party_size=2)', r: '{"status": "confirmed",\n "ref": "BK-2041"}', tone: 'yellow' });
    }
    var final = dry
      ? 'Booked Bistro Lumière for 2 at 7pm tomorrow — the forecast is dry (' + pct + '% rain). Reference BK-2041.'
      : 'It is ' + pct + '% likely to rain tomorrow, so I have not booked anything. Shall I book anyway, or look for something else?';
    return { rows: rows, final: final, dry: dry, calls: rows.length };
  }
  function toolbox(used) {
    var S = LV.S, names = ['get_weather', 'search_restaurants', 'book_table'];
    var out = [S.region({ key: 'tbox', x: 40, y: 160, w: 250, h: 214, title: 'tools on offer', tone: 'yellow' })];
    names.forEach(function (n, i) {
      out.push(S.token({ key: 'tk' + i, x: 165, y: 214 + i * 52, anchor: 'top', text: n, tone: 'yellow', size: 14, dim: used != null && i >= used }));
    });
    return out;
  }
  function traceRows(t, upto, o) {
    o = o || {};
    var S = LV.S, out = [];
    var n = Math.min(upto, t.rows.length);
    for (var i = 0; i < n; i++) {
      var y = 160 + i * 86;
      out.push(S.box({ key: 'ra' + i, x: 320, y: y, w: 370, h: 62, text: t.rows[i].a, mono: true, size: 12.5, tone: 'orange', align: 'left', label: i === 0 ? 'model writes a tool call' : null }));
      out.push(S.box({ key: 'rr' + i, x: 705, y: y, w: 260, h: 62, text: t.rows[i].r, mono: true, size: 11.5, tone: t.rows[i].tone, label: i === 0 ? 'your code runs it → result' : null, glow: o.glowRes === i }));
      out.push(S.arrow({ key: 'rx' + i, from: 'ra' + i + '@right', to: 'rr' + i + '@left', tone: 'yellow', gap: 3 }));
    }
    if (o.final) {
      var fy = 160 + n * 86 + 14;
      out.push(S.box({ key: 'fin', x: 320, y: fy, w: 645, h: 64, text: t.final, size: 14, tone: 'green', bold: true, label: 'final answer (no tool call) → loop stops', glow: true }));
    }
    return out;
  }

  LV.create({
    glossary: {
      'LLM': 'Large language model: a neural network that reads text (as tokens) and predicts the next token, over and over. On its own it only produces text.',
      'agent': 'An LLM running in a loop: it can call tools, sees their results, and keeps going until it decides the goal is met (or a safety limit stops it).',
      'chatbot': 'An LLM used for one request → one reply. It can only talk; it cannot look anything up or change anything in the world.',
      'training cutoff': 'The date after which the model saw no training data. Anything later — including tomorrow\'s weather — is unknown to it.',
      'hallucination': 'When a model states something false with confidence, because producing plausible text is what it was trained to do.',
      'tool': 'A function in your program (weather lookup, database query, booking API) that the model is allowed to ask for, by name, with arguments.',
      'tool call': 'A structured request written by the model — "run get_weather with city=Paris" — that your code reads and carries out.',
      'harness': 'The ordinary program around the model: it sends messages to the model, runs the tools it asks for, and feeds the results back. Also called the runtime or orchestrator.',
      'context window': 'Everything the model can see on one call: system prompt, tool descriptions and every message so far. It is re-sent on every call.',
      'stopping condition': 'The rule that ends the loop. Normally: the model replied with text and no tool call. Plus a safety limit on the number of laps.',
      'workflow': 'A fixed sequence of LLM calls and tool calls, with the order decided by your code in advance. Predictable, but cannot adapt.'
    },

    steps: [
      /* ================= chapter 1: a chatbot ================= */
      {
        chapter: 'A chatbot',
        title: 'One simple question',
        text: '<p>On the left is the question we will carry through this whole section: <span class="c-accent">"Should I take an umbrella in Paris tomorrow?"</span></p>' +
          '<p>It looks easy. But a good answer needs one fact: <b>tomorrow\'s forecast for Paris</b>. That fact did not exist when any model was trained, and it changes every day.</p>' +
          '<p>Over this lesson we will watch a plain <span class="term">chatbot</span> fail at this, then turn it into an <span class="term">agent</span> that gets it right.</p>',
        scene: function (S) {
          return [
            title('One question that needs today\'s facts'),
            user({ pulse: true }),
            note('To answer well you need information from outside the model: tomorrow\'s forecast. Keep an eye on where that information comes from in every step that follows.', 300, 640)
          ];
        }
      },
      {
        chapter: 'A chatbot',
        title: 'A chatbot: text in, text out',
        text: '<p>An <span class="term">LLM</span> on its own is a function from text to text. Your question goes in, it predicts a reply one token at a time (lessons 1–4 of the LLM section), and the reply comes out.</p>' +
          '<p>That is all a <span class="term">chatbot</span> is: <b>one request, one reply</b>. Here the honest reply is a hedge — the model has no way to know tomorrow\'s weather.</p>',
        scene: function (S) {
          return [
            title('A chatbot is one call: text in, text out'),
            user(), llm(),
            reply('I can\'t check live forecasts, but Paris in November is often damp — an umbrella is a safe bet.', 'green'),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent', flow: true }),
            S.arrow({ key: 'aMA', from: 'llm@right', to: 'ans@left', tone: 'green', flow: true }),
            S.box({ key: 'fn', x: 500, y: 330, anchor: 'top', w: 420, h: 54, text: 'reply = llm(question)', mono: true, size: 18, bold: true, tone: 'neutral', label: 'the whole program' }),
            note('One call, no follow-up. The model cannot ask anyone anything, and nothing outside it changes.', 440, 640)
          ];
        }
      },
      {
        chapter: 'A chatbot',
        title: 'Why it cannot know',
        text: '<p>Everything the model "knows" is baked into its weights during training, from text written before its <span class="term">training cutoff</span>.</p>' +
          '<p>Tomorrow is after the cutoff — and after today. No amount of cleverness inside the model can recover a fact that was never in its training data. The forecast has to come <b>from outside</b>.</p>' +
          '<div class="note analogy">A brilliant expert locked in a room with no phone and no window. Ask them about tomorrow\'s weather and the best they can do is tell you what November in Paris is usually like.</div>',
        scene: function (S) {
          return [
            title('The model\'s knowledge stops at its training cutoff'),
            user({ dim: true }), llm({ sub: 'weights frozen after training' }),
            reply('I can\'t check live forecasts, but Paris in November is often damp — an umbrella is a safe bet.', 'green', { dim: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.arrow({ key: 'aMA', from: 'llm@right', to: 'ans@left', tone: 'green' }),
            S.box({ key: 'tl0', x: 60, y: 360, w: 380, h: 56, text: 'training data (text up to the cutoff)', tone: 'purple', size: 14, bold: true }),
            S.token({ key: 'tl1', x: 560, y: 388, anchor: 'center', text: 'today', tone: 'neutral', size: 15 }),
            S.token({ key: 'tl2', x: 800, y: 388, anchor: 'center', text: 'tomorrow\'s rain?', tone: 'red', size: 15, pulse: true }),
            S.arrow({ key: 'tlA', from: 'tl0@right', to: 'tl1@left', tone: 'muted', dashed: true, label: 'time passes', labelDy: -14 }),
            S.arrow({ key: 'tlB', from: 'tl1@right', to: 'tl2@left', tone: 'muted', dashed: true }),
            note('The fact we need lies to the right of everything the model has ever seen.', 470, 640)
          ];
        }
      },
      {
        chapter: 'A chatbot',
        title: 'Or worse: it makes something up',
        text: '<p>A hedge is the <i>good</i> outcome. A model trained to sound helpful may instead produce a confident, specific answer — with a number it invented.</p>' +
          '<p>This is a <span class="term">hallucination</span>. "60% chance of rain" reads exactly like a real forecast, and nothing in the reply tells you it is not one.</p>' +
          '<div class="note warn">The model is not lying on purpose. It produces the most plausible-looking text, and a weather answer with a percentage in it is very plausible-looking. Plausible is not the same as true.</div>',
        scene: function (S) {
          return [
            title('Without the facts, plausible beats true', 'red'),
            user(), llm(),
            reply('Yes — there\'s a 60% chance of rain in Paris tomorrow.', 'red', { label: 'reply (invented)', size: 15, glow: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.arrow({ key: 'aMA', from: 'llm@right', to: 'ans@left', tone: 'red' }),
            note('Same model, same question. The difference between a hedge and an invented number is down to wording and luck — neither is grounded in the real forecast.', 330, 640)
          ];
        }
      },
      {
        chapter: 'A chatbot',
        title: 'It cannot do things either',
        text: '<p>Now a harder request: <span class="c-accent">"' + TASK + '"</span></p>' +
          '<p>This one needs the model to <b>act</b> — check the weather, find a restaurant, make a booking. A chatbot can only describe how <i>you</i> could do those things.</p>' +
          '<p>Both failures have the same cause: the model is sealed off from the world. Its only output is text. So something <b>outside</b> the model has to read that text and act on it.</p>',
        scene: function (S) {
          return [
            title('Text is the only thing a chatbot can produce'),
            user({ text: 'Book a table for 2 near the Louvre tomorrow at 7pm if it won\'t rain.', size: 13.5 }), llm(),
            reply('I can\'t make bookings, but you could check a weather site and then call a few restaurants…', 'muted'),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.arrow({ key: 'aMA', from: 'llm@right', to: 'ans@left', tone: 'muted' }),
            S.token({ key: 'need0', x: 230, y: 360, anchor: 'center', text: 'look up the forecast', tone: 'red', size: 14 }),
            S.token({ key: 'need1', x: 500, y: 360, anchor: 'center', text: 'search restaurants', tone: 'red', size: 14 }),
            S.token({ key: 'need2', x: 770, y: 360, anchor: 'center', text: 'make a booking', tone: 'red', size: 14 }),
            note('Three things this task needs. A model that can only output text can do none of them — yet.', 420, 640)
          ];
        }
      },

      /* ================= chapter 2: give it a tool ================= */
      {
        chapter: 'Giving it a tool',
        title: 'A tool is just a function',
        text: '<p>Back to the umbrella. In your own program you write an ordinary function, <code>get_weather(city, date)</code>, that calls a weather service. This is a <span class="term">tool</span> (yellow, as in every lesson).</p>' +
          '<p>You also tell the model the tool exists: its name, a one-line description, and what arguments it takes. That description goes into the model\'s input along with your question.</p>' +
          '<p>The program that holds the tools and talks to the model is called the <span class="term">harness</span>. It is plain code — no AI in it at all.</p>',
        code: 'def get_weather(city: str, date: str) -> dict:\n    """Forecast for a city. date: \'today\' or \'tomorrow\'."""\n    r = requests.get(WEATHER_API, params={"q": city, "d": date})\n    return r.json()   # {"rain_prob": 0.8, "temp_c": 14, ...}',
        codeTitle: 'a tool is a normal Python function',
        scene: function (S) {
          return [
            title('A tool: a function your code can run'),
            user(), llm({ sub: 'now told: "get_weather exists"' }),
            reply('…', 'green', { dim: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            harness(), tool({ glow: true }),
            S.arrow({ key: 'aHT', from: 'harness@right', to: 'tool@left', tone: 'yellow', dashed: true, label: 'can call', labelDy: -12 })
          ];
        }
      },
      {
        chapter: 'Giving it a tool',
        title: 'The model writes a request',
        text: '<p>The question goes in again. This time, instead of a reply for you, the model writes a <span class="term">tool call</span>:</p>' +
          '<div class="formula">get_weather(city="Paris", date="tomorrow")</div>' +
          '<p>It is still just text the model generated — the model has <b>not</b> run anything. It has produced a structured note that says "please run this for me".</p>' +
          '<div class="note warn">The model never executes code or touches the internet itself. It only writes the request. Running it is always your harness\'s job — which is also where you get to say no.</div>',
        scene: function (S) {
          return [
            title('The model\'s output is now a tool call, not a reply'),
            user(), llm({ glow: true }),
            reply('…', 'green', { dim: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.token({ key: 'call', x: 500, y: 290, anchor: 'center', text: 'get_weather(city="Paris", date="tomorrow")', tone: 'orange', size: 14, from: 'llm', glow: true }),
            S.arrow({ key: 'aMC', from: 'llm@bottom', to: 'call@top', tone: 'orange', flow: true }),
            S.arrow({ key: 'aCH', from: 'call@bottom', to: 'harness@top', tone: 'orange' }),
            harness(), tool(),
            S.arrow({ key: 'aHT', from: 'harness@right', to: 'tool@left', tone: 'yellow', dashed: true, label: 'can call', labelDy: -12 })
          ];
        }
      },
      {
        chapter: 'Giving it a tool',
        title: 'Your code runs the tool',
        text: '<p>The harness reads the request, sees the name <code>get_weather</code> and the two arguments, and calls the real function.</p>' +
          '<p>The weather service answers with real data: <span class="c-yellow">rain_prob = 0.8, temp_c = 14</span>. That is an 80% chance of rain and 14 °C.</p>' +
          '<p>This is the moment information from <b>outside</b> the model enters the story — the thing the chatbot never had.</p>',
        scene: function (S) {
          return [
            title('The harness calls the real function'),
            user({ dim: true }), llm({ dim: true }),
            reply('…', 'green', { dim: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.token({ key: 'call', x: 500, y: 290, anchor: 'center', text: 'get_weather(city="Paris", date="tomorrow")', tone: 'orange', size: 14 }),
            S.arrow({ key: 'aMC', from: 'llm@bottom', to: 'call@top', tone: 'orange' }),
            S.arrow({ key: 'aCH', from: 'call@bottom', to: 'harness@top', tone: 'orange' }),
            harness({ glow: true }), tool({ glow: true }),
            S.arrow({ key: 'aHT', from: 'harness@right', to: 'tool@left', tone: 'yellow', flow: true, label: 'runs', labelDy: -12 }),
            S.token({ key: 'res', x: 840, y: 520, anchor: 'center', text: weatherJson(WEATHER.rain_prob), tone: 'yellow', size: 13, from: 'tool' })
          ];
        }
      },
      {
        chapter: 'Giving it a tool',
        title: 'The result goes back to the model',
        text: '<p>The harness adds the tool\'s result to the conversation and <b>calls the model again</b>. The model now sees three things: your question, its own tool call, and the result.</p>' +
          '<p>Notice: the model does not "remember" the first call. The harness sends the whole conversation each time. Each call is independent — the history is what connects them.</p>',
        scene: function (S) {
          return [
            title('The result is added to the conversation'),
            user(), llm({ glow: true }),
            reply('…', 'green', { dim: true }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.token({ key: 'res', x: 500, y: 290, anchor: 'center', text: weatherJson(WEATHER.rain_prob), tone: 'yellow', size: 14, glow: true }),
            S.arrow({ key: 'aCH', from: 'harness@top', to: 'res@bottom', tone: 'yellow', flow: true }),
            S.arrow({ key: 'aMC', from: 'res@top', to: 'llm@bottom', tone: 'yellow', flow: true }),
            harness(), tool({ dim: true }),
            S.arrow({ key: 'aHT', from: 'harness@right', to: 'tool@left', tone: 'yellow', dashed: true })
          ];
        }
      },
      {
        chapter: 'Giving it a tool',
        title: 'Now a grounded answer',
        text: '<p>With the real forecast in front of it, the model writes a normal text reply — no tool call this time:</p>' +
          '<p><span class="c-green">"Yes — there\'s an 80% chance of rain and it\'ll be about 14 °C. Take an umbrella."</span></p>' +
          '<p>Compare with step 4: the number is now <b>80%</b>, and it came from the weather service, not from the model\'s imagination. The answer is <b>grounded</b>.</p>',
        scene: function (S) {
          return [
            title('The answer is grounded in real data', 'green'),
            user(), llm(),
            reply('Yes — 80% chance of rain and about 14 °C. Take an umbrella.', 'green', { glow: true, size: 15 }),
            S.arrow({ key: 'aUM', from: 'user@right', to: 'llm@left', tone: 'accent' }),
            S.arrow({ key: 'aMA', from: 'llm@right', to: 'ans@left', tone: 'green', flow: true }),
            S.token({ key: 'res', x: 500, y: 290, anchor: 'center', text: weatherJson(WEATHER.rain_prob), tone: 'yellow', size: 14 }),
            S.arrow({ key: 'aMC', from: 'res@top', to: 'llm@bottom', tone: 'yellow' }),
            harness({ dim: true }), tool({ dim: true })
          ];
        }
      },
      {
        chapter: 'Giving it a tool',
        title: 'Two model calls, one answer',
        text: '<p>Look at what actually happened, in order. The model was called <b>twice</b>, and your code ran in between:</p>' +
          '<ol><li>Call 1 — model reads the question, writes a tool call.</li><li>Your code runs <code>get_weather</code>.</li><li>Call 2 — model reads question + call + result, writes the answer.</li></ol>' +
          '<p>The model decided <i>whether</i> to use the tool and <i>what to ask</i>. Your code decided <i>how</i> to run it. That split of responsibilities is the heart of every agent.</p>',
        scene: function (S) {
          return [
            title('The timeline: model, code, model'),
            user({ dim: true }), llm({ dim: true }),
            reply('Yes — 80% chance of rain and about 14 °C. Take an umbrella.', 'green', { dim: true, size: 15 }),
            S.box({ key: 'tm0', x: 60, y: 300, w: 250, h: 84, text: 'call 1\nmodel writes\nget_weather(...)', tone: 'purple', size: 14, bold: true, label: '①' }),
            S.box({ key: 'tm1', x: 375, y: 300, w: 250, h: 84, text: 'your code runs\nget_weather\n→ rain_prob 0.8', tone: 'yellow', size: 14, bold: true, label: '②' }),
            S.box({ key: 'tm2', x: 690, y: 300, w: 250, h: 84, text: 'call 2\nmodel writes\nthe final answer', tone: 'green', size: 14, bold: true, label: '③' }),
            S.arrow({ key: 'tmA', from: 'tm0@right', to: 'tm1@left', tone: 'muted' }),
            S.arrow({ key: 'tmB', from: 'tm1@right', to: 'tm2@left', tone: 'muted' }),
            note('If the model had needed another fact after ②, it could have written another tool call instead of an answer — and we would go round again. That "go round again" is the loop.', 440, 760)
          ];
        }
      },

      /* ================= chapter 3: the loop ================= */
      {
        chapter: 'The loop',
        title: 'Make it a loop',
        text: '<p>Turn that timeline into a cycle and you have an <span class="term">agent</span>:</p>' +
          '<ol><li><span class="c-purple">Call the model</span> with everything so far.</li><li><span class="c-orange">Look at the output.</span> Is it a tool call, or plain text?</li><li>Tool call → <b>your code runs the tool</b>, appends the result, and goes back to 1.</li><li>Plain text → that is the <span class="c-green">final answer</span>. Stop.</li></ol>' +
          '<p>The model decides how many laps are needed. For the umbrella it was one tool lap; for the booking it will be more.</p>' +
          '<div class="note analogy">A new assistant on the phone with you. They can\'t see the booking system, but they can ask you "could you look up X?", wait for your answer, and decide what to ask next — until they can give you a final answer.</div>',
        scene: function (S) {
          return [
            title('An agent is an LLM in a loop'),
            loopParts({ flow: true }),
            note('One lap = one model call (+ one round of tools). The loop keeps going while the model keeps asking for tools.', 470, 330)
          ];
        }
      },
      {
        chapter: 'The loop',
        title: 'The context window grows each lap',
        text: '<p>Every lap adds messages to the conversation. For the umbrella question, after both laps the <span class="term">context window</span> holds four messages:</p>' +
          '<ol><li><span class="c-accent">user</span> — the question</li><li><span class="c-orange">assistant</span> — the tool call</li><li><span class="c-yellow">tool</span> — the result</li><li><span class="c-green">assistant</span> — the final answer</li></ol>' +
          '<p>This growing list is the agent\'s short-term memory. The model has no other memory: <b>if it is not in the context, the model does not know it</b>.</p>' +
          '<div class="note scale">A coding agent like Claude Code can run hundreds of laps on one task. The context then holds tens of thousands of tokens of tool results, and managing it becomes its own problem (lesson 5, Agent Memory).</div>',
        scene: function (S) {
          return [
            title('Each lap appends to the conversation'),
            loopParts(),
            context(4, { stagger: true, last: true })
          ];
        }
      },
      {
        chapter: 'The loop',
        title: 'How the loop knows to stop',
        text: '<p>The normal <span class="term">stopping condition</span> is simple: <b>the model replies with text and no tool call</b>. That is the model saying "I have what I need — here is the answer."</p>' +
          '<p>So the model chooses when to stop, just as it chose which tool to call. Your code only checks which kind of output came back.</p>',
        scene: function (S) {
          return [
            title('Plain text, no tool call → the loop ends', 'green'),
            loopParts({ on: 'ans' }),
            context(4, { last: true })
          ];
        }
      },
      {
        chapter: 'The loop',
        title: 'A safety stop, just in case',
        text: '<p>What if the model never stops — calling the same tool again and again, or a tool keeps failing? Every lap costs money and time.</p>' +
          '<p>So real harnesses add a hard limit: <span class="c-red">at most ' + MAX_STEPS + ' laps</span> (or a token or time budget). If it is hit, the loop ends and you report that the agent gave up.</p>' +
          '<div class="note warn">"The model decides when to stop" does not mean "trust it to stop". The model chooses the normal exit; your code always owns the emergency exit.</div>',
        scene: function (S) {
          return [
            title('Your code always keeps an emergency exit'),
            loopParts({ on: 'decide' }),
            S.box({ key: 'guard', x: 720, y: 100, w: 240, h: 60, text: 'laps ≥ ' + MAX_STEPS + ' → stop anyway', tone: 'red', bold: true, size: 15, label: 'safety limit', pulse: true }),
            S.arrow({ key: 'aG', from: 'guard@left', to: 'llm@right', tone: 'red', dashed: true }),
            context(4)
          ];
        }
      },
      {
        chapter: 'The loop',
        title: 'The loop in real code: calling the model',
        text: '<p>Here is the whole loop with the Anthropic Python SDK. It is about 20 lines. The diagram has moved to the right so you can match code to boxes.</p>' +
          '<p>Highlighted: the <code>for</code> loop with its safety limit, and the call itself. <code>tools=TOOLS</code> sends the tool descriptions; <code>messages</code> is the growing conversation. The reply is appended to <code>messages</code> straight away.</p>',
        scene: function (S) { return [title('agent.py: call the model'), codeScene([5, 6, 7, 8, 9, 10], 'llm')]; }
      },
      {
        chapter: 'The loop',
        title: 'The loop in real code: the stop check',
        text: '<p>Two lines decide everything. The API labels each response with a <code>stop_reason</code>. If it is <code>"tool_use"</code>, the model is waiting for a tool result. Anything else means it wrote plain text — so we <code>break</code>.</p>' +
          '<p>That is the <span class="term">stopping condition</span> from two steps ago, written as an <code>if</code>.</p>',
        scene: function (S) { return [title('agent.py: tool call or plain text?'), codeScene([12, 13], 'decide')]; }
      },
      {
        chapter: 'The loop',
        title: 'The loop in real code: running tools',
        text: '<p>For every tool call in the response, run the matching Python function, then wrap its output as a <code>tool_result</code> that points back at the call with <code>tool_use_id</code>.</p>' +
          '<p>All the results go back in one message, and the loop goes round. Lesson 2 (Tool Calling, Step by Step) takes these exact messages apart field by field.</p>',
        scene: function (S) { return [title('agent.py: run the tools, append, go again'), codeScene([15, 16, 17, 18, 19, 20, 21, 22], 'harness')]; }
      },

      /* ================= chapter 4: a goal with steps ================= */
      {
        chapter: 'A multi-step goal',
        title: 'A goal, three tools',
        text: '<p>Now the harder task: <span class="c-accent">"' + TASK + '"</span></p>' +
          '<p>The harness offers three <span class="term">tool</span>s: <code>get_weather</code>, <code>search_restaurants</code> and <code>book_table</code>. Nobody tells the model which order to use them in, or whether to use them all.</p>' +
          '<p>The system prompt adds one rule: treat <code>rain_prob ≥ ' + RAIN_LINE + '</code> as "it will rain".</p>',
        scene: function (S) {
          return [
            title('The model has to plan its own path'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(),
            S.text({ key: 'q', x: 630, y: 260, anchor: 'center', w: 560, cls: 'wrap center neutraltext', size: 15, text: 'Which tool first? Is booking even allowed? The answer depends on facts the model does not have yet — so it cannot plan everything up front.' })
          ];
        }
      },
      {
        chapter: 'A multi-step goal',
        title: 'Lap 1: check the condition first',
        text: '<p>The model reasons that the booking depends on the weather, so it starts there. Lap 1: it writes <code>get_weather(city="Paris", date="tomorrow")</code>.</p>' +
          '<p>Your code runs it and the result comes back: <span class="c-yellow">rain_prob 0.8</span>, the same forecast as before.</p>' +
          '<p>Nobody hard-coded "check weather first". The model inferred it from the words "if it won\'t rain".</p>',
        scene: function (S) {
          var t = trace(WEATHER.rain_prob);
          return [
            title('Lap 1: the model checks the weather'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(1),
            traceRows(t, 1, { glowRes: 0 })
          ];
        }
      },
      {
        chapter: 'A multi-step goal',
        title: 'Lap 2: the model decides not to book',
        text: '<p>Lap 2: the model reads <code>rain_prob 0.8</code>. That is ≥ ' + RAIN_LINE + ', so by its instructions it <b>will rain</b> — the condition in the task has failed.</p>' +
          '<p>So it does <i>not</i> call <code>search_restaurants</code> or <code>book_table</code>. It writes a plain-text answer, and the loop stops after <b>' + trace(WEATHER.rain_prob).calls + ' tool call</b>.</p>' +
          '<p>This is the difference from a fixed script: the path depended on what the first tool returned.</p>',
        scene: function (S) {
          var t = trace(WEATHER.rain_prob);
          return [
            title('The forecast changes the plan'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(1),
            traceRows(t, 1, { final: true })
          ];
        }
      },
      {
        chapter: 'A multi-step goal',
        title: 'What if tomorrow were dry?',
        text: '<p>Same task, same tools — but suppose the forecast said <span class="c-yellow">rain_prob 0.1</span>.</p>' +
          '<p>Lap 2 now goes differently. The condition holds, so the model calls <code>search_restaurants(near="Louvre", party_size=2, time="19:00")</code>. Notice it turned "2", "7pm" and "near the Louvre" from your sentence into arguments.</p>' +
          '<p>Two candidates come back, each with an <code>id</code> the model will need next.</p>',
        scene: function (S) {
          var t = trace(0.1);
          return [
            title('A different forecast, a different path'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(2),
            traceRows(t, 2, { glowRes: 1 })
          ];
        }
      },
      {
        chapter: 'A multi-step goal',
        title: 'Lap 3 books, lap 4 reports',
        text: '<p>Lap 3: the model picks the first result and calls <code>book_table(restaurant_id="r_17", ...)</code>. It copied <code>r_17</code> from lap 2\'s result — that only works because the result is in the context window.</p>' +
          '<p>Lap 4: the booking is confirmed, nothing is left to do, so the model writes the final answer with the reference number. <b>' + trace(0.1).calls + ' tool calls, 4 model calls.</b></p>',
        scene: function (S) {
          var t = trace(0.1);
          return [
            title('Each result feeds the next call'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(3),
            traceRows(t, 3, { final: true })
          ];
        }
      },
      {
        chapter: 'A multi-step goal',
        title: 'Try it: move the forecast',
        text: '<p>Drag the slider to change what <code>get_weather</code> returns. The trace on the right is rebuilt from the agent\'s rule each time.</p>' +
          '<p>Below ' + RAIN_LINE + ' the agent takes the long path (3 tool calls). At ' + RAIN_LINE + ' or above it stops after 1. The <b>code of the harness never changes</b> — only the data does, and the model picks the path.</p>' +
          '<div class="note">This slider fakes the model with a fixed rule so you can see the branching. A real model is not a hard threshold: at 0.49 it might mention the risk and ask you first. That flexibility is the point of using a model — and also why agents are harder to test.</div>',
        scene: function (S, ctx) {
          var p = ctx.state.rain == null ? WEATHER.rain_prob : ctx.state.rain;
          var t = trace(p);
          return [
            title('The data picks the path; the loop stays the same'),
            S.box({ key: 'user', x: 40, y: 72, w: 925, h: 48, text: TASK, tone: 'accent', size: 15, bold: true }),
            toolbox(t.calls),
            S.html({
              key: 'ui', x: 40, y: 410, w: 250, h: 110,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">get_weather returns<br>rain_prob = <span id="rv">0.80</span></div>' +
                '<input id="rs" type="range" min="0" max="1" step="0.05" value="0.8" style="width:100%">' +
                '<div style="font-size:12px;color:var(--muted);margin-top:4px">rule: ≥ 0.5 means "will rain"</div>'
            }),
            traceRows(t, 3, { final: true })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#rs'), out = el.querySelector('#rv');
          if (!s) return;
          var p = ctx.state.rain == null ? WEATHER.rain_prob : ctx.state.rain;
          s.value = String(p);
          out.textContent = p.toFixed(2);
          function onInput() {
            ctx.state.rain = Math.round(parseFloat(s.value) * 100) / 100;
            out.textContent = ctx.state.rain.toFixed(2);
            ctx.refresh();
          }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },

      /* ================= chapter 5: what makes an agent ================= */
      {
        chapter: 'What makes an agent',
        title: 'Four ingredients',
        text: '<p>Strip away the details and every agent in this section is built from the same four parts:</p>' +
          '<ol><li><span class="c-purple">A model</span> that can write tool calls as well as text.</li><li><span class="c-yellow">Tools</span> — functions your code is willing to run for it.</li><li><span class="c-orange">A loop</span> in your harness that runs tools and feeds results back.</li><li><span class="c-accent">A goal and a stopping condition</span> — what "done" means, plus a safety limit.</li></ol>' +
          '<p>Remove any one and you are back to a chatbot: no tools → it can only talk; no loop → one tool call at most; no stop → it never finishes.</p>',
        scene: function (S) {
          var names = [['model', 'writes text\nor tool calls', 'purple'], ['tools', 'functions your\ncode will run', 'yellow'], ['loop', 'run · append ·\ncall again', 'orange'], ['goal + stop', 'what "done" means\n+ a lap limit', 'accent']];
          return [
            title('Model + tools + loop + goal = agent'),
            names.map(function (n, i) {
              return S.box({ key: 'ing' + i, x: 40 + i * 235, y: 200, w: 215, h: 130, text: n[1], tone: n[2], size: 15, label: n[0], delay: i * 120 });
            }),
            note('An agent is not a special kind of model. It is an ordinary model inside an ordinary program that keeps calling it.', 400, 680)
          ];
        }
      },
      {
        chapter: 'What makes an agent',
        title: 'Chatbot, workflow, agent',
        text: '<p>The real question is <b>who decides the next step</b>.</p>' +
          '<ul><li><span class="term">chatbot</span> — nobody. One call, done.</li><li><span class="term">workflow</span> — <i>your code</i>. "Always get the weather, then always search, then always book." Predictable and cheap, but it cannot adapt.</li><li><span class="term">agent</span> — <i>the model</i>, at run time, based on what each tool returned. Flexible, but less predictable.</li></ul>' +
          '<div class="note key">Use the simplest one that works. If you can write the steps down in advance, a workflow is usually better. Reach for an agent when the path genuinely depends on what you find along the way.</div>',
        scene: function (S) {
          var cols = [
            ['chatbot', 'one call\nno tools', 'nobody', 'muted'],
            ['workflow', 'fixed steps\nwritten in code', 'your code', 'neutral'],
            ['agent', 'loop with tools\nmodel picks steps', 'the model', 'orange']
          ];
          var out = [title('Who decides what happens next?')];
          cols.forEach(function (c, i) {
            var x = 70 + i * 300;
            out.push(S.box({ key: 'sp' + i, x: x, y: 150, w: 260, h: 100, text: c[1], tone: c[3], size: 15, bold: true, label: c[0], glow: i === 2 }));
            out.push(S.token({ key: 'who' + i, x: x + 130, y: 300, anchor: 'top', text: 'next step: ' + c[2], tone: c[3], size: 14 }));
          });
          out.push(S.arrow({ key: 'spA', from: 'sp0@right', to: 'sp1@left', tone: 'muted' }));
          out.push(S.arrow({ key: 'spB', from: 'sp1@right', to: 'sp2@left', tone: 'muted' }));
          out.push(S.text({ key: 'more0', x: 70, y: 380, text: '← more predictable, cheaper', size: 14, tone: 'muted' }));
          out.push(S.text({ key: 'more1', x: 930, y: 380, anchor: 'tr', text: 'more flexible, riskier →', size: 14, tone: 'muted' }));
          out.push(note('The booking task needs an agent only because "if it won\'t rain" makes the path depend on a tool result. Even then, a workflow with one if-statement would work.', 450, 760));
          return out;
        }
      },
      {
        chapter: 'What makes an agent',
        title: 'Small errors compound',
        text: '<p>Each lap is a chance for something to go wrong: a wrong argument, a misread result, a tool that times out. Say each lap goes right <b>' + Math.round(PER_STEP * 100) + '%</b> of the time.</p>' +
          '<p>Then a task needing n laps all going right succeeds with probability <code>' + PER_STEP + 'ⁿ</code>: ' +
          LAPS.map(function (n, i) { return n + ' lap' + (n > 1 ? 's' : '') + ' → ' + (RELIAB[i] * 100).toFixed(1) + '%'; }).join(', ') + '.</p>' +
          '<p>That is why long agent runs need checks, retries and ways to recover — and why lesson 8 is about testing agents.</p>',
        deeper: '<p>This simple model assumes each lap fails independently, and that one failure ruins the task. Real agents can often notice an error in a tool result and recover on the next lap, which is a big part of why they work at all. But the compounding pressure is real: per-step reliability matters far more for a 50-step task than for a 2-step one.</p>',
        scene: function (S) {
          return [
            title('0.95 per lap, raised to the number of laps'),
            S.bars({ key: 'rel', x: 230, y: 110, w: 540, h: 300, values: RELIAB, labels: LAPS.map(function (n) { return n + (n > 1 ? ' laps' : ' lap'); }), max: 1, tone: 'green', hl: 3, digits: 3, label: 'chance every lap goes right' }),
            note('At 10 laps, a 95%-reliable step only gets the whole job right ' + (RELIAB[3] * 100).toFixed(1) + '% of the time.', 480, 640)
          ];
        }
      },
      {
        chapter: 'What makes an agent',
        title: 'Where this section goes next',
        text: '<p>You now have the whole skeleton: <b>an LLM in a loop with tools, a goal and a stopping condition</b>. Every later lesson zooms into one part of it:</p>' +
          '<ul><li><b>Tool calling</b> — the exact messages that go back and forth.</li><li><b>ReAct</b> — the model reasoning out loud between actions.</li><li><b>Planning</b>, <b>memory</b>, <b>MCP</b> for plugging in tools, <b>multi-agent</b> teams, and <b>guardrails</b> for keeping it all safe.</li></ul>' +
          '<div class="note scale">Production agents such as coding assistants, research agents and customer-support agents all use this same loop. What differs is the number of tools (from 3 to hundreds), the number of laps (from 1 to hundreds), and how carefully the harness checks each tool call before running it.</div>',
        scene: function (S) {
          var L = ['tool calling', 'ReAct loop', 'planning', 'memory', 'MCP', 'multi-agent', 'guardrails'];
          var out = [title('The agent loop is the skeleton of everything that follows'),
            S.box({ key: 'core', x: 500, y: 170, anchor: 'center', w: 340, h: 70, text: 'LLM + tools + loop + goal', tone: 'orange', bold: true, size: 18, glow: true })];
          L.forEach(function (n, i) {
            var x = 95 + i * 135;
            out.push(S.token({ key: 'nx' + i, x: x, y: 330, anchor: 'center', text: n, tone: i === 0 ? 'yellow' : 'neutral', size: 14, delay: i * 80 }));
            out.push(S.arrow({ key: 'nxA' + i, from: 'core@bottom', to: 'nx' + i + '@top', tone: 'muted', dashed: true }));
          });
          out.push(S.text({ key: 'nxl', x: 500, y: 372, anchor: 'top', text: 'lessons 2 – 8 of this section', size: 13, tone: 'muted', cls: 'center' }));
          return out;
        }
      }
    ],

    summary: [
      'An <b>LLM on its own</b> is text in → text out. It cannot know anything after its training cutoff and cannot act on the world, so it hedges or hallucinates.',
      'A <b>tool</b> is an ordinary function in your code. The model only <b>writes a request</b> to call it; your <b>harness</b> runs it and feeds the result back.',
      'An <b>agent</b> is that exchange in a <b>loop</b>: call the model → if it asked for tools, run them, append the results, call again → if it wrote plain text, stop.',
      'The <b>context window</b> (the growing message list) is the agent\'s only short-term memory — it is re-sent on every call.',
      'The model picks the path at run time (the rain forecast changed the booking trace from 1 tool call to 3). A <b>workflow</b> fixes the path in code; prefer it when you can.',
      'Always keep a <b>safety limit</b> on laps, and remember that small per-step error rates compound over long runs.'
    ],

    quiz: [
      {
        q: 'In the umbrella example, who actually contacts the weather service?',
        options: ['The model, during generation', 'Your harness code, after reading the model\'s tool call', 'The weather service contacts the model', 'Nobody — the model already knows the forecast'],
        answer: 1,
        why: 'The model only writes text — here, a structured request naming <code>get_weather</code> and its arguments. Your harness reads that request and calls the real function. That is also where you can refuse or check a call before running it.'
      },
      {
        q: 'In the booking task the forecast came back as rain_prob 0.8. Why were only 1 tool call and 2 model calls needed?',
        options: ['The harness was hard-coded to stop after one tool', 'The model ran out of context', 'The model saw the condition failed and replied with plain text, which ends the loop', 'book_table returned an error'],
        answer: 2,
        why: 'Lap 2 read the result, decided "it will rain", and wrote a normal answer instead of another tool call. Plain text with no tool call is the stopping condition. With rain_prob 0.1 the same harness made 3 tool calls.'
      },
      {
        q: 'Between model calls, how does the model "remember" the earlier tool result?',
        options: ['It stores it in its weights', 'The harness re-sends the whole conversation, including the result, on every call', 'The API keeps a hidden memory', 'It does not need to remember it'],
        answer: 1,
        why: 'Each model call is independent. The growing message list — the context window — is re-sent every time, and it is the only memory the model has. In lap 3 it could copy <code>r_17</code> only because lap 2\'s result was in that list.'
      },
      {
        q: 'What is the main difference between a workflow and an agent?',
        options: ['Workflows cannot use tools', 'Agents use a bigger model', 'In a workflow your code fixes the sequence of steps; in an agent the model picks the next step at run time', 'Agents never need a stopping condition'],
        answer: 2,
        why: 'Both can call tools and models. The difference is who decides the control flow. Workflows are more predictable and cheaper; agents adapt to what they find — which is only worth it when the path really depends on the results.'
      },
      {
        q: 'Each lap of an agent succeeds 95% of the time, independently. Roughly how likely is a 10-lap task to go right end to end?',
        options: ['95%', 'About 90%', 'About 60%', 'About 5%'],
        answer: 2,
        why: '0.95¹⁰ ≈ 0.599, so about 60%. Small per-step error rates multiply across laps, which is why agents need checks, retries and safety limits.'
      }
    ]
  });
})();
