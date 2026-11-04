/* Tool Calling, Step by Step — every message of one tool call, field by field:
   the tool definition, the request, the tool_use block, your code running it,
   the tool_result, and the second call. Then parallel calls and errors.
   Running example (docs/TOY-NUMBERS.md): "Should I take an umbrella in Paris tomorrow?" */

(function () {
  'use strict';

  /* ---------------- toy data, written once ---------------- */
  var Q = 'Should I take an umbrella in Paris tomorrow?';
  var WEATHER = { city: 'Paris', date: 'tomorrow', rain_prob: 0.8, temp_c: 14 };
  var W_JSON = JSON.stringify(WEATHER);
  var F_EXPR = '14 * 9 / 5 + 32';
  var F_VAL = 14 * 9 / 5 + 32;                 /* 57.2 */
  var PCT_EXPR = '0.15 * 84';
  var PCT_VAL = Math.round(0.15 * 84 * 1000) / 1000;   /* 12.6 */

  var TOOL_DEF = [
    '{',
    '  "name": "get_weather",',
    '  "description":',
    '    "Forecast for one city: chance of rain and temperature.",',
    '  "input_schema": {',
    '    "type": "object",',
    '    "properties": {',
    '      "city": {"type": "string",',
    '               "description": "City name, e.g. Paris"},',
    '      "date": {"type": "string",',
    '               "enum": ["today", "tomorrow"]}',
    '    },',
    '    "required": ["city", "date"]',
    '  }',
    '}'
  ].join('\n');

  var REQUEST = [
    '{',
    '  "model": "claude-opus-5-5",',
    '  "max_tokens": 16000,',
    '  "tools": [ { "name": "get_weather", ... } ],',
    '  "messages": [',
    '    {"role": "user",',
    '     "content": "' + Q + '"}',
    '  ]',
    '}'
  ].join('\n');

  var RESPONSE = [
    '{',
    '  "role": "assistant",',
    '  "content": [',
    '    {"type": "text",',
    '     "text": "Let me check the forecast."},',
    '    {"type": "tool_use",',
    '     "id": "toolu_01A",',
    '     "name": "get_weather",',
    '     "input": {"city": "Paris", "date": "tomorrow"}}',
    '  ],',
    '  "stop_reason": "tool_use"',
    '}'
  ].join('\n');

  var RUN_CODE = [
    'TOOLS_BY_NAME = {"get_weather": get_weather,',
    '                 "calculator": calculator}',
    '',
    'def run_tool(block):',
    '    fn = TOOLS_BY_NAME.get(block.name)',
    '    if fn is None:',
    '        return error(block.id, f"unknown tool {block.name}")',
    '    try:',
    '        validate(block.input, SCHEMAS[block.name])',
    '        out = fn(**block.input)',
    '    except Exception as e:',
    '        return error(block.id, str(e))',
    '    return {"type": "tool_result",',
    '            "tool_use_id": block.id,',
    '            "content": json.dumps(out)}'
  ].join('\n');

  var M1_JSON = '[{"type":"text","text":"Let me check the forecast."},{"type":"tool_use","id":"toolu_01A","name":"get_weather","input":{"city":"Paris","date":"tomorrow"}}]';
  var M2_JSON = '[{"type":"tool_result","tool_use_id":"toolu_01A","content":' + JSON.stringify(W_JSON) + '}]';
  function tok(s) { return Math.round(s.length / 4); }       /* rough rule: ~4 characters per token */
  var T_TOOLS = tok(TOOL_DEF.replace(/\s+/g, ' ')), T_Q = tok(Q), T_M1 = tok(M1_JSON), T_M2 = tok(M2_JSON);
  var CALL1 = T_TOOLS + T_Q, CALL2 = T_TOOLS + T_Q + T_M1 + T_M2;

  /* ---------------- shared pieces ---------------- */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, x, y, w, o) {
    o = o || {};
    return LV.S.text({ key: o.key || 'note', x: x, y: y, anchor: o.anchor || 'top', w: w, cls: 'wrap ' + (o.left ? '' : 'center ') + 'neutraltext', size: o.size || 14, text: t });
  }
  var noLig = 'font-variant-ligatures: none';

  /* chapter 1: the definition, with annotations on the right */
  function defScene(hl, on) {
    var S = LV.S;
    var notes = [
      ['name', 'what the model writes to ask for it', 'yellow', 100],
      ['description', 'when and why to use it — the model reads this', 'orange', 205],
      ['input_schema', 'the arguments, as JSON Schema', 'purple', 320]
    ];
    var out = [S.code({ key: 'def', x: 40, y: 72, w: 560, h: 380, title: 'tool definition (JSON)', lang: 'json', hl: hl, code: TOOL_DEF, style: noLig })];
    notes.forEach(function (n, i) {
      out.push(S.box({ key: 'an' + i, x: 650, y: n[3], w: 310, h: 64, text: n[1], tone: n[2], size: 14, label: n[0], glow: on === i, dim: on != null && on !== i }));
    });
    return out;
  }

  /* chapter 2: question → model → response JSON */
  function askParts(o) {
    o = o || {};
    var S = LV.S;
    return [
      S.box({ key: 'm0', x: 40, y: 96, w: 380, h: 64, text: 'user: ' + Q, tone: 'accent', size: 14, label: 'message sent', dim: o.dimQ }),
      S.box({ key: 'llm', x: 130, y: 220, w: 200, h: 64, text: 'model', tone: 'purple', bold: true, size: 20, dim: o.dimM, glow: o.glowM }),
      S.arrow({ key: 'aQM', from: 'm0@bottom', to: 'llm@top', tone: 'accent' }),
      S.arrow({ key: 'aMR', from: 'llm@right', to: 'resp@left', tone: 'orange', flow: o.flow }),
      S.code({ key: 'resp', x: 480, y: 72, w: 490, h: 330, title: 'response (JSON)', lang: 'json', hl: o.hl || [], code: RESPONSE, style: noLig })
    ];
  }

  /* chapter 3: the run pipeline */
  var PIPE = [
    ['tool_use', 'block from\nthe model', 'orange'],
    ['look up', 'name →\nfunction', 'neutral'],
    ['validate', 'check input\nvs schema', 'red'],
    ['execute', 'call the real\nfunction', 'yellow'],
    ['wrap', 'tool_result\nwith the id', 'green']
  ];
  function runScene(hl, on, detail) {
    var S = LV.S, out = [];
    PIPE.forEach(function (p, i) {
      out.push(S.box({ key: 'pp' + i, x: 30 + i * 192, y: 92, w: 160, h: 66, text: p[1], tone: p[2], size: 13.5, bold: true, label: p[0], glow: on === i, dim: on != null && on !== i }));
      if (i > 0) out.push(S.arrow({ key: 'ppA' + i, from: 'pp' + (i - 1) + '@right', to: 'pp' + i + '@left', tone: 'muted', gap: 3, flow: on === i }));
    });
    out.push(S.code({ key: 'run', x: 30, y: 190, w: 570, h: 370, title: 'harness.py', lang: 'py', hl: hl, code: RUN_CODE, size: 12.5, style: noLig }));
    if (detail) out.push(detail);
    return out;
  }

  /* chapter 4: the message list */
  var MSGS = [
    { t: 'user\n' + Q, tone: 'accent', h: 56 },
    { t: 'assistant\ntext: "Let me check the forecast."\ntool_use  id=toolu_01A  get_weather(Paris, tomorrow)', tone: 'orange', h: 76 },
    { t: 'user\ntool_result  tool_use_id=toolu_01A\n' + W_JSON, tone: 'yellow', h: 76 },
    { t: 'assistant\ntext: "Yes — 80% chance of rain, about 14 °C.\nTake an umbrella."', tone: 'green', h: 76 }
  ];
  function stack(n, o) {
    o = o || {};
    var S = LV.S, out = [S.region({ key: 'stk', x: 30, y: 72, w: 560, h: 380, title: 'messages[]', tone: 'neutral' })];
    var y = 106;
    for (var i = 0; i < n; i++) {
      var m = MSGS[i];
      out.push(S.box({ key: i === 0 ? 'm0' : 'm' + i, x: 50, y: y, w: 520, h: m.h, text: m.t, tone: m.tone, size: 13, mono: i > 0, align: 'left', glow: o.glow === i, dim: o.dim && o.dim.indexOf(i) >= 0, delay: o.stagger ? i * 120 : 0 }));
      y += m.h + 14;
    }
    return out;
  }

  /* interactive: what does the model emit? */
  var ASK = [
    { q: Q, kind: 'tool', out: 'tool_use  get_weather\ninput: {"city": "Paris", "date": "tomorrow"}', stop: 'tool_use', why: 'The question is about rain in a city on a day — exactly what the get_weather description says it is for.' },
    { q: 'What is 15% of 84?', kind: 'tool', out: 'tool_use  calculator\ninput: {"expression": "' + PCT_EXPR + '"}', stop: 'tool_use', why: 'Arithmetic matches the calculator description. Your code evaluates it: ' + PCT_EXPR + ' = ' + PCT_VAL + '.' },
    { q: 'Write a haiku about rain.', kind: 'text', out: 'text: "Grey roofs drum softly /\nthe Seine wears a coat of rings /\numbrellas bloom up."', stop: 'end_turn', why: 'No tool helps with a poem, so the model just writes text. stop_reason end_turn — no loop needed.' }
  ];

  LV.create({
    glossary: {
      'tool definition': 'A small JSON object you send with every request: the tool\'s name, a description of when to use it, and a JSON Schema for its arguments.',
      'JSON Schema': 'A standard way to describe the shape of JSON data: which fields exist, their types, which are required, and which values are allowed.',
      'tool_use block': 'The part of the model\'s response that asks for a tool: {"type": "tool_use", "id", "name", "input"}. The input is a JSON object matching the schema.',
      'stop_reason': 'A field on every response saying why the model stopped generating. "tool_use" = it is waiting for a tool result; "end_turn" = it has finished its reply.',
      'tool_result': 'The block your code sends back: {"type": "tool_result", "tool_use_id", "content"}. It carries the tool\'s output to the model.',
      'tool_use_id': 'The id of the tool_use block this result answers. It is how the model matches results to calls, especially when there are several.',
      'stateless': 'The API keeps no memory between requests. Each call must include the whole conversation so far.',
      'harness': 'Your program around the model: it sends requests, runs the tools the model asks for, and sends the results back.',
      'parallel tool calls': 'Several tool_use blocks in one response. Your code runs them all and returns all the results together in a single message.',
      'is_error': 'A flag on a tool_result that tells the model the tool failed. The content explains what went wrong so the model can try again or change course.',
      'tool_choice': 'A request option that controls tool use: "auto" (the model decides, the default) or "none" (no tools this turn).'
    },

    steps: [
      /* ================= chapter 1: the tool definition ================= */
      {
        chapter: 'The tool definition',
        title: 'Three questions from last lesson',
        text: '<p>In <b>From Chatbot to Agent</b> the model "wrote a request" — <code>get_weather(city="Paris", date="tomorrow")</code> — and your code ran it. That skipped three questions:</p>' +
          '<ol><li>How does the model <b>know</b> <code>get_weather</code> exists?</li><li>What <b>exactly</b> does it write, so your code can read it reliably?</li><li>How does the result get <b>back in</b>?</li></ol>' +
          '<p>This lesson answers all three by showing every message that goes back and forth, field by field, using the Anthropic Messages API. Other APIs use different field names for the same ideas (step 27).</p>',
        scene: function (S) {
          return [
            title('One tool call, every message shown'),
            S.box({ key: 'm0', x: 40, y: 140, w: 260, h: 80, text: Q, tone: 'accent', size: 15, label: 'you' }),
            S.box({ key: 'llm', x: 390, y: 148, w: 220, h: 64, text: 'model', tone: 'purple', bold: true, size: 20 }),
            S.box({ key: 'callx', x: 700, y: 148, w: 260, h: 64, text: 'get_weather(\n"Paris", "tomorrow")', mono: true, tone: 'orange', size: 14, label: 'a tool call' }),
            S.arrow({ key: 'aQM', from: 'm0@right', to: 'llm@left', tone: 'accent' }),
            S.arrow({ key: 'aMR', from: 'llm@right', to: 'callx@left', tone: 'orange' }),
            S.token({ key: 'qq0', x: 500, y: 290, anchor: 'top', text: '① how does it know the tool exists?', tone: 'red', size: 14 }),
            S.token({ key: 'qq1', x: 830, y: 290, anchor: 'top', text: '② what exactly does it write?', tone: 'red', size: 14 }),
            S.token({ key: 'qq2', x: 500, y: 380, anchor: 'top', text: '③ how does the result get back in?', tone: 'red', size: 14 }),
            S.arrow({ key: 'aq0', from: 'qq0@top', to: 'llm@bottom', tone: 'red', dashed: true }),
            S.arrow({ key: 'aq1', from: 'qq1@top', to: 'callx@bottom', tone: 'red', dashed: true })
          ];
        }
      },
      {
        chapter: 'The tool definition',
        title: 'A tool is described in JSON',
        text: '<p>You describe each tool with a <span class="term">tool definition</span>: a small JSON object with three fields — <code>name</code>, <code>description</code> and <code>input_schema</code>.</p>' +
          '<p>This is the <i>only</i> thing the model knows about your tool. It never sees your Python function, its code, or the weather API behind it. Just this.</p>',
        scene: function (S) { return [title('The tool definition: name, description, input_schema'), defScene([])]; }
      },
      {
        chapter: 'The tool definition',
        title: 'name: the handle',
        text: '<p><code>name</code> is what the model will write when it wants this tool: <code>"get_weather"</code>. Your code uses that string to find the right function.</p>' +
          '<p>Keep it short, lower-case and obvious. It must be unique among your tools — two tools called <code>search</code> would leave your code guessing which one was meant.</p>',
        scene: function (S) { return [title('name — what the model writes to ask for it'), defScene([2], 0)]; }
      },
      {
        chapter: 'The tool definition',
        title: 'description: when to use it',
        text: '<p><code>description</code> is plain English, and it does most of the work. The model decides <b>whether</b> to call this tool by comparing your question with this sentence.</p>' +
          '<p>"Forecast for one city: chance of rain and temperature" makes it obvious that an umbrella question is a match — even though the word "umbrella" appears nowhere in it.</p>' +
          '<div class="note key">Write descriptions as if for a new colleague: what the tool does, when to use it, what it returns, and when <i>not</i> to use it. A vague description is the most common reason a model picks the wrong tool or none at all.</div>',
        scene: function (S) { return [title('description — the model reads this to decide'), defScene([3, 4], 1)]; }
      },
      {
        chapter: 'The tool definition',
        title: 'input_schema: the arguments',
        text: '<p><code>input_schema</code> is a <span class="term">JSON Schema</span>. It says the input is an object with two string fields, <code>city</code> and <code>date</code>, and both are <code>required</code>.</p>' +
          '<p><code>"enum": ["today", "tomorrow"]</code> restricts <code>date</code> to exactly two values, so the model cannot send <code>"next Tuesday"</code> to a weather API that only knows two days. Every constraint you write here is one less thing to go wrong.</p>' +
          '<div class="note">Field descriptions (like <code>"City name, e.g. Paris"</code>) are read by the model too. An example value is often the clearest instruction you can give.</div>',
        scene: function (S) { return [title('input_schema — the shape of the arguments'), defScene([5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 2)]; }
      },
      {
        chapter: 'The tool definition',
        title: 'The definition rides along with every request',
        text: '<p>The request has a <code>tools</code> list next to <code>messages</code>. Your tool definition goes there. Here it is shortened to <code>{ "name": "get_weather", ... }</code>; in reality it is the full object from the last four steps.</p>' +
          '<p>The API is <span class="term">stateless</span>: it does not remember your tools between calls. So the <code>tools</code> list is sent with <b>every</b> request, not just the first.</p>',
        scene: function (S) {
          return [
            title('The request: tools + messages'),
            S.code({ key: 'req', x: 40, y: 80, w: 600, h: 260, title: 'POST /v1/messages — request body', lang: 'json', hl: [4], code: REQUEST, style: noLig }),
            S.box({ key: 'llm', x: 720, y: 178, w: 220, h: 64, text: 'model', tone: 'purple', bold: true, size: 20 }),
            S.arrow({ key: 'aReq', from: 'req@right', to: 'llm@left', tone: 'accent', flow: true }),
            note('Highlighted: the tools list. The model gets the tool menu and the conversation in one request.', 340, 400, 600)
          ];
        }
      },
      {
        chapter: 'The tool definition',
        title: 'What the model actually reads',
        text: '<p>The model only ever reads <b>one long sequence of tokens</b>. The API turns your request into that sequence: the tool definitions are rendered as text first, then the system prompt, then the messages.</p>' +
          '<p>So "knowing a tool exists" is nothing magic: the description is literally in the input, like any other text. And models are fine-tuned on many examples of reading such definitions and writing tool calls in a fixed format.</p>' +
          '<div class="note scale">Each tool definition costs input tokens on every call. An agent with 50 detailed tools can spend thousands of tokens on the menu before reading a single word from the user — one reason large tool sets are loaded on demand (lesson 6, MCP).</div>',
        scene: function (S) {
          return [
            title('Everything becomes one token sequence'),
            S.box({ key: 'sq0', x: 40, y: 150, w: 430, h: 70, text: 'tool definitions (rendered as text)', tone: 'yellow', size: 15, bold: true }),
            S.box({ key: 'sq1', x: 490, y: 150, w: 170, h: 70, text: 'system prompt', tone: 'neutral', size: 15, bold: true }),
            S.box({ key: 'm0', x: 680, y: 150, w: 280, h: 70, text: 'user: ' + Q, tone: 'accent', size: 13.5 }),
            S.box({ key: 'llm', x: 390, y: 320, w: 220, h: 64, text: 'model', tone: 'purple', bold: true, size: 20 }),
            S.region({ key: 'seq', x: 28, y: 110, w: 944, h: 130, title: 'one sequence of tokens', tone: 'neutral' }),
            S.arrow({ key: 'aSeq', from: 'seq@bottom', to: 'llm@top', tone: 'muted', flow: true }),
            note('The model reads left to right, all of it, on every call — the tool menu included.', 500, 440, 640)
          ];
        }
      },

      /* ================= chapter 2: the model asks ================= */
      {
        chapter: 'The model asks',
        title: 'The response: a tool_use block',
        text: '<p>Here is the model\'s actual response. Its <code>content</code> is a list of <b>blocks</b>. The highlighted one is a <span class="term">tool_use block</span>:</p>' +
          '<ul><li><code>"name": "get_weather"</code> — which tool.</li><li><code>"input": {"city": "Paris", "date": "tomorrow"}</code> — the arguments, as JSON that matches your schema.</li><li><code>"id": "toolu_01A"</code> — a label for this call (step 17 shows why).</li></ul>' +
          '<p>This answers question ②: the model writes structured JSON, not free text, so your code can read it without guessing.</p>',
        scene: function (S) {
          return [title('The model replies with a tool_use block'), askParts({ hl: [6, 7, 8, 9], flow: true, glowM: true }),
            note('Same model, same tokens-in → tokens-out as always. It has been trained to write this exact structure when a tool fits.', 40, 330, 400, { anchor: 'tl', left: true })];
        }
      },
      {
        chapter: 'The model asks',
        title: 'stop_reason: "tool_use"',
        text: '<p>At the bottom of the response is <code>"stop_reason": "tool_use"</code>. The <span class="term">stop_reason</span> says <i>why</i> the model stopped generating.</p>' +
          '<p><code>"tool_use"</code> means: "I have paused mid-answer. Run the tool and give me the result before I continue." The other common value, <code>"end_turn"</code>, means the reply is finished.</p>' +
          '<p>This is the single field your loop checks — exactly the <code>if resp.stop_reason != "tool_use": break</code> from last lesson\'s code.</p>',
        scene: function (S) {
          return [title('stop_reason tells your code what to do next'), askParts({ hl: [11], dimQ: true }),
            S.token({ key: 'st0', x: 40, y: 340, text: '"tool_use" → run tools, call again', tone: 'orange', size: 14 }),
            S.token({ key: 'st1', x: 40, y: 390, text: '"end_turn" → the answer is done', tone: 'green', size: 14 })];
        }
      },
      {
        chapter: 'The model asks',
        title: 'It can talk before it calls',
        text: '<p>The first block is ordinary <code>text</code>: <code>"Let me check the forecast."</code> A response can mix text blocks and tool_use blocks, in any order.</p>' +
          '<p>Apps often show that text to the user as a progress update while the tool runs. It is not required — some responses contain only a tool_use block.</p>' +
          '<div class="note warn">Do not search the text for the tool call. The call lives in the <code>tool_use</code> block; the text block is just commentary. Always loop over <code>content</code> and check each block\'s <code>type</code>.</div>',
        scene: function (S) {
          return [title('content is a list of blocks: text, then tool_use'), askParts({ hl: [4, 5], dimQ: true })];
        }
      },
      {
        chapter: 'The model asks',
        title: 'Where the arguments came from',
        text: '<p>The model filled the schema from your sentence. <span class="c-accent">"Paris"</span> became <code>city</code>. <span class="c-accent">"tomorrow"</span> became <code>date</code> — and it is one of the two values the <code>enum</code> allows.</p>' +
          '<p>This is the model\'s real contribution: turning loose human language into precise, schema-shaped arguments. If the user had said "this time tomorrow in the French capital", it would still produce <code>{"city": "Paris", "date": "tomorrow"}</code>.</p>',
        scene: function (S) {
          var words = ['Should', 'I', 'take', 'an', 'umbrella', 'in', 'Paris', 'tomorrow?'];
          var xs = [], cx = 40;
          words.forEach(function (w) { xs.push(cx); cx += w.length * 8.2 + 30; });
          var out = [title('From words in the question to fields in the input'), askParts({ hl: [9], dimQ: true, dimM: true })];
          words.forEach(function (w, i) {
            out.push(S.token({ key: 'w' + i, x: xs[i], y: 430, text: w, tone: (i === 6 || i === 7) ? 'accent' : 'muted', size: 13, dim: !(i === 6 || i === 7) }));
          });
          out.push(S.token({ key: 'f0', x: xs[6] + 20, y: 520, anchor: 'top', text: '"city": "Paris"', tone: 'orange', size: 14 }));
          out.push(S.token({ key: 'f1', x: xs[7] + 150, y: 520, anchor: 'top', text: '"date": "tomorrow"', tone: 'orange', size: 14 }));
          out.push(S.arrow({ key: 'af0', from: 'w6@bottom', to: 'f0@top', tone: 'accent' }));
          out.push(S.arrow({ key: 'af1', from: 'w7@bottom', to: 'f1@top', tone: 'accent' }));
          return out;
        }
      },
      {
        chapter: 'The model asks',
        title: 'Nothing has run yet',
        text: '<p>Pause here. The API request has finished and a response has come back. But the weather service has <b>not been contacted</b>. No tool has run.</p>' +
          '<p>The model wrote a JSON request and stopped. It cannot run code, open a network connection, or reach your database. Everything from here on is <b>your code\'s job</b>.</p>' +
          '<div class="note warn">This is the most common misunderstanding about tool calling. "The model called the weather API" really means "the model asked, and our code called the weather API". That gap is also your safety barrier: your code can check, refuse or ask a human before anything happens.</div>',
        scene: function (S) {
          return [title('The model asked. Nobody has acted.', 'red'), askParts({ hl: [6, 7, 8, 9], dimQ: true, dimM: true }),
            S.box({ key: 'svc', x: 130, y: 380, w: 200, h: 70, text: 'weather service', tone: 'yellow', size: 15, bold: true, label: 'not contacted yet', dim: true }),
            S.token({ key: 'nope', x: 230, y: 480, anchor: 'top', text: 'no tool has run', tone: 'red', size: 14, pulse: true })];
        }
      },

      /* ================= chapter 3: your code runs it ================= */
      {
        chapter: 'Your code runs it',
        title: 'Look the tool up by name',
        text: '<p>Your <span class="term">harness</span> loops over the response\'s blocks. For each <code>tool_use</code> block it takes <code>block.name</code> — <code>"get_weather"</code> — and looks it up in a plain dictionary of functions.</p>' +
          '<p>If the name is not there (models occasionally invent a tool), it does not crash: it sends back an error result, which the next steps cover.</p>',
        scene: function (S) {
          return [title('Step 1 of running a tool: find the function'),
            runScene([1, 2, 5, 6, 7], 1, S.box({ key: 'det', x: 640, y: 230, w: 330, h: 120, text: 'block.name = "get_weather"\n↓\nTOOLS_BY_NAME["get_weather"]\n= your get_weather function', mono: true, size: 12.5, tone: 'neutral', label: 'a plain dictionary lookup' }))];
        }
      },
      {
        chapter: 'Your code runs it',
        title: 'Validate before you trust',
        text: '<p>Next, check <code>block.input</code> against the schema. Is <code>city</code> a string? Is <code>date</code> one of the allowed values?</p>' +
          '<p>Models follow schemas very reliably, but the input is still <b>model-generated text</b>. Treat it like data from a web form: check it before it goes anywhere near a database or a payment.</p>' +
          '<div class="note warn">For tools with side effects — <code>book_table</code>, sending email, deleting files — validation is not enough. Also check permissions, and often ask the user to confirm. Lesson 8 (Guardrails) returns to this.</div>',
        deeper: '<p>Some APIs can enforce the schema during generation (on the Anthropic API, set <code>"strict": true</code> on the tool definition), which guarantees the input parses and matches. Even then, "valid JSON" is not the same as "safe to run": a perfectly-formed <code>book_table</code> call for the wrong restaurant is still wrong.</p>',
        scene: function (S) {
          return [title('Step 2: check the input'),
            runScene([9], 2, S.box({ key: 'det', x: 640, y: 230, w: 330, h: 120, text: 'city = "Paris"      string ✓\ndate = "tomorrow"   in enum ✓\nrequired fields     present ✓', mono: true, size: 12.5, tone: 'red', label: 'checked against input_schema' }))];
        }
      },
      {
        chapter: 'Your code runs it',
        title: 'Execute the real function',
        text: '<p>Only now does anything happen in the world. <code>fn(**block.input)</code> becomes <code>get_weather(city="Paris", date="tomorrow")</code>, which calls the weather service.</p>' +
          '<p>It returns an ordinary Python dict: <span class="c-yellow">rain_prob 0.8, temp_c 14</span>. Your function can be anything — an HTTP call, a SQL query, a calculation — as long as it returns something you can turn into text.</p>',
        scene: function (S) {
          return [title('Step 3: run it — this is where the world is touched'),
            runScene([10], 3, S.box({ key: 'det', x: 640, y: 230, w: 330, h: 120, text: 'get_weather(city="Paris",\n            date="tomorrow")\n↓\n{"rain_prob": 0.8, "temp_c": 14, ...}', mono: true, size: 12.5, tone: 'yellow', label: 'what actually runs' }))];
        }
      },
      {
        chapter: 'Your code runs it',
        title: 'Wrap it as a tool_result',
        text: '<p>The output goes back to the model as a <span class="term">tool_result</span> block with three fields:</p>' +
          '<ul><li><code>"type": "tool_result"</code></li><li><code>"tool_use_id": "toolu_01A"</code> — the <code>id</code> from the tool_use block.</li><li><code>"content"</code> — the output, as a string (here, the dict serialised with <code>json.dumps</code>).</li></ul>' +
          '<p>The model will read <code>content</code> as text, so make it short and clear. A 2 MB raw API response would bury the one number that matters.</p>',
        scene: function (S) {
          return [title('Step 4: package the output for the model'),
            runScene([13, 14, 15], 4, S.code({ key: 'det', x: 640, y: 230, w: 330, h: 150, title: 'tool_result block', lang: 'json', code: '{\n  "type": "tool_result",\n  "tool_use_id": "toolu_01A",\n  "content": "{\\"rain_prob\\": 0.8,\n              \\"temp_c\\": 14, ...}"\n}', size: 12, style: noLig }))];
        }
      },
      {
        chapter: 'Your code runs it',
        title: 'The id ties result to call',
        text: '<p>The <span class="term">tool_use_id</span> in the result must equal the <code>id</code> of the call it answers: <code>toolu_01A</code> ↔ <code>toolu_01A</code>.</p>' +
          '<p>With one call it seems like bookkeeping. But a response can contain several tool calls (chapter 5), and results may finish in any order. The id is how the model knows which forecast belongs to which question.</p>' +
          '<div class="note">The API rejects a request where a tool_use block has no matching tool_result. Every call the model makes must get an answer — even if the answer is an error.</div>',
        scene: function (S) {
          return [
            title('Every tool_use gets a tool_result with the same id'),
            S.box({ key: 'pp0', x: 60, y: 120, w: 360, h: 120, text: 'tool_use\nid: "toolu_01A"\nname: "get_weather"\ninput: {"city": "Paris", ...}', mono: true, size: 13, tone: 'orange', label: 'from the model', align: 'left' }),
            S.box({ key: 'pp4', x: 580, y: 120, w: 360, h: 120, text: 'tool_result\ntool_use_id: "toolu_01A"\ncontent: "{\\"rain_prob\\": 0.8, ...}"', mono: true, size: 13, tone: 'green', label: 'from your code', align: 'left' }),
            S.token({ key: 'id0', x: 240, y: 300, anchor: 'top', text: 'toolu_01A', tone: 'orange', size: 16, glow: true }),
            S.token({ key: 'id1', x: 760, y: 300, anchor: 'top', text: 'toolu_01A', tone: 'green', size: 16, glow: true }),
            S.arrow({ key: 'aid', from: 'id0@right', to: 'id1@left', tone: 'orange', both: true, label: 'must match', labelDy: -14, width: 2.5 }),
            note('The id is generated by the API, unique per call. Your code just copies it across.', 500, 400, 640)
          ];
        }
      },

      /* ================= chapter 4: the result goes back ================= */
      {
        chapter: 'The result goes back',
        title: 'The conversation so far',
        text: '<p>Your code now appends two entries to <code>messages</code>:</p>' +
          '<ol><li>The model\'s whole response, as an <span class="c-orange">assistant</span> message (text + tool_use).</li><li>A new <span class="c-yellow">user</span> message holding the tool_result.</li></ol>' +
          '<p>Three messages, each with a role. This list <b>is</b> the context window from last lesson, written as data.</p>',
        scene: function (S) {
          return [title('messages[] after one tool round'), stack(3, { stagger: true }),
            S.box({ key: 'llm', x: 680, y: 150, w: 260, h: 70, text: 'model', tone: 'purple', bold: true, size: 20, dim: true }),
            note('Message 1 came from the person, message 2 from the model, message 3 from your code. All three will be sent on the next call.', 810, 270, 300, { key: 'note' })];
        }
      },
      {
        chapter: 'The result goes back',
        title: 'Why the result is a "user" message',
        text: '<p>The conversation alternates: <span class="c-accent">user</span>, <span class="c-orange">assistant</span>, <span class="c-yellow">user</span>, … Anything that is not written by the model arrives on the user side — and a tool result was written by your code, not the model.</p>' +
          '<p>It is still clearly marked: the content is a <code>tool_result</code> block, not plain text, so the model knows it is reading tool output rather than something the person typed.</p>' +
          '<div class="note warn">Some APIs (e.g. OpenAI\'s) give tool results their own role, <code>"tool"</code>. Same idea, different label. What matters is that results are clearly separated from the human\'s words.</div>',
        scene: function (S) {
          return [title('Tool output comes from outside the model → user side'), stack(3, { glow: 2, dim: [0] }),
            S.box({ key: 'llm', x: 680, y: 150, w: 260, h: 70, text: 'model', tone: 'purple', bold: true, size: 20, dim: true }),
            S.token({ key: 'role', x: 810, y: 300, anchor: 'top', text: 'role: "user"\ncontent: [tool_result]', tone: 'yellow', size: 14 })];
        }
      },
      {
        chapter: 'The result goes back',
        title: 'Call 2: send everything again',
        text: '<p>Your code makes a <b>second</b> request — the same <code>tools</code> list plus all three messages. The API is <span class="term">stateless</span>: it has no record of call 1, so the history has to come with the request.</p>' +
          '<p>This is how the model "remembers" its own tool call: it is reading it, right there in message 2.</p>',
        scene: function (S) {
          return [title('Call 2 carries the whole history'), stack(3),
            S.box({ key: 'llm', x: 680, y: 150, w: 260, h: 70, text: 'model', tone: 'purple', bold: true, size: 20, glow: true, label: 'call 2' }),
            S.arrow({ key: 'aSt', from: 'stk@right', to: 'llm@left', tone: 'accent', flow: true, label: 'tools + 3 messages', labelDy: -14 })];
        }
      },
      {
        chapter: 'The result goes back',
        title: 'The final answer: end_turn',
        text: '<p>The model reads the forecast and replies in plain text: <span class="c-green">"Yes — 80% chance of rain, about 14 °C. Take an umbrella."</span></p>' +
          '<p>No tool_use block this time, and <code>stop_reason</code> is <code>"end_turn"</code>. Your loop sees that, appends the message, and stops. Question ③ answered: the result went back in as a message, and the model used it.</p>',
        scene: function (S) {
          return [title('No tool call + end_turn → done', 'green'), stack(4, { glow: 3 }),
            S.box({ key: 'llm', x: 680, y: 150, w: 260, h: 70, text: 'model', tone: 'purple', bold: true, size: 20, label: 'call 2' }),
            S.arrow({ key: 'aSt', from: 'llm@bottom', to: 'role@top', tone: 'green' }),
            S.token({ key: 'role', x: 810, y: 300, anchor: 'top', text: 'stop_reason: "end_turn"', tone: 'green', size: 14, glow: true })];
        }
      },
      {
        chapter: 'The result goes back',
        title: 'Every call pays for the whole history',
        text: '<p>Because each call re-sends everything, the input grows. Using the rough rule <b>1 token ≈ 4 characters</b> on the exact JSON in this lesson:</p>' +
          '<ul><li>Call 1 = tool definition (~' + T_TOOLS + ') + question (~' + T_Q + ') ≈ <b>' + CALL1 + '</b> tokens</li>' +
          '<li>Call 2 = all of that + tool_use message (~' + T_M1 + ') + tool_result (~' + T_M2 + ') ≈ <b>' + CALL2 + '</b> tokens</li></ul>' +
          '<p>Tiny here. But in an agent that makes 30 tool calls with large results, the last call re-reads all 30 — which is why tool results should be short and why prompt caching (re-using an unchanged prefix cheaply) matters so much for agents.</p>',
        deeper: '<p>The real count is somewhat higher: the API adds formatting tokens around tools and messages, and a system prompt describing how to use tools. The 4-characters rule is only an order-of-magnitude estimate; the API\'s token-counting endpoint gives exact numbers.</p>',
        scene: function (S) {
          return [title('Input size grows with every round trip'), stack(4, { dim: [3] }),
            S.bars({ key: 'cost', x: 650, y: 110, w: 300, h: 300, values: [CALL1, CALL2], labels: ['call 1', 'call 2'], max: Math.ceil(CALL2 / 50) * 50, tone: 'purple', hl: 1, digits: 0, label: '≈ input tokens (chars ÷ 4)' })];
        }
      },

      /* ================= chapter 5: beyond one call ================= */
      {
        chapter: 'Beyond one call',
        title: 'Parallel tool calls',
        text: '<p>Ask two things at once: <span class="c-accent">"Umbrella in Paris tomorrow? And what is 14 °C in °F?"</span></p>' +
          '<p>The model can return <b>two</b> tool_use blocks in one response — <span class="term">parallel tool calls</span>. Each has its own id: <code>toolu_01A</code> for the weather, <code>toolu_01B</code> for <code>calculator(expression="' + F_EXPR + '")</code>.</p>' +
          '<p>The two calls do not depend on each other, so your code can run them at the same time.</p>',
        scene: function (S) {
          return [
            title('One response, two tool calls'),
            S.box({ key: 'm0', x: 40, y: 80, w: 920, h: 50, text: 'user: Umbrella in Paris tomorrow? And what is 14 °C in °F?', tone: 'accent', size: 15 }),
            S.box({ key: 'pa', x: 60, y: 190, w: 420, h: 96, text: 'tool_use  id=toolu_01A\nget_weather\n{"city": "Paris", "date": "tomorrow"}', mono: true, size: 13, tone: 'orange', label: 'block 1' }),
            S.box({ key: 'pb', x: 520, y: 190, w: 420, h: 96, text: 'tool_use  id=toolu_01B\ncalculator\n{"expression": "' + F_EXPR + '"}', mono: true, size: 13, tone: 'orange', label: 'block 2' }),
            S.arrow({ key: 'apa', from: 'm0@bottom', to: 'pa@top', tone: 'muted' }),
            S.arrow({ key: 'apb', from: 'm0@bottom', to: 'pb@top', tone: 'muted' }),
            note('stop_reason is still just "tool_use". Your loop already handles this: it iterates over every block in content.', 500, 360, 700)
          ];
        }
      },
      {
        chapter: 'Beyond one call',
        title: 'All results in one message',
        text: '<p>Run both, then send <b>both</b> tool_result blocks back in a <b>single</b> user message: <code>toolu_01A → ' + W_JSON + '</code> and <code>toolu_01B → "' + F_VAL + '"</code> (since ' + F_EXPR + ' = ' + F_VAL + ').</p>' +
          '<p>The ids do the matching, so the order of results does not matter. The model then answers both questions in one reply.</p>' +
          '<div class="note warn">Do not send each result in its own message. One assistant turn with N calls should get one user turn with N results — splitting them breaks the pairing and teaches the model to stop making parallel calls.</div>',
        scene: function (S) {
          return [
            title('Two calls → two results → one message'),
            S.box({ key: 'm0', x: 40, y: 80, w: 920, h: 50, text: 'user: Umbrella in Paris tomorrow? And what is 14 °C in °F?', tone: 'accent', size: 15, dim: true }),
            S.box({ key: 'pa', x: 60, y: 190, w: 420, h: 96, text: 'tool_use  id=toolu_01A\nget_weather\n{"city": "Paris", "date": "tomorrow"}', mono: true, size: 13, tone: 'orange', label: 'block 1' }),
            S.box({ key: 'pb', x: 520, y: 190, w: 420, h: 96, text: 'tool_use  id=toolu_01B\ncalculator\n{"expression": "' + F_EXPR + '"}', mono: true, size: 13, tone: 'orange', label: 'block 2' }),
            S.region({ key: 'one', x: 40, y: 350, w: 920, h: 150, title: 'one user message', tone: 'yellow' }),
            S.box({ key: 'ra', x: 60, y: 392, w: 420, h: 86, text: 'tool_result  tool_use_id=toolu_01A\n' + W_JSON.replace(',"rain', ',\n"rain'), mono: true, size: 12, tone: 'yellow' }),
            S.box({ key: 'rb', x: 520, y: 392, w: 420, h: 86, text: 'tool_result  tool_use_id=toolu_01B\n"' + F_VAL + '"', mono: true, size: 12, tone: 'yellow' }),
            S.arrow({ key: 'ara', from: 'pa@bottom', to: 'ra@top', tone: 'yellow', flow: true }),
            S.arrow({ key: 'arb', from: 'pb@bottom', to: 'rb@top', tone: 'yellow', flow: true })
          ];
        }
      },
      {
        chapter: 'Beyond one call',
        title: 'When a tool fails',
        text: '<p>Suppose the model sends <code>{"city": "Pariss"}</code> — a typo — and the weather service answers "unknown city".</p>' +
          '<p>Your code does not crash and does not stay silent. It returns a tool_result with <code><span class="term">is_error</span>: true</code> and a message that says what went wrong. The model reads it on the next lap and retries with <code>"Paris"</code>.</p>' +
          '<div class="note key">Write error messages for the model, not for a log file: say what was wrong and how to fix it. "unknown city \'Pariss\' — check the spelling" lets the model recover; "Error 400" does not.</div>',
        scene: function (S) {
          var rows = [
            ['lap 1 · tool_use', 'get_weather({"city": "Pariss", "date": "tomorrow"})', 'orange'],
            ['lap 1 · tool_result  is_error: true', '"unknown city \'Pariss\' — check the spelling"', 'red'],
            ['lap 2 · tool_use', 'get_weather({"city": "Paris", "date": "tomorrow"})', 'orange'],
            ['lap 2 · tool_result', W_JSON, 'yellow']
          ];
          var out = [title('A failed call becomes information, not a crash')];
          rows.forEach(function (r, i) {
            out.push(S.box({ key: 'er' + i, x: 150, y: 100 + i * 106, w: 700, h: 58, text: r[1], mono: true, size: 14, tone: r[2], label: r[0], delay: i * 150, glow: i === 1 }));
          });
          return out;
        }
      },
      {
        chapter: 'Beyond one call',
        title: 'Try it: the model decides',
        text: '<p>Pick a question. Both tools — <code>get_weather</code> and <code>calculator</code> — are offered every time, with the default <span class="term">tool_choice</span> <code>"auto"</code>, which lets the model decide.</p>' +
          '<p>Watch the right side: sometimes the response is a tool_use block with <code>stop_reason "tool_use"</code>, and sometimes plain text with <code>"end_turn"</code>. Nothing in your code chooses — the descriptions and the question do.</p>' +
          '<div class="note">These outputs are written out by hand to show the typical behaviour, not produced live. Setting <code>tool_choice</code> to <code>"none"</code> would make the model answer in text even for the weather question.</div>',
        scene: function (S, ctx) {
          var k = ctx.state.ask == null ? 0 : ctx.state.ask;
          var a = ASK[k];
          return [
            title('Same tools, different questions'),
            S.html({
              key: 'ui', x: 40, y: 90, w: 390, h: 200,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:8px">Ask the model:</div>' +
                ASK.map(function (x, i) { return '<button data-i="' + i + '" style="display:block;width:100%;text-align:left;margin:0 0 8px 0">' + x.q + '</button>'; }).join('')
            }),
            S.box({ key: 'tl', x: 40, y: 330, w: 390, h: 64, text: 'tools offered: get_weather, calculator\ntool_choice: "auto"', mono: true, size: 13, tone: 'yellow' }),
            S.box({ key: 'llm', x: 620, y: 90, w: 200, h: 60, text: 'model', tone: 'purple', bold: true, size: 20 }),
            S.box({ key: 'out', x: 480, y: 200, w: 480, h: 96, text: a.out, mono: true, size: 13, tone: a.kind === 'tool' ? 'orange' : 'green', }),
            S.token({ key: 'role', x: 720, y: 330, anchor: 'top', text: 'stop_reason: "' + a.stop + '"', tone: a.kind === 'tool' ? 'orange' : 'green', size: 14 }),
            S.arrow({ key: 'aMo', from: 'llm@bottom', to: 'out@top', tone: 'muted' }),
            note(a.why, 720, 400, 480, { key: 'why' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var btns = el.querySelectorAll('button');
          var k = ctx.state.ask == null ? 0 : ctx.state.ask;
          function onClick(e) {
            ctx.state.ask = +e.currentTarget.getAttribute('data-i');
            ctx.refresh();
          }
          for (var i = 0; i < btns.length; i++) {
            btns[i].style.fontWeight = i === k ? '700' : '400';
            btns[i].style.outline = i === k ? '2px solid var(--t-orange, #e8700a)' : 'none';
            btns[i].addEventListener('click', onClick);
          }
          return function () { for (var j = 0; j < btns.length; j++) btns[j].removeEventListener('click', onClick); };
        }
      },
      {
        chapter: 'Beyond one call',
        title: 'Same idea, different field names',
        text: '<p>Every major LLM API does tool calling the same way — definition in, structured call out, result back in with an id. Only the field names change:</p>' +
          '<ul><li><b>Anthropic</b>: <code>tools[].input_schema</code> → <code>tool_use</code> block → <code>tool_result</code> block in a user message.</li>' +
          '<li><b>OpenAI</b>: <code>tools[].function.parameters</code> → <code>tool_calls</code> on the message → a message with role <code>"tool"</code> and <code>tool_call_id</code>.</li>' +
          '<li><b>MCP</b> (lesson 6): a server lists tools with an <code>inputSchema</code> and runs them on <code>tools/call</code> — a standard way to plug tools into any of these.</li></ul>' +
          '<div class="note scale">Production agents commonly carry anywhere from a handful to hundreds of tools. Past a few dozen, models pick less reliably and the menu eats context, so large systems search for relevant tools first and only load those.</div>',
        scene: function (S) {
          var rows = [
            ['', 'definition', 'the call', 'the result'],
            ['Anthropic', 'input_schema', 'tool_use block', 'tool_result (user msg)'],
            ['OpenAI', 'function.parameters', 'tool_calls', 'role "tool"'],
            ['MCP', 'inputSchema', 'tools/call', 'call result']
          ];
          var out = [title('One pattern, three vocabularies'),
            note('Learn the pattern once — definition, call, result, matched by id. The field names are just a lookup table.', 500, 470, 700)];
          var xs = [40, 230, 480, 720], ws = [170, 230, 220, 240];
          rows.forEach(function (r, i) {
            r.forEach(function (c, j) {
              if (!c) return;
              out.push(S.box({ key: 'tb' + i + '_' + j, x: xs[j], y: 110 + i * 82, w: ws[j], h: 58, text: c, mono: i > 0 && j > 0, bold: i === 0 || j === 0, size: 14,
                tone: i === 0 ? 'neutral' : (j === 0 ? 'muted' : (j === 1 ? 'yellow' : (j === 2 ? 'orange' : 'green'))) }));
            });
          });
          return out;
        }
      },
      {
        chapter: 'Beyond one call',
        title: 'What makes a good tool',
        text: '<p>Everything in this lesson points to a few habits that make tool calling work well:</p>' +
          '<ul><li><b>Clear description</b>: what, when, and when not. The model chooses from these words alone.</li>' +
          '<li><b>Tight schema</b>: required fields, enums, examples. Fewer ways to be wrong.</li>' +
          '<li><b>Short results</b>: they are re-read on every later call.</li>' +
          '<li><b>Helpful errors</b> with <code>is_error</code>, so the model can recover.</li>' +
          '<li><b>Your code decides</b> what actually runs: validate, check permissions, confirm side effects.</li></ul>' +
          '<div class="note analogy">A tool definition is a form you hand to a capable but literal-minded assistant. A clear title and well-labelled boxes get it filled in correctly; a vague form gets creative answers.</div>',
        scene: function (S) {
          return [
            title('A vague tool vs a clear one'),
            S.box({ key: 'bad', x: 40, y: 100, w: 440, h: 190, text: 'name: "weather"\ndescription: "weather stuff"\ninput: { "q": string }', mono: true, size: 14, tone: 'red', label: 'vague', align: 'left' }),
            S.box({ key: 'good', x: 520, y: 100, w: 440, h: 190, text: 'name: "get_weather"\ndescription: "Forecast for one city:\n  chance of rain and temperature."\ninput: { city: string (required),\n         date: "today" | "tomorrow" }', mono: true, size: 14, tone: 'green', label: 'clear', align: 'left' }),
            note('With the vague one, should q be "Paris", "Paris tomorrow" or "will it rain"? The model has to guess, and your code has to parse whatever it guessed.', 260, 330, 440),
            note('With the clear one, there is exactly one sensible call for the umbrella question: {"city": "Paris", "date": "tomorrow"}.', 740, 330, 440, { key: 'note2' })
          ];
        }
      }
    ],

    summary: [
      'A <b>tool definition</b> is JSON: <code>name</code>, <code>description</code> (the model decides from this) and <code>input_schema</code> (JSON Schema for the arguments). It is sent with <b>every</b> request.',
      'When a tool fits, the model returns a <b>tool_use block</b> — <code>id</code>, <code>name</code>, <code>input</code> — and <code>stop_reason: "tool_use"</code>. Nothing has run yet.',
      'Your <b>harness</b> looks the tool up by name, validates the input, runs it, and wraps the output in a <b>tool_result</b> whose <code>tool_use_id</code> matches the call.',
      'The result goes back as a new <b>user</b> message, and the whole history is re-sent (the API is stateless). Plain text + <code>end_turn</code> means done.',
      '<b>Parallel calls</b> get all their results in one message; <b>failures</b> go back as <code>is_error: true</code> results the model can recover from.',
      'Every API uses the same pattern with different names; good tools have clear descriptions, tight schemas, short results and helpful errors.'
    ],

    quiz: [
      {
        q: 'The response for the umbrella question has <code>stop_reason: "tool_use"</code>. What has happened to the weather service at this point?',
        options: ['The model has called it and the forecast is in the response', 'Nothing — no tool has run; your code must run it now', 'The API called it on the model\'s behalf', 'It was called during the request, before the model replied'],
        answer: 1,
        why: 'The model only wrote a tool_use block and paused. Running <code>get_weather</code> is your harness\'s job — which is also what lets you validate, check permissions or ask for confirmation first.'
      },
      {
        q: 'Which part of the tool definition does the model mainly use to decide <i>whether</i> to call the tool?',
        options: ['The function\'s Python source code', 'The name only', 'The description (plus the schema\'s field descriptions)', 'The tool\'s return value from last time'],
        answer: 2,
        why: 'The model never sees your code. It compares the question with the description — "Forecast for one city: chance of rain and temperature" matches an umbrella question even without the word "umbrella".'
      },
      {
        q: 'The model makes two tool calls in one response. How should you send the results back?',
        options: ['Two separate user messages, one per result, in the order the calls appeared', 'One user message containing both tool_result blocks, each with the matching tool_use_id', 'Only the first result; the model will ask again for the second', 'Paste both results into the system prompt'],
        answer: 1,
        why: 'One assistant turn with N tool_use blocks gets one user turn with N tool_result blocks. The ids pair them up, so order does not matter.'
      },
      {
        q: 'Why does call 2 have to include the tool definition, the question and the model\'s own tool_use block again?',
        options: ['To double-check the model\'s work', 'Because the API is stateless — it keeps nothing between calls', 'Because the model forgets tool results after one second', 'It does not; only the tool_result is needed'],
        answer: 1,
        why: 'Each request stands alone. The model can only "remember" its tool call because it reads it again in the messages list — which is also why input tokens grow with every round trip.'
      },
      {
        q: '<code>get_weather</code> fails with "unknown city \'Pariss\'". What is the best thing for your code to do?',
        options: ['Raise an exception and end the conversation', 'Skip the tool_result so the model doesn\'t see the failure', 'Return a tool_result with is_error: true and a message explaining the problem', 'Silently retry with a random city'],
        answer: 2,
        why: 'Every tool_use needs a tool_result, and a clear error lets the model fix its own mistake on the next lap — here by retrying with "Paris".'
      }
    ]
  });
})();
