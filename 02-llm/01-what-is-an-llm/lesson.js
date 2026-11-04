/* 02-llm / 01 — What Is an LLM?
   The big picture: a next-token predictor run in a loop, and the pipeline inside it.
   Uses the shared toy vocabulary, embedding matrix and final-position logits from
   docs/TOY-NUMBERS.md. Every probability is computed below from those logits. */

(function () {
  'use strict';

  var S = LV.S;

  /* ---------------- shared toy numbers ---------------- */
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var IDS = [1, 2, 3, 4, 1];                       /* "the cat sat on the" */
  var LOGITS = [-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5];
  var E = [
    [0.0, 0.0, 0.0, 0.0], [0.2, 0.1, 0.0, 0.3], [0.9, 0.1, 0.8, 0.2], [0.1, 0.9, 0.2, 0.7],
    [0.3, 0.2, 0.1, 0.6], [0.8, 0.0, 0.9, 0.1], [0.9, 0.2, 0.7, 0.3], [0.1, 0.8, 0.3, 0.8]
  ];
  /* illustrative logits for the position after "... on the mat" (not from TOY-NUMBERS) */
  var LOGITS2 = [2.4, 0.3, -0.5, -0.2, 0.6, -1.0, -0.6, 0.1];

  function softmax(z, T) {
    T = T || 1;
    var m = Math.max.apply(null, z);
    var ex = z.map(function (v) { return Math.exp((v - m) / T); });
    var s = ex.reduce(function (a, b) { return a + b; }, 0);
    return ex.map(function (v) { return v / s; });
  }
  function argmax(a) { return a.indexOf(Math.max.apply(null, a)); }
  function pct(p) { return (p * 100).toFixed(1) + '%'; }

  var P1 = softmax(LOGITS, 1);
  var P2 = softmax(LOGITS2, 1);
  var X = IDS.map(function (id) { return E[id]; });
  var LOSS = -Math.log(P1[5]);
  var CUM = [];
  (function () { var c = 0; for (var i = 0; i < 8; i++) { c += P1[i]; CUM.push(c); } })();
  function drawToken(r) { for (var i = 0; i < 8; i++) if (r < CUM[i]) return i; return 7; }

  /* ---------------- layout helpers ---------------- */
  function title(t) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, cls: 'center' });
  }
  function note(t, y, w) {
    return S.text({ key: 'note', x: 500, y: y || 548, anchor: 'top', w: w || 860, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* bars + vocabulary row, shared by the "one job", "loop" and "sampling" chapters */
  var BX = 180, BW = 640, BY = 300, BH = 180;
  function barCX(i) { var step = (BW - 7 * 8) / 8; return BX + i * (step + 8) + step / 2; }
  function bars(vals, hl, label, extra) {
    var p = { key: 'probs', x: BX, y: BY, w: BW, h: BH, values: vals, max: 0.7, tone: 'green', digits: 3, label: label || 'P(next token)' };
    if (hl != null) p.hl = hl;
    if (extra) for (var k in extra) p[k] = extra[k];
    return S.bars(p);
  }
  function vocabRow(hl, opts) {
    opts = opts || {};
    return VOCAB.map(function (w, i) {
      return S.token({
        key: 'v' + i, x: barCX(i), y: BY + BH + 26, anchor: 'top', text: w, size: 13,
        tone: hl === i ? 'green' : (opts.tone || 'neutral'), glow: hl === i, sub: 'id ' + i,
        dim: opts.dim
      });
    });
  }

  /* the prompt row */
  var SLOT = 92, PY = 128;
  function prompt(words, opts) {
    opts = opts || {};
    var n = words.length + (opts.blank === false ? 0 : 1);
    var x0 = 500 - (n - 1) / 2 * SLOT;
    var out = [];
    words.forEach(function (w, i) {
      out.push(S.token({
        key: 'p' + i, x: x0 + i * SLOT, y: PY, anchor: 'center', w: 78, h: 34, text: w, size: 16,
        tone: (opts.newAt != null && i >= opts.newAt) ? 'green' : 'accent', glow: opts.newAt === i,
        from: (opts.newAt === i && opts.fromKey) ? opts.fromKey : undefined
      }));
    });
    if (opts.blank !== false) {
      out.push(S.token({ key: 'blank', x: x0 + words.length * SLOT, y: PY, anchor: 'center', w: 78, h: 34, text: '___', size: 16, tone: 'orange', pulse: true }));
    }
    var left = x0 - 39 - 16, right = x0 + (n - 1) * SLOT + 39 + 16;
    out.push(S.region({ key: 'prow', x: left, y: PY - 36, w: right - left, h: 72, title: opts.title || 'input text (the prompt)', tone: 'accent' }));
    return out;
  }
  function llm(extra) {
    var p = { key: 'llm', x: 500, y: 228, anchor: 'center', w: 240, h: 60, text: 'LLM', tone: 'purple', bold: true, size: 20 };
    if (extra) for (var k in extra) p[k] = extra[k];
    return S.box(p);
  }
  function wires(flow) {
    return [
      S.arrow({ key: 'a_in', from: 'prow@bottom', to: 'llm@top', tone: 'accent', flow: flow }),
      S.arrow({ key: 'a_out', from: 'llm@bottom', to: 'probs@top', tone: 'green', flow: flow, gap: 4 })
    ];
  }

  /* the pipeline row used in the "inside the box" chapter */
  var PIPE = [
    { t: 'text', tone: 'accent' },
    { t: 'tokenizer', tone: 'neutral' },
    { t: 'embedding', tone: 'purple' },
    { t: 'transformer\nblocks × N', tone: 'purple' },
    { t: 'unembed', tone: 'purple' },
    { t: 'softmax', tone: 'neutral' },
    { t: 'next token', tone: 'green' }
  ];
  function pipe(focus, opts) {
    opts = opts || {};
    var out = [];
    PIPE.forEach(function (s, i) {
      var isF = (focus === i) || (Array.isArray(focus) && focus.indexOf(i) >= 0);
      var p = {
        key: 'st' + i, x: 21 + i * 140, y: 72, w: 118, h: 56, text: s.t, tone: s.tone, bold: true, size: 13.5,
        glow: isF, dim: focus != null && !isF
      };
      if (opts.subs) p.sub = opts.subs[i];
      out.push(S.box(p));
      if (i > 0) out.push(S.arrow({ key: 'pa' + i, from: 'st' + (i - 1) + '@right', to: 'st' + i + '@left', tone: 'muted', gap: 2, flow: opts.flow }));
    });
    return out;
  }

  /* geometry for the embedding lookup */
  var GE = { key: 'E', x: 70, y: 196, data: E, cell: 46, cellH: 26, gap: 3, tone: 'purple', label: 'embedding matrix E', showShape: '8 × 4',
    rowLabels: VOCAB.map(function (w, i) { return i + ' ' + w; }), rowLabelW: 70, digits: 1 };
  var GX = { key: 'X', x: 640, y: 222, data: X, cell: 50, cellH: 30, gap: 4, tone: 'accent', label: 'X = E[ids]', showShape: '5 × 4', digits: 1 };
  function xTokens(dimAll) {
    var g = S.matrixGeom(GX);
    return IDS.map(function (id, r) {
      return S.token({ key: 'tk' + r, x: g.body.x - 52, y: g.rowY(r), anchor: 'center', w: 72, h: 26, text: VOCAB[id] + ' ' + id, size: 12.5, tone: 'accent', dim: dimAll });
    });
  }
  function copyOf(o, extra) { var r = {}, k; for (k in o) r[k] = o[k]; if (extra) for (k in extra) r[k] = extra[k]; return r; }

  var DOTS5 = [0, 1, 2, 3, 4].map(function () { return ['•', '•', '•', '•']; });
  var GH = { key: 'H', x: 740, y: 222, data: DOTS5, cell: 44, cellH: 30, gap: 4, tone: 'purple', label: 'H (contextual vectors)', showShape: '5 × 4' };

  LV.create({
    glossary: {
      'LLM': 'Large Language Model: a neural network trained to predict the next token of text, with billions of learned numbers (parameters).',
      'token': 'The unit of text an LLM reads and writes: a word, part of a word, or a punctuation mark. Each token has an integer id.',
      'vocabulary': 'The fixed list of every token the model knows. The model always outputs one probability for each entry in this list.',
      'probability distribution': 'A list of non-negative numbers, one per possible outcome, that add up to exactly 1.',
      'autoregressive': 'Generating one piece at a time, where each new piece is fed back in as input for the next one.',
      'tokenizer': 'The program that cuts text into tokens and maps each token to its integer id (and back).',
      'embedding': 'A learned vector of numbers that stands for a token. Looked up as one row of the embedding matrix.',
      'transformer': 'The neural-network architecture inside every modern LLM: a stack of blocks built from attention and feed-forward layers.',
      'unembedding': 'The final learned matrix (d_model × vocab) that turns the last vector into one score per vocabulary token.',
      'logit': 'A raw, unnormalised score for one vocabulary token. Higher means more likely. Softmax turns logits into probabilities.',
      'softmax': 'Exponentiate each score and divide by the total, so the results are positive and add up to 1.',
      'parameters': 'The learned numbers inside the model (all the weight matrices). Training adjusts them; using the model only reads them.',
      'greedy decoding': 'Always pick the single most probable next token.',
      'temperature': 'A number T that divides the logits before softmax. T < 1 sharpens the distribution, T > 1 flattens it.',
      'cross-entropy loss': 'The training penalty for one prediction: −log(probability the model gave to the correct token).',
      'context window': 'The maximum number of tokens the model can take as input at once.',
      'chat template': 'The fixed format (special tokens marking who is speaking) used to turn a conversation into one long token sequence.'
    },

    steps: [
      /* ================= 1. One job ================= */
      {
        chapter: 'One job',
        title: 'Finish the sentence',
        text: '<p>Read the words in the <span class="c-accent">blue box</span> and guess what comes next: <i>"the cat sat on the ___"</i>.</p>' +
          '<p>You probably said <b>mat</b>. You did not look it up anywhere. You have read so much English that some continuations just feel more likely than others.</p>' +
          '<p>A Large Language Model (<span class="term">LLM</span>) does exactly this one job: given some text, it guesses what comes next. Everything else (chatting, coding, translating) is built on top of that.</p>',
        scene: function () {
          return [
            title('What comes next?'),
            prompt(['the', 'cat', 'sat', 'on', 'the']),
            note('This sentence comes back in every lesson of this section. By the end you will have followed it through every matrix inside a real model.', 300, 640)
          ];
        }
      },
      {
        chapter: 'One job',
        title: 'An LLM is a function: text in, guess out',
        text: '<p>The <span class="c-purple">purple box</span> is the model. For now treat it as sealed: text goes in at the top, a prediction comes out at the bottom.</p>' +
          '<p>What just appeared is only the box and the arrow into it. The interesting question is: <b>what shape is the prediction?</b> It is not a word. It is something richer, as the next step shows.</p>' +
          '<div class="note analogy">Your phone keyboard suggests three next words as you type. An LLM is that same idea, scaled up by a factor of millions and trained on a large fraction of the internet.</div>',
        scene: function () {
          return [
            title('Text in, prediction out'),
            prompt(['the', 'cat', 'sat', 'on', 'the']),
            llm(),
            S.arrow({ key: 'a_in', from: 'prow@bottom', to: 'llm@top', tone: 'accent', flow: true }),
            note('Purple means model internals in every lesson of this course: the model itself and the numbers it has learned.', 330, 600)
          ];
        }
      },
      {
        chapter: 'One job',
        title: 'The vocabulary: every token the model knows',
        text: '<p>The model can only ever output something from a fixed list called the <span class="term">vocabulary</span>. Each entry is a <span class="term">token</span> and has an integer id.</p>' +
          '<p>Our toy model has 8 tokens: <code>0 &lt;eos&gt;, 1 the, 2 cat, 3 sat, 4 on, 5 mat, 6 dog, 7 ran</code>. <code>&lt;eos&gt;</code> means "end of sequence" and is how the model says <i>I am done</i>.</p>' +
          '<div class="note scale">Real vocabularies hold about 50,000 to 200,000 tokens (GPT-2: 50,257). Most are whole words or pieces of words. Lesson 2 shows how that list is built.</div>',
        scene: function () {
          return [
            title('The vocabulary: 8 tokens, ids 0 to 7'),
            prompt(['the', 'cat', 'sat', 'on', 'the']),
            llm(),
            S.arrow({ key: 'a_in', from: 'prow@bottom', to: 'llm@top', tone: 'accent' }),
            vocabRow(null),
            S.region({ key: 'vreg', x: BX - 12, y: BY + BH + 4, w: BW + 24, h: 92, title: 'vocabulary', tone: 'neutral' })
          ];
        }
      },
      {
        chapter: 'One job',
        title: 'The output: one probability per vocabulary token',
        text: '<p>The <span class="c-green">green bars</span> are what actually comes out: one number for <b>every</b> token in the vocabulary, all 8 of them, adding up to exactly 1. That is a <span class="term">probability distribution</span>.</p>' +
          '<p>Here <b>mat</b> gets ' + pct(P1[5]) + ' and <b>dog</b> gets ' + pct(P1[6]) + '. Even <code>&lt;eos&gt;</code> gets ' + pct(P1[0]) + '. Nothing is ever ruled out completely.</p>' +
          '<p>Why a distribution and not a single answer? Because language really is uncertain. "the cat sat on the <i>dog</i>" is a perfectly good sentence, just a less likely one.</p>' +
          '<div class="note warn">An LLM does not output a sentence, or even a word. One run of the model outputs <b>one distribution over the next token</b>. Choosing a word from it is a separate step.</div>',
        scene: function () {
          return [
            title('8 probabilities, summing to 1'),
            prompt(['the', 'cat', 'sat', 'on', 'the']),
            llm(),
            wires(true),
            bars(P1, null, 'P(next token | "the cat sat on the")'),
            vocabRow(null)
          ];
        }
      },
      {
        chapter: 'One job',
        title: 'Pick a token and write it down',
        text: '<p>Now we choose one token from the distribution. The simplest rule is to take the tallest bar, which is <span class="c-green">mat</span> (id 5) at ' + pct(P1[5]) + '.</p>' +
          '<p>Watch it fly up into the blank slot. The sentence now reads <i>"the cat sat on the mat"</i>.</p>' +
          '<p>That was <b>one full run</b> of the model: the whole prompt went in, one new token came out.</p>',
        scene: function () {
          return [
            title('Choose "mat" and append it'),
            prompt(['the', 'cat', 'sat', 'on', 'the', 'mat'], { blank: false, newAt: 5, fromKey: 'v5' }),
            llm(),
            wires(false),
            bars(P1, 5, 'P(next token | "the cat sat on the")'),
            vocabRow(5)
          ];
        }
      },

      /* ================= 2. Over and over ================= */
      {
        chapter: 'Over and over',
        title: 'Feed the longer text back in',
        text: '<p>To get the <i>next</i> token we simply run the model again, this time on all 6 tokens, including the <span class="c-green">mat</span> it just produced.</p>' +
          '<p>The bars changed completely. With the sentence finished, <code>&lt;eos&gt;</code> is now the favourite at ' + pct(P2[0]) + '.</p>' +
          '<div class="note">These second-round bars are illustrative numbers made up for this step. The first-round numbers are the shared toy logits used throughout the course.</div>',
        scene: function () {
          return [
            title('Run 2: the input now has 6 tokens'),
            prompt(['the', 'cat', 'sat', 'on', 'the', 'mat'], { newAt: 5 }),
            llm(),
            wires(true),
            bars(P2, null, 'P(next token | "the cat sat on the mat")'),
            vocabRow(null)
          ];
        }
      },
      {
        chapter: 'Over and over',
        title: 'Stop when the model says <eos>',
        text: '<p>The tallest bar is <code>&lt;eos&gt;</code>, so the model is saying "this text is finished". The loop stops.</p>' +
          '<p>Generation is just this loop: <b>run → pick → append → repeat</b>, until the model picks <code>&lt;eos&gt;</code> or we hit a maximum length we set ourselves.</p>' +
          '<p>Generating one token at a time and feeding each one back in is called <span class="term">autoregressive</span> generation.</p>',
        code: 'ids = tokenizer.encode("the cat sat on the")     # [1, 2, 3, 4, 1]\nfor _ in range(max_new_tokens):\n    probs = model(ids)            # shape (8,): one prob per vocab token\n    next_id = pick(probs)         # e.g. argmax -> 5 ("mat")\n    ids.append(next_id)\n    if next_id == EOS:            # id 0\n        break\nprint(tokenizer.decode(ids))',
        codeTitle: 'the generation loop (pseudocode)',
        scene: function () {
          return [
            title('<eos> wins, so generation stops'),
            prompt(['the', 'cat', 'sat', 'on', 'the', 'mat', '<eos>'], { blank: false, newAt: 5, fromKey: 'v0' }),
            llm(),
            wires(false),
            bars(P2, 0, 'P(next token | "the cat sat on the mat")'),
            vocabRow(0)
          ];
        }
      },
      {
        chapter: 'Over and over',
        title: 'The loop, drawn as a loop',
        text: '<p>Same picture, redrawn as the cycle it really is. The <span class="c-orange">orange arrow</span> carries the chosen token back into the input.</p>' +
          '<p>Each trip round the loop is one complete run of the model, producing exactly one token. A 500-token answer means 500 trips.</p>' +
          '<div class="note scale">This is why answers appear word by word in a chat app. You are watching the loop run. Each trip through a big model takes a few tens of milliseconds on a GPU.</div>',
        scene: function () {
          return [
            title('run → pick → append → repeat'),
            S.region({ key: 'prow', x: 50, y: 200, w: 250, h: 90, title: 'input tokens', tone: 'accent' }),
            S.token({ key: 'p0', x: 175, y: 245, anchor: 'center', w: 190, h: 34, text: 'the cat sat on the', size: 13, tone: 'accent' }),
            llm({ x: 500, y: 245 }),
            S.box({ key: 'pick', x: 830, y: 245, anchor: 'center', w: 180, h: 60, text: 'pick a token', tone: 'green', bold: true, size: 15, sub: 'argmax or sample' }),
            S.arrow({ key: 'a_in', from: 'prow@right', to: 'llm@left', tone: 'accent', flow: true }),
            S.arrow({ key: 'a_out', from: 'llm@right', to: 'pick@left', tone: 'green', flow: true, label: '8 probabilities' }),
            S.arrow({ key: 'a_back', points: ['pick@bottom', [830, 420], [175, 420], 'prow@bottom'], tone: 'orange', flow: true, width: 2.5, label: 'append the new token, run again', labelDy: 16 }),
            note('One run in, one token out. The model has no memory between runs: the only thing carried forward is the text itself.', 490, 760)
          ];
        }
      },
      {
        chapter: 'Over and over',
        title: 'A chatbot is the same loop with a template',
        text: '<p>A chat app does not have a separate "answering" mode. It wraps your message in a <span class="term">chat template</span>: special tokens that mark who is speaking. Then it runs the same next-token loop.</p>' +
          '<p>The <span class="c-accent">blue</span> tokens are the conversation so far, ending with a marker that means "assistant, your turn". The <span class="c-green">green</span> tokens are what the loop generates, one per trip, until it emits an end marker.</p>' +
          '<div class="note warn">The model is not "replying to you" in any special way. It is continuing a document that happens to look like a conversation, because it was trained on many documents that look like that.</div>',
        scene: function () {
          var ins = ['<user>', 'what', 'sat', 'on', 'the', 'mat', '?', '<assistant>'];
          var outs = ['the', 'cat', 'did', '.', '<end>'];
          var list = [title('Chat = a continued document')];
          var x = 60;
          ins.forEach(function (w, i) {
            var wd = 26 + w.length * 9.5;
            list.push(S.token({ key: 'c' + i, x: x, y: 190, w: wd, h: 34, text: w, size: 15, tone: (w.charAt(0) === '<') ? 'muted' : 'accent', delay: i * 60 }));
            x += wd + 10;
          });
          var x2 = 260;
          outs.forEach(function (w, i) {
            var wd = 26 + w.length * 9.5;
            list.push(S.token({ key: 'o' + i, x: x2, y: 350, w: wd, h: 34, text: w, size: 15, tone: 'green', delay: 500 + i * 220, sub: 'trip ' + (i + 1) }));
            x2 += wd + 22;
          });
          list.push(S.region({ key: 'creg', x: 40, y: 164, w: 920, h: 82, title: 'prompt the app builds from your message', tone: 'accent' }));
          list.push(S.region({ key: 'oreg', x: 240, y: 324, w: 420, h: 100, title: 'generated, one token per trip round the loop', tone: 'green' }));
          list.push(S.arrow({ key: 'carr', from: 'creg@bottom', to: 'oreg@top', tone: 'green', flow: true }));
          list.push(note('Grey tokens are special markers from the template. They are in the vocabulary like any other token, but they never appear in normal text.', 470, 760));
          return list;
        }
      },
      {
        chapter: 'Over and over',
        title: 'Why "predict the next token" is enough',
        text: '<p>Predicting the next token sounds like a modest skill. Look at what it takes to do it <i>well</i> on these three prompts.</p>' +
          '<p>To put high probability on the right blank, the model has to have absorbed a fact, a little arithmetic, and the rules of a programming language. Getting better at next-token prediction across trillions of examples forces the model to pick up all of these.</p>' +
          '<div class="note key">One simple objective (guess the next token) applied to a huge amount of text is what produces the wide range of abilities.</div>',
        scene: function () {
          var ex = [
            { p: 'The capital of France is', a: 'Paris', s: 'needs a fact' },
            { p: '17 + 25 =', a: '42', s: 'needs arithmetic' },
            { p: 'def add(a, b):\n    return', a: 'a + b', s: 'needs code syntax' }
          ];
          var list = [title('Good guesses need knowledge')];
          ex.forEach(function (e, i) {
            var cx = 180 + i * 320;
            list.push(S.box({ key: 'ex' + i, x: cx, y: 210, anchor: 'center', w: 270, h: 76, text: e.p + ' ___', mono: true, size: 14, tone: 'accent', label: 'prompt ' + (i + 1) }));
            list.push(S.token({ key: 'ans' + i, x: cx, y: 340, anchor: 'center', text: e.a, size: 17, tone: 'green', glow: true, sub: e.s }));
            list.push(S.arrow({ key: 'ea' + i, from: 'ex' + i + '@bottom', to: 'ans' + i + '@top', tone: 'green' }));
          });
          list.push(note('Same machine, same job each time: one probability per vocabulary token. Only the input changes.', 450, 700));
          return list;
        }
      },

      /* ================= 3. Inside the box ================= */
      {
        chapter: 'Inside the box',
        title: 'Open the box: seven stages',
        text: '<p>Time to open the purple box. Inside is a fixed pipeline of seven stages, run left to right on every trip round the loop.</p>' +
          '<p><span class="c-accent">Text</span> goes in on the left. The <span class="c-purple">purple</span> stages hold learned numbers. A <span class="c-green">next token</span> comes out on the right.</p>' +
          '<p>Each of the next steps lights up one stage and shows its real numbers for "the cat sat on the". Each stage also has its own lesson later in this section.</p>',
        scene: function () {
          return [
            title('The pipeline inside every LLM'),
            pipe(null, { flow: true }),
            S.token({ key: 'run', x: 24, y: 220, anchor: 'left', text: '"the cat sat on the"', size: 15, tone: 'accent' }),
            S.token({ key: 'nxt', x: 900, y: 220, anchor: 'center', text: '"mat"', size: 15, tone: 'green' }),
            S.arrow({ key: 'runa', from: 'run@top', to: 'st0@bottom', tone: 'accent' }),
            S.arrow({ key: 'nxta', from: 'st6@bottom', to: 'nxt@top', tone: 'green' }),
            note('Only the purple stages contain learned parameters. The tokenizer and softmax are fixed rules that never change during training.', 330, 640)
          ];
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 1: the tokenizer turns text into ids',
        text: '<p>Neural networks only work with numbers, so the first stage, the <span class="term">tokenizer</span>, cuts the text into tokens and replaces each one with its id from the vocabulary.</p>' +
          '<p><i>"the cat sat on the"</i> becomes the 5 tokens <code>the · cat · sat · on · the</code> and then the 5 ids <code>[1, 2, 3, 4, 1]</code>. Shape: <code>(5,)</code>, one integer per token.</p>' +
          '<p>Notice that "the" appears twice and gets id 1 both times. The id names the token, not its position.</p>',
        scene: function () {
          var g = { key: 'ids', x: 500, y: 410, anchor: 'top', values: IDS, cell: 80, cellH: 40, gap: 20, tone: 'accent', label: 'token ids', showShape: '(5,)' };
          var list = [title('text → tokens → ids'), pipe(1)];
          list.push(S.token({ key: 'run', x: 500, y: 190, anchor: 'center', text: '"the cat sat on the"', size: 16, tone: 'accent' }));
          IDS.forEach(function (id, i) {
            list.push(S.token({ key: 'tk' + i, x: 300 + i * 100, y: 300, anchor: 'center', w: 72, h: 32, text: VOCAB[id], size: 15, tone: 'accent', from: 'run', delay: i * 80 }));
            list.push(S.arrow({ key: 'tka' + i, from: 'tk' + i + '@bottom', to: 'ids[' + i + ']@top', tone: 'muted', gap: 4 }));
          });
          list.push(S.arrow({ key: 'runa', from: 'run@bottom', to: 'tk2@top', tone: 'muted', label: 'split', labelDx: 30 }));
          list.push(S.vector(g));
          return list;
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 2: each id picks a row of the embedding matrix',
        text: '<p>An id like 2 is just a name. The model needs something it can compute with, so each id selects one row of the <span class="c-purple">embedding matrix E</span>. That row is the token’s <span class="term">embedding</span>.</p>' +
          '<p>E is <code>8 × 4</code>: one row per vocabulary token, 4 numbers per row (<code>d_model = 4</code>). Looking up ids <code>[1, 2, 3, 4, 1]</code> stacks 5 rows into <span class="c-accent">X</span>, shape <code>(5, 4)</code>. Row 1 is used twice, so both copies of "the" get the identical vector <code>[0.2, 0.1, 0.0, 0.3]</code>.</p>' +
          '<div class="note scale">Real models use d_model of 768 (GPT-2 small) up to 12,288 or more, and vocabularies of 50k–200k rows. The lookup is the same.</div>',
        scene: function () {
          var e = copyOf(GE, { hl: { rows: [1, 2, 3, 4], tone: 'orange' }, focus: true });
          return [
            title('ids [1, 2, 3, 4, 1] → rows of E'),
            pipe(2),
            S.matrix(e),
            S.matrix(copyOf(GX, { cellFrom: 'E' })),
            xTokens(false),
            S.arrow({ key: 'ea', from: 'E@right', to: 'tk2@left', tone: 'orange', label: 'look up rows', labelDy: -14, gap: 10 }),
            note('Each row of X is an exact copy of a row of E. Nothing is computed yet; this stage is pure lookup.', 500, 700)
          ];
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 2b: mark where each token sits',
        text: '<p>So far the two copies of "the" are identical, and nothing records that "cat" came before "sat". Shuffle the words and X would have the same rows, just reordered.</p>' +
          '<p>So the model also adds a <b>position</b> signal to each row: a different small vector for position 0, 1, 2, 3, 4. Afterwards the first "the" and the second "the" are no longer identical. The shape stays <code>(5, 4)</code>.</p>' +
          '<p>Lesson 4 shows the actual position vectors and why order has to be added on purpose.</p>',
        scene: function () {
          var g = S.matrixGeom(GX);
          var list = [title('X + position information'), pipe(2), S.matrix(copyOf(GE, { dim: true })), S.matrix(copyOf(GX, { label: 'X = E[ids] + position' })), xTokens(false)];
          for (var r = 0; r < 5; r++) {
            list.push(S.token({ key: 'pos' + r, x: g.x + g.w + 14, y: g.rowY(r), anchor: 'left', text: '+ pos ' + r, size: 12, tone: 'orange', delay: r * 70 }));
          }
          list.push(note('Rows 0 and 4 both start as the embedding of "the". The position term is what lets the model tell them apart.', 500, 700));
          return list;
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 3: transformer blocks mix in context',
        text: '<p>Now the heavy lifting. X (5 × 4) passes through a stack of <span class="term">transformer</span> blocks. Each block lets every token look at the tokens <b>before</b> it (attention) and then reworks its own vector (a small neural network).</p>' +
          '<p>The output <span class="c-purple">H</span> has exactly the same shape, <code>(5, 4)</code>, but each row now carries meaning from its context. The last row no longer means just "the". It means roughly "the thing a cat sat on".</p>' +
          '<p>The dots are deliberate: H depends on weights this overview has not introduced. Lessons 5–7 compute every number of it.</p>',
        scene: function () {
          var gx = copyOf(GX, { x: 110, label: 'X', dim: false });
          var g = S.matrixGeom(gx);
          var list = [title('(5, 4) in → (5, 4) out'), pipe(3), S.matrix(gx)];
          IDS.forEach(function (id, r) {
            list.push(S.token({ key: 'tk' + r, x: g.body.x - 52, y: g.rowY(r), anchor: 'center', w: 72, h: 26, text: VOCAB[id] + ' ' + id, size: 12.5, tone: 'accent' }));
          });
          for (var b = 0; b < 3; b++) {
            list.push(S.box({ key: 'blk' + b, x: 420 + b * 14, y: 236 + b * 14, w: 200, h: 120, tone: 'purple', z: 3 - b, allowOverlap: true,
              text: b === 0 ? 'block 1\nattention + MLP' : '', size: 14, bold: true }));
          }
          list.push(S.text({ key: 'blkn', x: 548, y: 400, anchor: 'top', text: '× N blocks', size: 14, bold: true, tone: 'purple' }));
          list.push(S.matrix(GH));
          list.push(S.arrow({ key: 'xa', from: 'X@right', to: 'blk0@left', tone: 'accent', flow: true }));
          list.push(S.arrow({ key: 'ha', from: 'blk2@right', to: 'H@left', tone: 'purple', flow: true }));
          list.push(note('Real models stack many blocks: GPT-2 small has 12, the largest open models have over 100.', 510, 700));
          return list;
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Only the last row predicts the next token',
        text: '<p>H has one row per input position. To predict what comes <i>after</i> "the cat sat on the", we take only the <span class="c-orange">last row</span>, the vector at position 4.</p>' +
          '<p>That single vector, shape <code>(4,)</code>, has to hold everything the model has worked out about the whole sentence so far. Thanks to attention it has seen every earlier token.</p>' +
          '<div class="note">The other rows are not wasted. During training each row predicts the token after <i>its</i> position, so one sentence gives 5 training examples at once (more on that in the training chapter).</div>',
        scene: function () {
          var gx = copyOf(GX, { x: 110, label: 'X', dim: true });
          var g = S.matrixGeom(gx);
          var list = [title('Keep the vector at the last position'), pipe(3), S.matrix(gx)];
          IDS.forEach(function (id, r) {
            list.push(S.token({ key: 'tk' + r, x: g.body.x - 52, y: g.rowY(r), anchor: 'center', w: 72, h: 26, text: VOCAB[id] + ' ' + id, size: 12.5, tone: r === 4 ? 'orange' : 'accent', dim: r !== 4 }));
          });
          for (var b = 0; b < 3; b++) {
            list.push(S.box({ key: 'blk' + b, x: 420 + b * 14, y: 236 + b * 14, w: 200, h: 120, tone: 'purple', z: 3 - b, allowOverlap: true, dim: true,
              text: b === 0 ? 'block 1\nattention + MLP' : '', size: 14, bold: true }));
          }
          list.push(S.text({ key: 'blkn', x: 548, y: 400, anchor: 'top', text: '× N blocks', size: 14, bold: true, tone: 'purple', dim: true }));
          list.push(S.matrix(copyOf(GH, { hl: { rows: [4], tone: 'orange' }, focus: true })));
          list.push(S.vector({ key: 'hl', x: 744, y: 470, values: ['•', '•', '•', '•'], cell: 44, cellH: 30, tone: 'orange', label: 'h_last', showShape: '(4,)', from: 'H[4][0]' }));
          list.push(S.arrow({ key: 'hla', from: 'H[4][1]@bottom', to: 'hl@top', tone: 'orange', gap: 8 }));
          return list;
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 4: unembed into one score per token',
        text: '<p>The <span class="term">unembedding</span> matrix <span class="c-purple">W_U</span> (shape <code>4 × 8</code>) turns the 4-number vector into 8 numbers, one per vocabulary token. It is the matrix multiply from the foundations section: <code>(4,) · (4, 8) → (8,)</code>.</p>' +
          '<p>These 8 raw scores are called <span class="term">logit</span>s. Bigger means "more likely next". <b>mat</b> has the biggest, 2.1, and <b>dog</b> is second at 1.2. They can be negative and do not add up to anything in particular.</p>' +
          '<div class="note">Each logit is a dot product between h_last and one column of W_U. Column 5 is in effect a learned "mat-detector". The closer h_last points in that direction, the higher mat scores.</div>',
        scene: function () {
          var wu = [0, 1, 2, 3].map(function () { return ['•', '•', '•', '•', '•', '•', '•', '•']; });
          return [
            title('(4,) · (4, 8) → (8,) logits'),
            pipe(4),
            S.vector({ key: 'hl', x: 110, y: 240, values: ['•', '•', '•', '•'], cell: 44, cellH: 30, tone: 'orange', label: 'h_last', showShape: '(4,)' }),
            S.text({ key: 'dot', x: 345, y: 270, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix({ key: 'WU', x: 390, y: 190, data: wu, cell: 40, cellH: 26, gap: 3, tone: 'purple', label: 'W_U (learned)', showShape: '4 × 8', colLabels: VOCAB }),
            S.vector({ key: 'lg', x: 500, y: 420, anchor: 'top', values: LOGITS, cell: 64, cellH: 36, gap: 6, tone: 'neutral', label: 'logits', showShape: '(8,)', labels: VOCAB, digits: 1,
              hl: { cells: [[0, 5]], tone: 'orange' }, stagger: 50 }),
            S.arrow({ key: 'wa', from: 'WU@bottom', to: 'lg@top', tone: 'purple', flow: true, gap: 4 })
          ];
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Stage 5: softmax turns scores into probabilities',
        text: '<p><span class="term">softmax</span> (from the foundations section) makes the logits into a proper distribution: raise <i>e</i> to each logit, then divide by the total.</p>' +
          '<p>For mat: <code>e^2.1 = ' + Math.exp(2.1).toFixed(3) + '</code>. The sum of all 8 exponentials is <code>' + LOGITS.reduce(function (s, v) { return s + Math.exp(v); }, 0).toFixed(3) + '</code>, so P(mat) = ' + Math.exp(2.1).toFixed(3) + ' / ' + LOGITS.reduce(function (s, v) { return s + Math.exp(v); }, 0).toFixed(3) + ' = <b>' + P1[5].toFixed(4) + '</b>.</p>' +
          '<p>The order stays the same (the biggest logit becomes the biggest probability) but now everything is positive and sums to 1. These are the same green bars you saw in the first chapter.</p>',
        scene: function () {
          return [
            title('softmax(logits) → probabilities'),
            pipe(5),
            S.vector({ key: 'lg', x: 500, y: 152, anchor: 'top', values: LOGITS, cell: 64, cellH: 30, gap: 6, tone: 'neutral', label: 'logits', showShape: '(8,)', digits: 1 }),
            S.arrow({ key: 'wa', from: 'lg@bottom', to: 'probs@top', tone: 'green', label: 'softmax', labelDx: 40, flow: true }),
            bars(P1, null, 'probabilities (sum = ' + P1.reduce(function (a, b) { return a + b; }, 0).toFixed(3) + ')'),
            vocabRow(null)
          ];
        }
      },
      {
        chapter: 'Inside the box',
        title: 'Every shape, end to end',
        text: '<p>Here is the whole trip with every shape written under its stage. Read it left to right:</p>' +
          '<p><code>1 string → (5,) ids → (5, 4) → (5, 4) → keep last (4,) → (8,) logits → (8,) probs → 1 token</code></p>' +
          '<p>Two numbers set every shape: the number of input tokens (5) and the model’s width d_model (4). The vocabulary size (8) only appears at the very end.</p>' +
          '<div class="note scale">For a real model with 1,000 input tokens, d_model 4,096 and a 128k vocabulary: (1000,) → (1000, 4096) → (1000, 4096) → (4096,) → (128000,). Same pipeline, bigger numbers.</div>',
        scene: function () {
          var shapes = ['1 string', '(5,) ids', '(5, 4)', '(5, 4)', '(4,) → (8,)', '(8,) sums to 1', '"mat"'];
          var list = [title('Shapes along the pipeline'), pipe(null)];
          shapes.forEach(function (s, i) {
            list.push(S.token({ key: 'sh' + i, x: 80 + i * 140, y: 170, anchor: 'top', text: s, size: 13, tone: PIPE[i].tone === 'neutral' ? 'muted' : PIPE[i].tone, delay: i * 90 }));
            list.push(S.arrow({ key: 'sha' + i, from: 'st' + i + '@bottom', to: 'sh' + i + '@top', tone: 'muted', head: false, gap: 3 }));
          });
          list.push(S.box({ key: 'dm', x: 500, y: 300, anchor: 'top', w: 620, h: 110, tone: 'purple', size: 15,
            text: 'n_tokens = 5    (grows as the text gets longer)\nd_model  = 4    (fixed when the model is designed)\nvocab    = 8    (fixed by the tokenizer)', mono: true, label: 'the three sizes behind every shape' }));
          list.push(note('If you ever get lost in a later lesson, come back to this row of shapes.', 470, 600));
          return list;
        }
      },

      /* ================= 4. Picking the token ================= */
      {
        chapter: 'Picking the token',
        title: 'Greedy: always take the top bar',
        text: '<p>Back to the last stage: choosing one token from the 8 probabilities. The simplest rule is <span class="term">greedy decoding</span>: take the tallest bar, every time.</p>' +
          '<p>Here that is mat (id ' + argmax(P1) + ', ' + pct(P1[argmax(P1)]) + '). Greedy is predictable (same prompt, same answer) but it tends to get repetitive and dull over long texts, because it never takes the second-best path.</p>',
        code: 'probs = softmax(logits)           # (8,)\nnext_id = int(np.argmax(probs))   # 5 -> "mat"',
        scene: function () {
          return [
            title('Greedy decoding: argmax'),
            S.vector({ key: 'lg', x: 500, y: 152, anchor: 'top', values: LOGITS, cell: 64, cellH: 30, gap: 6, tone: 'neutral', label: 'logits', showShape: '(8,)', digits: 1 }),
            S.arrow({ key: 'wa', from: 'lg@bottom', to: 'probs@top', tone: 'green', label: 'softmax', labelDx: 40 }),
            bars(P1, 5, 'probabilities'),
            vocabRow(5),
            S.token({ key: 'pickd', x: 900, y: 360, anchor: 'center', text: 'argmax → mat', size: 14, tone: 'green', glow: true })
          ];
        }
      },
      {
        chapter: 'Picking the token',
        title: 'Sampling: roll a weighted die',
        text: '<p>The alternative is to <b>sample</b>: pick at random, but in proportion to the probabilities. Lay the 8 probabilities end to end along a line from 0 to 1, draw a random number, and see which segment it lands in.</p>' +
          '<p>Mat’s segment covers ' + CUM[4].toFixed(4) + ' to ' + CUM[5].toFixed(4) + ', so a draw of <code>0.62</code> gives <b>' + VOCAB[drawToken(0.62)] + '</b>. A draw of <code>0.85</code> lands in dog’s segment (' + CUM[5].toFixed(4) + ' to ' + CUM[6].toFixed(4) + ') and gives <b>' + VOCAB[drawToken(0.85)] + '</b>. Mat wins ' + pct(P1[5]) + ' of the time, dog ' + pct(P1[6]) + '.</p>' +
          '<div class="note warn">This is the <b>only</b> random part of an LLM. The network itself is deterministic: the same prompt always gives the same bars. Different answers to the same question come from this sampling step.</div>',
        code: 'rng = np.random.default_rng()\nnext_id = rng.choice(8, p=probs)  # 5 most often',
        scene: function () {
          var X0 = 50, W = 900, Y = 330, list = [title('Sampling: probabilities laid end to end')];
          var start = 0;
          for (var i = 0; i < 8; i++) {
            var w = P1[i] * W;
            list.push(S.box({ key: 'seg' + i, x: X0 + start * W, y: Y, w: w, h: 54, tone: i === 5 ? 'green' : (i === 6 ? 'orange' : 'neutral'),
              text: w > 70 ? VOCAB[i] + '\n' + pct(P1[i]) : (w > 36 ? VOCAB[i] : ''), size: 12.5, bold: i === 5, mono: true, tip: VOCAB[i] + ': ' + pct(P1[i]),
              cls: 'seg', delay: i * 60 }));
            start += P1[i];
          }
          list.push(S.text({ key: 'z0', x: X0, y: Y + 62, anchor: 'top', text: '0', size: 13, tone: 'muted', mono: true }));
          list.push(S.text({ key: 'z1', x: X0 + W, y: Y + 62, anchor: 'tr', text: '1', size: 13, tone: 'muted', mono: true }));
          list.push(S.token({ key: 'r1', x: X0 + 0.62 * W, y: 250, anchor: 'center', text: 'r = 0.62', size: 14, tone: 'green' }));
          list.push(S.token({ key: 'r2', x: X0 + 0.85 * W, y: 200, anchor: 'center', text: 'r = 0.85', size: 14, tone: 'orange' }));
          list.push(S.arrow({ key: 'r1a', points: ['r1@bottom', [X0 + 0.62 * W, Y - 2]], tone: 'green', gap: 2 }));
          list.push(S.arrow({ key: 'r2a', points: ['r2@bottom', [X0 + 0.85 * W, Y - 2]], tone: 'orange', gap: 2 }));
          list.push(note('Small segments like <eos> and ran are thin but never zero width, so every token can be drawn now and then. Hover a segment to see its probability.', 450, 760));
          return list;
        }
      },
      {
        chapter: 'Picking the token',
        title: 'Temperature: sharpen or flatten the bars',
        text: '<p>Before sampling you can divide the logits by a <span class="term">temperature</span> T. Drag the slider. The bars are recomputed from the real logits on every move.</p>' +
          '<ul><li><b>T = 0.5</b>: mat jumps to ' + pct(softmax(LOGITS, 0.5)[5]) + '. Safer and more repetitive.</li>' +
          '<li><b>T = 1</b>: the model’s own distribution (mat ' + pct(P1[5]) + ').</li>' +
          '<li><b>T = 2</b>: mat drops to ' + pct(softmax(LOGITS, 2)[5]) + '. More surprising, and eventually nonsense.</li></ul>' +
          '<p>As T → 0 sampling becomes greedy. Lesson 8 adds top-k and top-p, which trim the long tail.</p>',
        scene: function (S, ctx) {
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          var p = softmax(LOGITS, T);
          return [
            title('softmax(logits / T)'),
            S.vector({ key: 'lg', x: 500, y: 152, anchor: 'top', values: LOGITS, cell: 64, cellH: 30, gap: 6, tone: 'neutral', label: 'logits', showShape: '(8,)', digits: 1 }),
            S.arrow({ key: 'wa', from: 'lg@bottom', to: 'probs@top', tone: 'orange', label: '÷ T, then softmax', labelDx: 70 }),
            bars(p, argmax(p), 'probabilities', { max: 1 }),
            vocabRow(argmax(p)),
            S.html({ key: 'ui', x: 30, y: 300, w: 140, h: 120,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">T = <span id="tv">1.00</span></div>' +
                '<input id="tslider" type="range" min="0.2" max="3" step="0.05" value="1" style="width:100%">' +
                '<div style="font-size:11.5px;color:var(--muted);margin-top:4px;line-height:1.35">left: confident<br>right: flat</div>' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var slider = el.querySelector('#tslider'), out = el.querySelector('#tv');
          if (!slider) return;
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          slider.value = String(T);
          out.textContent = T.toFixed(2);
          function onInput() { ctx.state.T = parseFloat(slider.value); out.textContent = ctx.state.T.toFixed(2); ctx.refresh(); }
          slider.addEventListener('input', onInput);
          return function () { slider.removeEventListener('input', onInput); };
        }
      },

      /* ================= 5. Where the knowledge lives ================= */
      {
        chapter: 'Where knowledge lives',
        title: 'The knowledge is in the parameters',
        text: '<p>The glowing stages are the only places where the model stores anything it has learned: the embedding matrix E, the weights inside every transformer block, and W_U. Together these numbers are the model’s <span class="term">parameters</span>.</p>' +
          '<p>Our toy E alone is 8 × 4 = 32 numbers, and W_U is another 4 × 8 = 32. There is no database of facts and no list of rules anywhere else. "Paris is the capital of France" is stored only as patterns spread across these numbers.</p>' +
          '<div class="note scale">GPT-2 small: 124 million parameters. GPT-3: 175 billion. Llama 3: 8, 70 or 405 billion. The "large" in Large Language Model refers to this count.</div>',
        scene: function () {
          return [
            title('Learned numbers live in three places'),
            pipe([2, 3, 4]),
            S.matrix(copyOf(GE, { x: 90, y: 200, label: 'E (8 × 4) = 32 params' })),
            S.box({ key: 'blkp', x: 500, y: 320, anchor: 'center', w: 220, h: 110, tone: 'purple', bold: true, size: 14, text: 'every block:\nattention weights\n+ MLP weights', label: 'transformer blocks' }),
            S.matrix({ key: 'WU', x: 650, y: 230, data: [0, 1, 2, 3].map(function () { return ['•', '•', '•', '•', '•', '•', '•', '•']; }), cell: 34, cellH: 26, gap: 3, tone: 'purple', label: 'W_U (4 × 8) = 32 params', showShape: '4 × 8' }),
            note('Using the model only reads these numbers. Training is the only thing that changes them.', 520, 640)
          ];
        }
      },
      {
        chapter: 'Where knowledge lives',
        title: 'Training: punish low probability on the right token',
        text: '<p>Where do the parameters come from? Training. Take real text, hide the next token, and check how much probability the model gave to the token that actually came next.</p>' +
          '<p>In our sentence the true next token is mat, and the model gave it ' + P1[5].toFixed(4) + '. The <span class="term">cross-entropy loss</span> is <code>−log(' + P1[5].toFixed(4) + ') = ' + LOSS.toFixed(4) + '</code>. If it had given mat 1.0 the loss would be 0. If it had given mat 0.01 the loss would be ' + (-Math.log(0.01)).toFixed(2) + '.</p>' +
          '<p>Gradient descent (foundations lessons 5–6) then nudges every parameter slightly in the direction that would make P(mat) larger next time.</p>',
        scene: function () {
          return [
            title('loss = −log P(correct token)'),
            S.token({ key: 'run', x: 500, y: 100, anchor: 'center', text: 'training text: "the cat sat on the mat"', size: 15, tone: 'accent' }),
            bars(P1, 5, 'P(next token | "the cat sat on the")', { x: 80, y: 170, h: 200, labels: VOCAB }),
            S.token({ key: 'tgt', x: barCX(5) - 100, y: 228, anchor: 'center', text: 'true answer', size: 13, tone: 'green', allowOverlap: true }),
            S.box({ key: 'loss', x: 870, y: 260, anchor: 'center', w: 170, h: 74, tone: 'red', mono: true, bold: true, size: 15,
              text: '−log(' + P1[5].toFixed(4) + ')\n= ' + LOSS.toFixed(4), label: 'loss' }),
            S.arrow({ key: 'la', from: 'probs.bar[5]@right', to: 'loss@left', tone: 'red', dashed: true }),
            note('The bigger the bar on the correct token, the smaller the loss. Training pushes that bar up, over and over, on trillions of examples.', 470, 760)
          ];
        }
      },
      {
        chapter: 'Where knowledge lives',
        title: 'One sentence, five lessons at once',
        text: '<p>Recall that H has one row per position. During training, <b>every</b> row predicts the token after its own position, so the single sentence "the cat sat on the mat" gives 5 training examples in one run:</p>' +
          '<p><code>the → cat</code>, <code>the cat → sat</code>, <code>… → on</code>, <code>… → the</code>, <code>… → mat</code>. The 5 losses are averaged and the parameters are updated once.</p>' +
          '<div class="note scale">Pre-training repeats this over roughly 1–15 trillion tokens of text. That is the expensive part: weeks on thousands of GPUs. Lesson 10 covers it, plus the later tuning stages.</div>',
        scene: function () {
          var words = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
          var list = [title('Every position is a training example')];
          words.forEach(function (w, i) {
            list.push(S.token({ key: 'tw' + i, x: 150 + i * 140, y: 170, anchor: 'center', w: 84, h: 36, text: w, size: 16, tone: 'accent' }));
          });
          for (var i = 0; i < 5; i++) {
            list.push(S.token({ key: 'tt' + i, x: 150 + (i + 1) * 140, y: 330, anchor: 'center', w: 84, h: 36, text: words[i + 1], size: 16, tone: 'green', delay: i * 120, sub: 'target ' + (i + 1) }));
            list.push(S.arrow({ key: 'tra' + i, from: 'tw' + i + '@bottom', to: 'tt' + i + '@top', tone: 'green', dashed: true, delay: i * 120 }));
          }
          list.push(note('Each arrow means "the vector at this position must predict that token". The causal mask (lesson 6) stops a position from peeking at its own answer.', 440, 760));
          return list;
        }
      },
      {
        chapter: 'Where knowledge lives',
        title: 'Base model vs. assistant',
        text: '<p>After pre-training you have a <b>base model</b>: a superb text-continuer with no particular manners. Ask it a question and it may continue with more questions, because on the web questions often come in lists.</p>' +
          '<p>Further training on example conversations (instruction tuning) and on human preferences (RLHF) teaches it to continue a chat template with a helpful answer instead. The machine and the loop are unchanged. Only the parameters moved.</p>',
        scene: function () {
          return [
            title('Same architecture, different parameters'),
            S.box({ key: 'q', x: 500, y: 120, anchor: 'center', w: 460, h: 50, text: 'What is the capital of France?', tone: 'accent', size: 16, label: 'the same prompt' }),
            S.box({ key: 'base', x: 260, y: 280, anchor: 'center', w: 360, h: 120, tone: 'purple', size: 14,
              text: 'What is the capital of Germany?\nWhat is the capital of Spain?\n…', mono: true, label: 'base model (pre-trained only)' }),
            S.box({ key: 'chat', x: 740, y: 280, anchor: 'center', w: 360, h: 120, tone: 'green', size: 14,
              text: 'The capital of France\nis Paris.', mono: true, label: 'assistant (instruction-tuned + RLHF)' }),
            S.arrow({ key: 'qa', from: 'q@bottom', to: 'base@top', tone: 'purple' }),
            S.arrow({ key: 'qb', from: 'q@bottom', to: 'chat@top', tone: 'green' }),
            note('Both outputs are perfectly good next-token predictions. They are predictions of different kinds of document.', 420, 700)
          ];
        }
      },

      /* ================= 6. Using one ================= */
      {
        chapter: 'Using one',
        title: 'The same pipeline in real code',
        text: '<p>Here is the whole chapter in real code, with GPT-2 from Hugging Face. Every line on the stage maps to a stage you have seen:</p>' +
          '<ul><li>line 6: the tokenizer gives ids, shape <code>(1, 5)</code> (a batch of one sentence)</li>' +
          '<li>line 8: embedding + transformer blocks + unembedding, giving logits <code>(1, 5, 50257)</code>, one row of 50,257 scores per position</li>' +
          '<li>line 9: keep the last position <code>[0, -1]</code> and softmax it</li>' +
          '<li>line 10: greedy pick, then decode the id back to text</li></ul>' +
          '<p>GPT-2’s tokenizer also splits "the cat sat on the" into 5 tokens: <code>the · ␣cat · ␣sat · ␣on · ␣the</code> (ids 1169, 3797, 3332, 319, 262). Lesson 2 explains the leading spaces.</p>',
        scene: function () {
          return [
            title('GPT-2, end to end'),
            S.code({ key: 'cd', x: 60, y: 80, w: 880, h: 330, title: 'next_token.py', lang: 'py', hl: [6, 8, 9],
              code: 'import torch\nfrom transformers import AutoTokenizer, AutoModelForCausalLM\n\ntok = AutoTokenizer.from_pretrained("gpt2")\nmodel = AutoModelForCausalLM.from_pretrained("gpt2")\nids = tok("the cat sat on the", return_tensors="pt").input_ids   # (1, 5)\nwith torch.no_grad():\n    logits = model(ids).logits              # (1, 5, 50257)\nprobs = torch.softmax(logits[0, -1], dim=-1) # (50257,)\nprint(tok.decode(probs.argmax()))         # greedy next token' }),
            note('model.generate(ids, max_new_tokens=20) wraps this in the run → pick → append loop from chapter 2.', 450, 760)
          ];
        }
      },
      {
        chapter: 'Using one',
        title: 'The context window: a hard limit on input',
        text: '<p>The input cannot grow forever. Every model has a <span class="term">context window</span>: the most tokens it can process in one run. Everything (your prompt, the conversation so far, and the answer being generated) must fit inside it.</p>' +
          '<p>Here the window is 12 tokens. The <span class="c-red">red</span> tokens at the front have fallen out. The model simply cannot see them, as if they were never written.</p>' +
          '<div class="note scale">GPT-2: 1,024 tokens. Current models: 128k to over 1 million. Longer windows cost more, because attention compares every token with every other one (lesson 9).</div>',
        scene: function () {
          var n = 16, WIN = 12, list = [title('Only the last 12 tokens fit')];
          var words = ['once', 'upon', 'a', 'time', 'the', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'the', 'dog', 'ran', 'to', 'the'];
          for (var i = 0; i < n; i++) {
            var out = i < n - WIN;
            list.push(S.token({ key: 'cw' + i, x: 60 + i * 56, y: 260, anchor: 'center', w: 50, h: 32, text: words[i], size: 12.5, tone: out ? 'red' : 'accent', dim: out, delay: i * 30 }));
          }
          list.push(S.region({ key: 'win', x: 60 + (n - WIN) * 56 - 32, y: 220, w: WIN * 56 + 8, h: 80, title: 'context window = 12 tokens', tone: 'orange' }));
          list.push(S.token({ key: 'cwn', x: 60 + n * 56 - 8, y: 260, anchor: 'center', w: 30, h: 32, text: '?', size: 14, tone: 'orange', pulse: true }));
          list.push(S.text({ key: 'lost', x: 60 + (n - WIN) * 28 - 30, y: 320, anchor: 'top', text: 'out of view', size: 13, tone: 'red', bold: true }));
          list.push(note('Chat apps work around this by summarising or dropping old turns. Retrieval (the RAG section) works around it by fetching only the relevant text.', 420, 760));
          return list;
        }
      },
      {
        chapter: 'Using one',
        title: 'Your map for the rest of this section',
        text: '<p>That is the whole LLM: a tokenizer, an embedding lookup, a stack of transformer blocks, an unembedding and a softmax, run in a loop that appends one token at a time.</p>' +
          '<p>Every following lesson zooms into one box on this map, with every number shown. Next up is the first stage: <b>how text is cut into tokens</b>.</p>',
        scene: function () {
          var subs = ['', 'lesson 2', 'lessons 3–4', 'lessons 5–7', 'lesson 8', 'lesson 8', 'lesson 8'];
          return [
            title('One box per lesson'),
            pipe(1, { subs: subs }),
            S.box({ key: 'loop', x: 300, y: 260, anchor: 'center', w: 300, h: 70, tone: 'neutral', text: 'KV cache & context window', bold: true, size: 14, sub: 'lesson 9' }),
            S.box({ key: 'train', x: 700, y: 260, anchor: 'center', w: 300, h: 70, tone: 'purple', text: 'training the parameters', bold: true, size: 14, sub: 'lesson 10' }),
            note('The glowing stage is next: lesson 2, tokenization.', 400, 600)
          ];
        }
      }
    ],

    summary: [
      'An LLM does one job: given tokens, output a <b>probability for every token in its vocabulary</b> as the next one.',
      'Text is generated <b>autoregressively</b>: run the model, pick one token, append it, run again, until <code>&lt;eos&gt;</code> or a length limit.',
      'Inside: tokenizer → embedding (5 × 4) → transformer blocks (5 × 4) → last row (4,) → unembed to logits (8,) → softmax → pick.',
      'Picking is the only random part: greedy takes the argmax, sampling draws in proportion, and temperature sharpens or flattens the distribution first.',
      'All knowledge lives in the learned <b>parameters</b>, which training sets by minimising −log P(correct next token) over trillions of tokens.',
      'A chatbot is the same loop continuing a <b>chat template</b>, and everything must fit in the <b>context window</b>.'
    ],

    quiz: [
      {
        q: 'What does <b>one</b> run of an LLM produce?',
        options: ['A full sentence', 'One probability for every token in the vocabulary, for the next position', 'The single most likely next word', 'A probability for every possible sentence'],
        answer: 1,
        why: 'A single forward pass ends in a softmax over the whole vocabulary: a distribution over the next token. Picking one token from it, and looping to make a sentence, happens outside the network.'
      },
      {
        q: 'You ask the same model the same question twice and get two different answers. Where did the difference come from?',
        options: ['The parameters changed between the two runs', 'The transformer blocks are random', 'The sampling step that picks a token from the distribution', 'The tokenizer split the question differently'],
        answer: 2,
        why: 'The network is deterministic: same input, same probabilities. Randomness enters only when a token is sampled from those probabilities (greedy decoding would give the same answer both times).'
      },
      {
        q: 'Our prompt has 5 tokens and d_model = 4. What is the shape of the vector used to compute the logits for the next token?',
        options: ['(5, 4)', '(4,)', '(8,)', '(5,)'],
        answer: 1,
        why: 'The transformer outputs (5, 4), one row per position, but only the last row (4,) predicts the next token. Multiplying it by W_U (4 × 8) then gives the 8 logits.'
      },
      {
        q: 'The model gives the correct next token a probability of 0.4754. What is the cross-entropy loss, and what does training try to do?',
        options: ['0.4754; make it smaller', '−log(0.4754) ≈ 0.7436; push P(correct) up so the loss falls', '1 − 0.4754 = 0.5246; push P(correct) down', 'log(0.4754); make the logits all equal'],
        answer: 1,
        why: 'Cross-entropy is −log of the probability on the correct token. It reaches 0 only when that probability is 1, so lowering the loss means raising the correct bar.'
      },
      {
        q: 'Raising the temperature from 1 to 2 before sampling does what to "mat" (47.5% at T = 1)?',
        options: ['Raises it to about 79%', 'Leaves it unchanged, temperature only affects speed', 'Lowers it to about 27.6%, flattening the distribution', 'Makes it 0'],
        answer: 2,
        why: 'Dividing logits by T = 2 shrinks the gaps between them, so after softmax the probabilities are more even: mat falls to 27.6% and the rarer tokens gain. T &lt; 1 does the opposite.'
      }
    ]
  });
})();
