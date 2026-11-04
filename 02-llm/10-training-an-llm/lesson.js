/* Lesson 02-llm/10 — Training an LLM.
   Pre-training (next-token cross-entropy on the running sentence), scale,
   instruction tuning with a loss mask, preference tuning (reward model,
   Bradley-Terry, PPO, DPO) and LoRA on the toy Wq from the attention lessons.
   Every number below is computed here from the shared toy inputs. */

(function () {
  'use strict';

  /* ================= shared toy data ================= */
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var SENT = [1, 2, 3, 4, 1, 5];                     /* "the cat sat on the mat" */
  var LOGITS = [-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5];
  var TARGET = 5;                                    /* "mat" */

  function softmax(z) {
    var m = Math.max.apply(null, z);
    var e = z.map(function (v) { return Math.exp(v - m); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }
  function f(v, d) { return Number(v).toFixed(d == null ? 3 : d); }
  function sci(v) {
    var e = v.toExponential(1).split('e+');
    var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
    return e[0] + ' × 10' + e[1].split('').map(function (d) { return SUP[+d]; }).join('');
  }
  function sig(x) { return 1 / (1 + Math.exp(-x)); }

  var P = softmax(LOGITS);
  var PMAT = P[TARGET];
  var LOSS = -Math.log(PMAT);
  var LOSS0 = Math.log(8);                           /* uniform over 8 tokens */
  var ONEHOT = VOCAB.map(function (_, i) { return i === TARGET ? 1 : 0; });
  var GRAD = P.map(function (p, i) { return p - ONEHOT[i]; });

  /* gradient steps applied directly to the logits, lr = 0.5 */
  var LR = 0.5;
  function afterSteps(k) {
    var z = LOGITS.slice();
    for (var s = 0; s < k; s++) {
      var p = softmax(z);
      z = z.map(function (v, i) { return v - LR * (p[i] - ONEHOT[i]); });
    }
    return z;
  }
  var Z1 = afterSteps(1), P1 = softmax(Z1);

  /* p(correct next token) at every position of the sentence (a partly trained model) */
  var POS_P = [0.21, 0.38, 0.55, 0.62, PMAT];
  var POS_L = POS_P.map(function (p) { return -Math.log(p); });
  var MEAN_L = POS_L.reduce(function (a, b) { return a + b; }, 0) / POS_L.length;

  /* compute budget: 6 · N · D */
  var N_PARAMS = 7e9, D_TOKENS = 2e12;
  var FLOPS = 6 * N_PARAMS * D_TOKENS;               /* 8.4e22 */
  var GPU_FLOPS = 1e15 * 0.4;                        /* 1 PFLOP/s peak at 40% utilisation */
  var GPU_HOURS = FLOPS / GPU_FLOPS / 3600;
  var DAYS_1024 = GPU_HOURS / 1024 / 24;

  /* reward model / Bradley-Terry */
  var RA = 1.2, RB = -0.3;
  var PAB = sig(RA - RB);
  var RM_LOSS = -Math.log(PAB);

  /* LoRA on the toy Wq from the attention lessons; x = the "cat" row of X */
  var WQ = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var XCAT = [1.0, 0.1, 0.9, 0.2];
  var LA = [0.4, -0.2, 0.6, 0.1];                    /* A: 4 × 1, applied first */
  var LB = [0.5, -0.25];                             /* B: 1 × 2, starts at zero */
  var DW = LA.map(function (a) { return LB.map(function (b) { return +(a * b).toFixed(4); }); });
  var XW = [0, 1].map(function (j) { return XCAT.reduce(function (s, v, k) { return s + v * WQ[k][j]; }, 0); });
  var XA = XCAT.reduce(function (s, v, k) { return s + v * LA[k]; }, 0);
  var XAB = LB.map(function (b) { return XA * b; });
  var H = [XW[0] + XAB[0], XW[1] + XAB[1]];
  var WM = WQ.map(function (row, i) { return row.map(function (v, j) { return +(v + DW[i][j]).toFixed(4); }); });

  /* ================= helpers ================= */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return S.text({ key: 'n', x: 500, y: y || 500, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function cp(o, extra) {
    var r = {}, k;
    for (k in o) r[k] = o[k];
    for (k in (extra || {})) r[k] = extra[k];
    return r;
  }

  /* ---- chapter 1: the three-stage pipeline ---- */
  var STAGES = [
    { key: 'st1', x: 190, text: 'Pre-training', sub: 'trillions of tokens · weeks–months', tone: 'purple' },
    { key: 'st2', x: 500, text: 'Instruction tuning', sub: '10k–1M examples · hours–days', tone: 'purple' },
    { key: 'st3', x: 810, text: 'Preference tuning', sub: 'RLHF or DPO · days', tone: 'purple' }
  ];
  function pipeline(focus, extra) {
    var out = [];
    STAGES.forEach(function (s, i) {
      out.push(S.box({
        key: s.key, x: s.x, y: 250, anchor: 'center', w: 230, h: 76, text: s.text, size: 17, bold: true,
        tone: focus === i ? 'orange' : s.tone, sub: s.sub, label: 'stage ' + (i + 1),
        dim: focus != null && focus !== i, glow: focus === i
      }));
    });
    out.push(S.token({ key: 'm0', x: 75, y: 380, anchor: 'center', text: 'random', tone: 'muted', size: 14 }));
    out.push(S.token({ key: 'm1', x: 345, y: 380, anchor: 'center', text: 'base model', tone: 'green', size: 14 }));
    out.push(S.token({ key: 'm2', x: 655, y: 380, anchor: 'center', text: 'instruct model', tone: 'green', size: 14 }));
    out.push(S.token({ key: 'm3', x: 920, y: 380, anchor: 'center', text: 'assistant', tone: 'green', size: 14 }));
    out.push(S.arrow({ key: 'pa1', from: 'st1@right', to: 'st2@left', tone: 'muted' }));
    out.push(S.arrow({ key: 'pa2', from: 'st2@right', to: 'st3@left', tone: 'muted' }));
    return out.concat(extra || []);
  }

  /* ---- chapter 2: the running sentence ---- */
  var TX = [120, 272, 424, 576, 728, 880];
  function sentence(y, opt) {
    opt = opt || {};
    var out = [];
    SENT.forEach(function (id, i) {
      if (opt.drop && i === 5) return;
      out.push(S.token({
        key: 'tok' + i, x: TX[i], y: y, anchor: 'center', text: VOCAB[id], size: opt.size || 18, tone: 'accent',
        dim: opt.focus != null && opt.focus !== i, glow: opt.focus === i,
        sub: opt.ids ? 'id ' + id : null
      }));
    });
    return out;
  }
  function targets(y, opt) {
    opt = opt || {};
    var out = [];
    for (var i = 0; i < 5; i++) {
      out.push(S.token({
        key: 'tgt' + i, x: TX[i], y: y, anchor: 'center', text: VOCAB[SENT[i + 1]], size: 18, tone: 'green',
        from: 'tok' + (i + 1), dim: opt.focus != null && opt.focus !== i, glow: opt.focus === i,
        sub: opt.probs ? 'p = ' + f(POS_P[i], 2) : null
      }));
    }
    return out;
  }
  var VEC_LOGITS = { key: 'zv', x: 40, y: 250, values: LOGITS, labels: VOCAB, cell: 50, cellH: 40, digits: 1, tone: 'accent', label: 'logits at the last position', showShape: '1 × 8' };
  function probBars(values, hlIdx, lbl) {
    return S.bars({ key: 'pb', x: 560, y: 150, w: 400, h: 250, values: values, labels: VOCAB, max: 1, digits: 3, tone: 'green', hl: hlIdx == null ? TARGET : hlIdx, label: lbl || 'softmax → probabilities' });
  }
  function ctxRow() {
    var out = [];
    for (var i = 0; i < 5; i++) {
      out.push(S.token({ key: 'tok' + i, x: 110 + i * 92, y: 110, anchor: 'center', text: VOCAB[SENT[i]], size: 15, tone: 'accent', dim: i !== 4, glow: i === 4 }));
    }
    out.push(S.token({ key: 'tgt4', x: 600, y: 110, anchor: 'center', text: 'target: mat', size: 15, tone: 'green' }));
    return out;
  }

  /* -ln(p) curve, drawn as inline SVG */
  function nllSvg(showTrained) {
    var W = 420, Hh = 260, x0 = 40, y0 = 20, pw = 360, ph = 200;
    function X(p) { return x0 + p * pw; }
    function Y(l) { return y0 + ph - (l / 4) * ph; }
    var pts = [];
    for (var p = 0.02; p <= 1.0001; p += 0.01) pts.push(X(p).toFixed(1) + ',' + Y(Math.min(4, -Math.log(p))).toFixed(1));
    var s = '<svg width="' + W + '" height="' + Hh + '" viewBox="0 0 ' + W + ' ' + Hh + '" style="font:12px var(--font);overflow:visible">' +
      '<line x1="' + x0 + '" y1="' + (y0 + ph) + '" x2="' + (x0 + pw) + '" y2="' + (y0 + ph) + '" stroke="var(--muted)"/>' +
      '<line x1="' + x0 + '" y1="' + y0 + '" x2="' + x0 + '" y2="' + (y0 + ph) + '" stroke="var(--muted)"/>' +
      '<polyline fill="none" stroke="var(--t-purple)" stroke-width="2.5" points="' + pts.join(' ') + '"/>' +
      '<text x="' + (x0 + pw) + '" y="' + (y0 + ph + 18) + '" text-anchor="end" fill="var(--muted)">p(correct token) → 1</text>' +
      '<text x="' + (x0 - 6) + '" y="' + (y0 + ph + 18) + '" fill="var(--muted)">0</text>' +
      '<text x="' + (x0 + pw) + '" y="' + (y0 + 4) + '" text-anchor="end" fill="var(--muted)">loss = −ln p</text>';
    function dot(pv, tone, lbl, dy) {
      return '<circle cx="' + X(pv) + '" cy="' + Y(-Math.log(pv)) + '" r="6" fill="var(--t-' + tone + ')"/>' +
        '<text x="' + (X(pv) + 10) + '" y="' + (Y(-Math.log(pv)) + dy) + '" fill="var(--t-' + tone + ')" font-weight="700">' + lbl + '</text>';
    }
    s += dot(0.125, 'red', 'untrained: p = 0.125 → ' + f(LOSS0), -6);
    if (showTrained) s += dot(PMAT, 'green', 'trained: p = ' + f(PMAT, 4) + ' → ' + f(LOSS), -8);
    return s + '</svg>';
  }

  /* illustrative scaling-law loss curve: L(D) = 1.7 + 2.8 · D^-0.35, D in billions of tokens */
  function curveSvg() {
    var W = 560, Hh = 320, x0 = 50, y0 = 30, pw = 480, ph = 240;
    function L(d) { return 1.7 + 2.8 * Math.pow(d, -0.35); }
    function X(lg) { return x0 + (lg / 4) * pw; }            /* log10(D in B) 0..4 → 1B..10T */
    function Y(l) { return y0 + ph - ((l - 1.5) / 3) * ph; }
    var pts = [];
    for (var lg = 0; lg <= 4.0001; lg += 0.05) pts.push(X(lg).toFixed(1) + ',' + Y(L(Math.pow(10, lg))).toFixed(1));
    var s = '<svg width="' + W + '" height="' + Hh + '" viewBox="0 0 ' + W + ' ' + Hh + '" style="font:12px var(--font);overflow:visible">' +
      '<line x1="' + x0 + '" y1="' + (y0 + ph) + '" x2="' + (x0 + pw) + '" y2="' + (y0 + ph) + '" stroke="var(--muted)"/>' +
      '<line x1="' + x0 + '" y1="' + y0 + '" x2="' + x0 + '" y2="' + (y0 + ph) + '" stroke="var(--muted)"/>' +
      '<line x1="' + x0 + '" y1="' + Y(1.7) + '" x2="' + (x0 + pw) + '" y2="' + Y(1.7) + '" stroke="var(--t-red)" stroke-dasharray="5 4"/>' +
      '<text x="' + X(1.3) + '" y="' + (Y(1.7) - 8) + '" fill="var(--t-red)">irreducible loss (text is genuinely uncertain)</text>' +
      '<polyline fill="none" stroke="var(--t-purple)" stroke-width="3" points="' + pts.join(' ') + '"/>';
    ['1B', '10B', '100B', '1T', '10T'].forEach(function (t, i) {
      s += '<text x="' + X(i) + '" y="' + (y0 + ph + 18) + '" text-anchor="middle" fill="var(--muted)">' + t + '</text>';
    });
    s += '<text x="' + (x0 + pw / 2) + '" y="' + (y0 + ph + 38) + '" text-anchor="middle" fill="var(--muted)">training tokens seen (log scale)</text>' +
      '<text x="' + (x0 - 4) + '" y="' + (y0 - 12) + '" fill="var(--muted)">average loss</text>';
    return s + '</svg>';
  }

  /* ---- chapter 4: chat template ---- */
  var CHAT = [
    { t: '<|user|>', r: 0 }, { t: 'Capital', r: 0 }, { t: 'of', r: 0 }, { t: 'France?', r: 0 },
    { t: '<|assistant|>', r: 0 }, { t: 'Paris', r: 1 }, { t: '.', r: 1 }, { t: '<|end|>', r: 1 }
  ];
  var CX = [186, 287, 363, 438, 562, 712, 774, 844];
  function chatRow(mask) {
    return CHAT.map(function (c, i) {
      return S.token({
        key: 'ch' + i, x: CX[i], y: 220, anchor: 'center', text: c.t, size: 15, style: 'font-variant-ligatures:none',
        tone: mask ? (c.r ? 'green' : 'red') : (c.r ? 'green' : 'accent'),
        dim: mask && !c.r,
        sub: mask ? (c.r ? 'loss ✓' : 'ignored') : null
      });
    });
  }

  /* ---- chapter 6: LoRA matrices ---- */
  var GW = { key: 'W', x: 70, y: 200, data: WQ, cell: 46, cellH: 38, tone: 'purple', label: 'W (frozen)', showShape: '4 × 2', digits: 0 };
  var GLA = { key: 'LA', x: 420, y: 200, data: LA.map(function (v) { return [v]; }), cell: 50, cellH: 38, tone: 'orange', label: 'A', showShape: '4 × 1', digits: 1 };
  var GLB = { key: 'LB', x: 560, y: 200, data: [LB], cell: 56, cellH: 38, tone: 'orange', label: 'B', showShape: '1 × 2', digits: 2 };
  var GDW = { key: 'DW', x: 790, y: 200, data: DW, cell: 62, cellH: 38, tone: 'orange', label: 'ΔW = A · B', showShape: '4 × 2', digits: 3 };

  function loraCounts(d, r) { return { full: d * d, lora: 2 * d * r, pct: 100 * 2 * d * r / (d * d) }; }

  LV.create({
    glossary: {
      'pre-training': 'The first and by far the largest stage of training: next-token prediction on trillions of tokens of ordinary text. Produces a base model.',
      'base model': 'A model that has only been pre-trained. It continues text very well but does not reliably follow instructions or answer questions.',
      'weights': 'The learned numbers inside the model (embedding table, Wq, Wk, Wv, feed-forward matrices…). Training is the process of choosing them.',
      'cross-entropy': 'The loss for a prediction: −ln of the probability the model gave to the correct answer. 0 when it was 100% sure and right; large when it was confidently wrong.',
      'gradient': 'For every weight, how much the loss would change if that weight were nudged up a little. Gradient descent moves each weight a small step against its gradient.',
      'learning rate': 'How big a step gradient descent takes each update. Too big and training blows up; too small and it crawls.',
      'teacher forcing': 'Feeding the model the real previous tokens during training, not its own guesses, so every position can be trained in parallel in one forward pass.',
      'batch': 'A group of training sequences processed together; their losses are averaged before one weight update.',
      'corpus': 'The body of text a model is trained on — web pages, books, code, papers — after filtering and de-duplication.',
      'FLOP': 'One floating-point operation (a multiply or an add). Training compute is counted in FLOPs.',
      'scaling law': 'An empirical rule that loss falls smoothly and predictably (roughly as a power law) as parameters, data and compute grow.',
      'instruction tuning': 'Also called supervised fine-tuning (SFT): continue training a base model on example conversations, prompt → good response.',
      'chat template': 'A fixed format with special tokens that marks who is speaking, e.g. <|user|> … <|assistant|> … <|end|>. The model learns to answer after <|assistant|>.',
      'loss mask': 'Positions whose loss is ignored. In instruction tuning the prompt tokens are masked so the model is only trained to write the response.',
      'RLHF': 'Reinforcement learning from human feedback: train a reward model from human preferences, then push the LLM toward responses that score highly.',
      'preference pair': 'Two responses to the same prompt plus a label saying which one a person preferred (chosen vs rejected).',
      'reward model': 'A copy of the LLM with its vocabulary head replaced by a single number output: a score for how good a response is.',
      'Bradley-Terry': 'A model of comparisons: the probability that A beats B is sigmoid(score_A − score_B).',
      'policy': 'In RL language, the model being trained — here the LLM itself, which "acts" by choosing tokens.',
      'PPO': 'Proximal Policy Optimization — the RL algorithm classically used for RLHF. It takes careful, clipped steps so the policy changes a little at a time.',
      'KL penalty': 'A term that punishes the model for drifting too far from the reference (pre-RL) model, measured by KL divergence between their token distributions.',
      'reward hacking': 'The policy finds outputs the reward model scores highly that people do not actually want — the reward model\'s blind spots get exploited.',
      'DPO': 'Direct Preference Optimization — trains on preference pairs with a simple classification-style loss, with no separate reward model and no RL loop.',
      'full fine-tuning': 'Updating every weight of the model on new data. Needs gradients and optimizer state for all of them.',
      'optimizer state': 'Extra numbers the optimizer keeps per weight. Adam keeps two (a running mean and a running variance of the gradient).',
      'LoRA': 'Low-Rank Adaptation: freeze the original weights W and learn a small update ΔW = A · B made of two thin matrices.',
      'rank': 'Here, the inner width r of the LoRA matrices A (d × r) and B (r × k). Small r means few trainable numbers.',
      'adapter': 'A small set of extra trained weights (like LoRA\'s A and B) that plugs into a frozen base model.'
    },

    steps: [
      /* ================= chapter 1: big picture ================= */
      {
        chapter: 'The big picture',
        title: 'A new model knows nothing',
        text: '<p>On the left is one weight matrix of a brand-new model — the <span class="c-purple">Wq</span> slot from the Self-Attention lesson, but filled with random numbers. ' +
          'Every one of the model\'s <span class="term">weights</span> starts like this.</p>' +
          '<p>Feed it <span class="c-accent">"the cat sat on the"</span> and the 8 output probabilities come out almost flat: every token gets about <b>1/8 = 0.125</b>. The model has no preference for "mat" at all.</p>' +
          '<p><b>Training</b> is the process of turning those random numbers into ones that put most of the probability on the right next token. This lesson walks through every stage of it.</p>',
        scene: function () {
          var rnd = [[0.03, -0.11, 0.07, 0.02], [-0.05, 0.09, -0.01, 0.12], [0.08, 0.01, -0.06, -0.04], [-0.02, -0.07, 0.10, 0.05]];
          var flat = [0.124, 0.126, 0.125, 0.124, 0.126, 0.125, 0.125, 0.125];
          return [
            title('Before training, the weights are random'),
            S.matrix({ key: 'rw', x: 70, y: 170, data: rnd, cell: 58, cellH: 40, digits: 2, tone: 'purple', heat: true, label: 'one weight matrix (random init)', showShape: '4 × 4' }),
            S.arrow({ key: 'ra', from: 'rw', to: 'pb', tone: 'muted', label: 'forward pass', labelDy: -14 }),
            probBars(flat, -1, 'p(next token | "the cat sat on the")'),
            note('Every token is roughly equally likely — the model is guessing. Its loss on "mat" is −ln(0.125) = ' + f(LOSS0) + ', the worst a model that is not actively wrong can do.', 490)
          ];
        }
      },
      {
        chapter: 'The big picture',
        title: 'Three stages, one after another',
        text: '<p>A modern chat model is trained in <b>three stages</b>, each starting from the weights the previous one produced:</p>' +
          '<ol><li><b><span class="term">Pre-training</span></b> — read a huge pile of text and learn to predict the next token. Out comes a <span class="term">base model</span>.</li>' +
          '<li><b><span class="term">Instruction tuning</span></b> — show it example conversations so it learns to <i>answer</i> rather than just continue.</li>' +
          '<li><b>Preference tuning</b> — use human judgements of "which answer is better" to make it helpful, honest and safe.</li></ol>' +
          '<p>Then, optionally, a fourth step: cheap <b>fine-tuning</b> for your own task with LoRA.</p>' +
          '<div class="note analogy">Pre-training is a child reading the whole library. Instruction tuning is a teacher showing worked examples of how to answer. Preference tuning is feedback on essays: "this one was better, and here is why."</div>',
        scene: function () {
          return pipeline(null, [
            title('How a chat model is made'),
            note('Each arrow hands the same set of weights to the next stage. The architecture never changes — only the numbers in it.', 470)
          ]);
        }
      },
      {
        chapter: 'The big picture',
        title: 'Every stage is gradient descent',
        text: '<p>Underneath, all three stages run the <b>same loop</b> from the foundations lesson <i>Loss &amp; Gradient Descent</i>: make a prediction, measure a loss, compute the <span class="term">gradient</span>, nudge every weight downhill.</p>' +
          '<p>What changes between stages is only <span class="c-orange">the data</span> and <span class="c-orange">the loss</span>:</p>' +
          '<ul><li>Pre-training: raw text, next-token loss on every token.</li>' +
          '<li>Instruction tuning: conversations, next-token loss on the answer only.</li>' +
          '<li>Preference tuning: pairs of answers, a loss that prefers the chosen one.</li></ul>' +
          '<div class="note warn">"Training" and "fine-tuning" are not different algorithms. Fine-tuning is just more training, starting from already-trained weights, usually on less data with a smaller learning rate.</div>',
        scene: function () {
          return pipeline(null, [
            title('Same loop, different data and loss'),
            S.box({ key: 'l1', x: 190, y: 470, anchor: 'center', w: 230, h: 56, text: 'loss: −ln p(next token)\non every token', size: 13.5, tone: 'orange' }),
            S.box({ key: 'l2', x: 500, y: 470, anchor: 'center', w: 230, h: 56, text: 'loss: −ln p(next token)\non the answer only', size: 13.5, tone: 'orange' }),
            S.box({ key: 'l3', x: 810, y: 470, anchor: 'center', w: 230, h: 56, text: 'loss: prefer chosen\nover rejected', size: 13.5, tone: 'orange' })
          ]);
        }
      },

      /* ================= chapter 2: pre-training objective ================= */
      {
        chapter: 'Pre-training',
        title: 'Start from plain text',
        text: '<p>Pre-training data is just text. Here is one tiny piece of it: <span class="c-accent">"the cat sat on the mat"</span>.</p>' +
          '<p>The tokenizer from the Tokenization lesson turns it into ids from our 8-token vocabulary: <code>[1, 2, 3, 4, 1, 5]</code> — 6 tokens.</p>' +
          '<p>Nobody has labelled anything. That is the beauty of pre-training: <b>the text is its own answer key</b>.</p>',
        code: 'ids = tokenizer.encode("the cat sat on the mat")\nprint(ids)   # [1, 2, 3, 4, 1, 5]',
        scene: function () {
          return [
            title('One training sequence: 6 tokens')
          ].concat(sentence(220, { ids: true }), [
            note('Shape: one sequence of length 6. A real training sequence is 4,096–128k tokens long, and a batch holds hundreds of them.', 420)
          ]);
        }
      },
      {
        chapter: 'Pre-training',
        title: 'Shift by one: inputs and targets',
        text: '<p>To make a training example, take the ids twice:</p>' +
          '<ul><li><span class="c-accent">inputs</span> = everything except the last token → <code>[1, 2, 3, 4, 1]</code></li>' +
          '<li><span class="c-green">targets</span> = everything except the first → <code>[2, 3, 4, 1, 5]</code></li></ul>' +
          '<p>Each green token is what should come <i>after</i> the blue token above it. Watch the targets slide in from one position to the right — that shift is the whole trick.</p>' +
          '<p>So one 6-token sequence gives <b>5</b> training examples, not 1: "the"→cat, "the cat"→sat, …, "the cat sat on the"→mat.</p>',
        code: 'inputs  = ids[:-1]   # [1, 2, 3, 4, 1]\ntargets = ids[1:]    # [2, 3, 4, 1, 5]',
        scene: function () {
          var out = [title('Targets are the inputs shifted left by one')];
          out = out.concat(sentence(150, { drop: true }), targets(380));
          for (var i = 0; i < 5; i++) out.push(S.arrow({ key: 'sh' + i, from: 'tok' + i, to: 'tgt' + i, tone: 'muted', dashed: true }));
          out.push(S.text({ key: 'rl1', x: 20, y: 105, text: 'inputs', size: 13, bold: true, tone: 'accent' }));
          out.push(S.text({ key: 'rl2', x: 20, y: 335, text: 'targets', size: 13, bold: true, tone: 'green' }));
          out.push(note('5 inputs (shape 5) and 5 targets (shape 5). Position i is trained to predict target i.', 480));
          return out;
        }
      },
      {
        chapter: 'Pre-training',
        title: 'One forward pass predicts all five',
        text: '<p>All 5 inputs go through the transformer <b>together</b>. Thanks to the causal mask from the Multi-Head &amp; Causal Attention lesson, position 2 can only see "the cat sat", never what comes after — so each position makes an honest guess at its target.</p>' +
          '<p>Below each target is the probability a partly trained model gives it. Feeding the real previous tokens (not the model\'s own guesses) is called <span class="term">teacher forcing</span>.</p>' +
          '<div class="note key">This is why pre-training is so efficient: one pass over a 4,096-token sequence yields 4,095 predictions, all trained at once.</div>',
        scene: function () {
          var out = [title('The causal transformer scores every position in parallel')];
          out = out.concat(sentence(130, { drop: true }), targets(400, { probs: true }));
          out.push(S.box({ key: 'tf', x: 500, y: 265, anchor: 'center', w: 860, h: 60, text: 'transformer  (causal mask: each position sees only its past)', size: 15, bold: true, tone: 'purple' }));
          for (var i = 0; i < 5; i++) {
            out.push(S.arrow({ key: 'in' + i, from: 'tok' + i + '@bottom', to: [TX[i], 235], tone: 'muted' }));
            out.push(S.arrow({ key: 'ot' + i, points: [[TX[i], 295], 'tgt' + i + '@top'], tone: 'green' }));
          }
          out.push(S.text({ key: 'rl1', x: 20, y: 85, text: 'inputs', size: 13, bold: true, tone: 'accent' }));
          out.push(S.text({ key: 'rl2', x: 20, y: 355, text: 'targets', size: 13, bold: true, tone: 'green' }));
          return out;
        }
      },
      {
        chapter: 'Pre-training',
        title: 'Zoom in on the last position',
        text: '<p>Take the final position, whose context is the whole running sentence <span class="c-accent">"the cat sat on the"</span>. Its output is a vector of 8 <b>logits</b> — one raw score per vocabulary token (shape <code>1 × 8</code>), exactly as in the Generation &amp; Sampling lesson.</p>' +
          '<p>Softmax turns them into probabilities. This model gives the correct target <span class="c-green">"mat"</span> <b>' + f(PMAT, 4) + '</b>, with "dog" second at ' + f(P[6], 4) + '.</p>' +
          '<p>Good, but not perfect: more than half the probability is still on the wrong tokens.</p>',
        scene: function () {
          return [title('Last position: logits → probabilities')].concat(ctxRow(), [
            S.vector(VEC_LOGITS),
            S.arrow({ key: 'sm', from: 'zv@right', to: 'pb@left', tone: 'orange', label: 'softmax', labelDy: -14 }),
            probBars(P)
          ]);
        }
      },
      {
        chapter: 'Pre-training',
        title: 'The loss: −ln p(correct token)',
        text: '<p>The pre-training loss is <span class="term">cross-entropy</span>: take the probability given to the correct token and compute its negative log.</p>' +
          '<div class="formula">loss = −ln p(mat) = −ln ' + f(PMAT, 4) + ' = ' + f(LOSS, 4) + '</div>' +
          '<p>Look at the curve: at p = 1 the loss is 0; as p falls the loss rises steeply. Our untrained model (p = 0.125) scored <span class="c-red">' + f(LOSS0) + '</span>; the trained one scores <span class="c-green">' + f(LOSS) + '</span>.</p>' +
          '<p>Why the log? It punishes <i>confident mistakes</i> hardest: giving the right answer 1% costs 4.6, giving it 50% costs only 0.69.</p>',
        deeper: '<p>Only the probability of the correct token appears in the loss — but because softmax probabilities must sum to 1, raising p(mat) automatically lowers every other token. Averaged over trillions of tokens, minimising this loss is the same as making the model\'s distribution match the distribution of real text.</p>',
        scene: function () {
          return [title('Cross-entropy loss for one prediction')].concat(ctxRow(), [
            S.html({ key: 'nll', x: 40, y: 170, w: 460, h: 270, html: nllSvg(true) }),
            probBars(P),
            S.box({ key: 'lossbox', x: 270, y: 500, anchor: 'center', w: 420, h: 50, text: 'loss = −ln ' + f(PMAT, 4) + ' = ' + f(LOSS, 4), mono: true, bold: true, size: 16, tone: 'orange' })
          ]);
        }
      },
      {
        chapter: 'Pre-training',
        title: 'The gradient points at the fix',
        text: '<p>For softmax + cross-entropy the gradient with respect to the logits is beautifully simple:</p>' +
          '<div class="formula">∂loss / ∂z = p − y</div>' +
          '<p>where <code>y</code> is the one-hot target (1 at "mat", 0 elsewhere). So every wrong token gets a <b>positive</b> gradient equal to its probability (push it down), and "mat" gets <span class="c-orange">' + f(GRAD[TARGET], 4) + '</span> (push it up).</p>' +
          '<p>"dog" was the biggest wrong guess, so it gets the biggest push down: +' + f(GRAD[6], 4) + '.</p>' +
          '<p>Backpropagation (the foundations lesson of that name) carries this 1 × 8 vector back through every layer to tell each weight how to move.</p>',
        scene: function () {
          return [title('Gradient on the logits: p − y')].concat(ctxRow(), [
            S.vector({ key: 'zv', x: 40, y: 250, values: GRAD, labels: VOCAB, cell: 50, cellH: 40, digits: 3, tone: 'accent', label: 'p − y  (gradient on the logits)', showShape: '1 × 8', hl: { cells: [[0, TARGET]], tone: 'orange' } }),
            S.arrow({ key: 'sm', from: 'zv@right', to: 'pb@left', tone: 'orange', label: 'from', labelDy: -14 }),
            probBars(P),
            S.text({ key: 'n', x: 260, y: 390, anchor: 'top', w: 440, cls: 'wrap center neutraltext', size: 14, text: 'Negative = raise this logit. Positive = lower it. The gradient entries sum to 0, just as the probabilities sum to 1.' })
          ]);
        }
      },
      {
        chapter: 'Pre-training',
        title: 'Take some steps (try it)',
        text: '<p>Drag the slider to apply gradient-descent steps with <span class="term">learning rate</span> 0.5: <code>z ← z − 0.5 · (p − y)</code>.</p>' +
          '<p>After one step p(mat) rises from ' + f(PMAT) + ' to ' + f(P1[TARGET]) + '. Keep going and "mat" swallows the distribution while the loss heads toward 0.</p>' +
          '<div class="note warn">Here we nudge the 8 logits directly so you can watch it. A real model cannot do that — the logits are outputs. It nudges billions of <i>weights</i> so that the logits move this way, and it must do so for every sentence at once. That is why it never reaches loss 0: "the cat sat on the" is also followed by "floor", "sofa", "dog"… in the real corpus.</div>',
        scene: function (S2, ctx) {
          var k = ctx.state.k == null ? 0 : ctx.state.k;
          var z = afterSteps(k), p = softmax(z), l = -Math.log(p[TARGET]);
          return [title('Gradient descent on one prediction')].concat(ctxRow(), [
            S.vector({ key: 'zv', x: 40, y: 250, values: z, labels: VOCAB, cell: 50, cellH: 40, digits: 2, tone: 'accent', label: 'logits after ' + k + ' step' + (k === 1 ? '' : 's'), showShape: '1 × 8' }),
            S.arrow({ key: 'sm', from: 'zv@right', to: 'pb@left', tone: 'orange', label: 'softmax', labelDy: -14 }),
            S.html({
              key: 'ui', x: 40, y: 370, w: 440, h: 70,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">gradient steps: <span id="kv">0</span></div>' +
                '<input id="ks" type="range" min="0" max="30" step="1" value="0" style="width:100%">'
            }),
            S.box({ key: 'lossbox', x: 260, y: 500, anchor: 'center', w: 440, h: 50, text: 'p(mat) = ' + f(p[TARGET]) + '   loss = ' + f(l), mono: true, bold: true, size: 16, tone: 'orange' }),
            probBars(p)
          ]);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var sl = el.querySelector('#ks'), out = el.querySelector('#kv');
          if (!sl) return;
          var k = ctx.state.k == null ? 0 : ctx.state.k;
          sl.value = String(k); out.textContent = String(k);
          function onInput() { ctx.state.k = parseInt(sl.value, 10); out.textContent = sl.value; ctx.refresh(); }
          sl.addEventListener('input', onInput);
          return function () { sl.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'Pre-training',
        title: 'Average over every position',
        text: '<p>The sequence produced 5 predictions, so it has 5 losses. Each bar is <code>−ln p(target)</code> for one position:</p>' +
          '<p>' + POS_P.map(function (p, i) { return VOCAB[SENT[i + 1]] + ': −ln ' + f(p, i === 4 ? 4 : 2) + ' = ' + f(POS_L[i], 3); }).join('<br>') + '</p>' +
          '<p>Their mean, <b>' + f(MEAN_L, 3) + '</b>, is the loss for this sequence. A <span class="term">batch</span> averages over every position of every sequence in it, then takes <b>one</b> gradient step.</p>' +
          '<p>The first prediction ("the" → cat) is the hardest: with one word of context, almost anything could come next. Late positions have more context, so they get easier.</p>',
        scene: function () {
          var out = [title('Sequence loss = mean of the per-position losses')];
          out = out.concat(sentence(110, { drop: true, size: 15 }));
          out.push(S.bars({ key: 'lb', x: 120, y: 190, w: 760, h: 230, values: POS_L, labels: POS_P.map(function (p, i) { return '→ ' + VOCAB[SENT[i + 1]]; }), max: 1.8, digits: 3, tone: 'orange', label: 'loss at each position' }));
          out.push(S.box({ key: 'lossbox', x: 500, y: 530, anchor: 'center', w: 460, h: 48, text: 'mean loss = ' + f(MEAN_L, 3), mono: true, bold: true, size: 16, tone: 'orange' }));
          return out;
        }
      },
      {
        chapter: 'Pre-training',
        title: 'The whole loop in PyTorch',
        text: '<p>Here is everything from this chapter as real code. <code>logits</code> has shape <code>(batch, seq, vocab)</code>; it is flattened so that each position counts as one classification problem.</p>' +
          '<p>Line 6 is the shift-by-one. Line 7 is one forward pass over every position. Line 8 is the averaged cross-entropy. Lines 9–11 are backprop and one gradient step.</p>' +
          '<p>Pre-training is this loop, run a few hundred thousand to a few million times on different batches.</p>',
        scene: function () {
          return [
            title('The pre-training step'),
            S.code({
              key: 'cd', x: 500, y: 90, anchor: 'top', w: 760, h: 270, title: 'pretrain.py', lang: 'py', hl: [6, 7, 8],
              code: 'import torch.nn.functional as F\n\nopt = torch.optim.AdamW(model.parameters(), lr=3e-4)\n\nfor ids in loader:                      # ids: (batch, seq + 1)\n    inputs, targets = ids[:, :-1], ids[:, 1:]\n    logits = model(inputs)              # (batch, seq, vocab)\n    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())\n    opt.zero_grad()\n    loss.backward()                     # gradients for every weight\n    opt.step()                          # one small step downhill'
            }),
            note('AdamW is the optimizer almost every LLM uses: gradient descent plus per-weight adaptive step sizes.', 470)
          ];
        }
      },

      /* ================= chapter 3: scale ================= */
      {
        chapter: 'Scale',
        title: 'Where the text comes from',
        text: '<p>The <span class="term">corpus</span> is assembled from web pages, books, code, scientific papers and more. Most of the work is <b>cleaning</b>: removing duplicates, spam, boilerplate and low-quality pages, and filtering out personal data.</p>' +
          '<p>The cleaned text is tokenized into one enormous stream of ids, cut into fixed-length sequences, and shuffled into batches.</p>' +
          '<div class="note scale">GPT-3 (2020) trained on about 300 billion tokens. Llama 2 used 2 trillion; Llama 3 used over 15 trillion. Data quality matters as much as quantity — a well-filtered smaller corpus can beat a larger noisy one.</div>',
        scene: function () {
          return [
            title('Building the pre-training corpus'),
            S.doc({ key: 'd1', x: 60, y: 110, w: 110, h: 100, icon: '🌐', title: 'web pages', lines: 4, tone: 'neutral' }),
            S.doc({ key: 'd2', x: 60, y: 240, w: 110, h: 100, icon: '📚', title: 'books', lines: 4, tone: 'neutral' }),
            S.doc({ key: 'd3', x: 60, y: 370, w: 110, h: 100, icon: '{ }', title: 'code', lines: 4, tone: 'neutral' }),
            S.box({ key: 'flt', x: 400, y: 290, anchor: 'center', w: 200, h: 120, text: 'filter\nde-duplicate\nremove PII', size: 15, tone: 'muted', label: 'cleaning' }),
            S.arrow({ key: 'c1', from: 'd1@right', to: 'flt@left', tone: 'muted', flow: true }),
            S.arrow({ key: 'c2', from: 'd2@right', to: 'flt@left', tone: 'muted', flow: true }),
            S.arrow({ key: 'c3', from: 'd3@right', to: 'flt@left', tone: 'muted', flow: true }),
            S.box({ key: 'tks', x: 760, y: 290, anchor: 'center', w: 300, h: 70, text: '1 2 3 4 1 5 0 6 7 …', mono: true, size: 17, tone: 'accent', label: 'one long stream of token ids', sub: 'trillions of tokens' }),
            S.arrow({ key: 'c4', from: 'flt@right', to: 'tks@left', tone: 'accent', flow: true, label: 'tokenize' }),
            note('Our running sentence is one drop in this ocean: the model sees each token roughly once.', 520)
          ];
        }
      },
      {
        chapter: 'Scale',
        title: 'The loss curve',
        text: '<p>Track the average loss as training goes on and you get a curve like this: a steep drop early (learning grammar, common words), then a long, slow decline (facts, reasoning, rare patterns).</p>' +
          '<p>The curve is remarkably smooth and predictable. Researchers fit <span class="term">scaling law</span>s to small runs and use them to forecast how a model 100× bigger will do before spending the money.</p>' +
          '<p>It never reaches 0: the dashed red line is the <b>irreducible</b> uncertainty of text itself. After "the cat sat on the", several words really are plausible.</p>' +
          '<div class="note">The curve shown is illustrative, not from a specific model.</div>',
        scene: function () {
          return [
            title('Loss falls smoothly as the model sees more tokens'),
            S.html({ key: 'curve', x: 500, y: 100, anchor: 'top', w: 580, h: 340, html: curveSvg() }),
            note('Scaling laws say loss is a smooth function of parameters N and tokens D — so bigger models trained on more data are reliably better.', 480)
          ];
        }
      },
      {
        chapter: 'Scale',
        title: 'How much compute: 6 · N · D',
        text: '<p>A handy rule: training costs about <b>6 <span class="term">FLOP</span>s per parameter per token</b> — 2 for the forward pass, 4 for the backward pass.</p>' +
          '<div class="formula">compute ≈ 6 · N · D</div>' +
          '<p>For a 7-billion-parameter model on 2 trillion tokens: 6 × 7×10⁹ × 2×10¹² = <b>' + sci(FLOPS) + ' FLOPs</b>.</p>' +
          '<p>A modern GPU does about 10¹⁵ FLOP/s at peak, but only ~40% of that in practice. That gives ' + Math.round(GPU_HOURS).toLocaleString('en-US') + ' GPU-hours — about <b>' + f(DAYS_1024, 1) + ' days on 1,024 GPUs</b>.</p>' +
          '<div class="note scale">Frontier models use 10–100× more: tens of thousands of GPUs running for months. A rule of thumb from the "Chinchilla" paper: train on about 20 tokens per parameter for the best loss per FLOP; many modern models go far beyond that to make a smaller model that is cheaper to run.</div>',
        scene: function () {
          return [
            title('Back-of-envelope training cost'),
            S.box({ key: 'cN', x: 170, y: 190, anchor: 'center', w: 220, h: 70, text: 'N = 7 × 10⁹', mono: true, bold: true, size: 17, tone: 'purple', label: 'parameters' }),
            S.box({ key: 'cD', x: 500, y: 190, anchor: 'center', w: 220, h: 70, text: 'D = 2 × 10¹²', mono: true, bold: true, size: 17, tone: 'accent', label: 'training tokens' }),
            S.box({ key: 'c6', x: 830, y: 190, anchor: 'center', w: 220, h: 70, text: '× 6', mono: true, bold: true, size: 17, tone: 'muted', label: 'FLOPs per param per token' }),
            S.box({ key: 'cF', x: 500, y: 340, anchor: 'center', w: 420, h: 70, text: 'total ≈ ' + sci(FLOPS) + ' FLOPs', mono: true, bold: true, size: 18, tone: 'orange' }),
            S.arrow({ key: 'cA1', from: 'cN@bottom', to: 'cF@top', tone: 'muted' }),
            S.arrow({ key: 'cA2', from: 'cD@bottom', to: 'cF@top', tone: 'muted' }),
            S.arrow({ key: 'cA3', from: 'c6@bottom', to: 'cF@top', tone: 'muted' }),
            S.box({ key: 'cG', x: 500, y: 490, anchor: 'center', w: 560, h: 64, text: Math.round(GPU_HOURS).toLocaleString('en-US') + ' GPU-hours  ≈  ' + f(DAYS_1024, 1) + ' days on 1,024 GPUs', mono: true, bold: true, size: 16, tone: 'green', sub: 'at 4 × 10¹⁴ useful FLOP/s per GPU (40% of 10¹⁵ peak)' }),
            S.arrow({ key: 'cA4', from: 'cF@bottom', to: 'cG@top', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'Scale',
        title: 'What a base model does',
        text: '<p>After pre-training you have a <span class="term">base model</span>. It has absorbed grammar, facts and a lot of reasoning patterns — but its only skill is <b>continuing text</b>.</p>' +
          '<p>Ask it a question and it often continues as if it were reading a list of quiz questions on a web page, because that is what usually follows a question in its training data.</p>' +
          '<p>It knows the answer is Paris. It just was never taught that a question is a request <i>to it</i>. Fixing that is the job of stage 2.</p>',
        scene: function () {
          return [
            title('A base model continues, it does not answer'),
            S.box({ key: 'q', x: 500, y: 140, anchor: 'center', w: 460, h: 56, text: 'What is the capital of France?', size: 17, tone: 'accent', label: 'prompt' }),
            S.box({ key: 'bm', x: 500, y: 260, anchor: 'center', w: 220, h: 60, text: 'base model', bold: true, size: 16, tone: 'purple' }),
            S.box({ key: 'ans', x: 500, y: 410, anchor: 'center', w: 620, h: 90, text: 'What is the capital of Germany?\nWhat is the capital of Italy?\nWhat is the largest city in Spain? …', size: 15, tone: 'red', label: 'a typical continuation' }),
            S.arrow({ key: 'qa1', from: 'q@bottom', to: 'bm@top', tone: 'muted' }),
            S.arrow({ key: 'qa2', from: 'bm@bottom', to: 'ans@top', tone: 'muted' }),
            note('Plausible text — the kind that follows a question on a quiz page — but not what the user wanted.', 510)
          ];
        }
      },

      /* ================= chapter 4: instruction tuning ================= */
      {
        chapter: 'Instruction tuning',
        title: 'A dataset of good conversations',
        text: '<p><span class="term">Instruction tuning</span> (also called supervised fine-tuning, SFT) continues training the base model on example conversations: a prompt and a high-quality response written or checked by people.</p>' +
          '<p>The examples cover many kinds of request — questions, summaries, code, polite refusals of harmful requests — so the model learns the general pattern "when asked, answer helpfully" rather than memorising answers.</p>' +
          '<div class="note scale">Typical SFT sets hold 10 thousand to a few million conversations — tiny next to pre-training, and costing well under 1% of its compute. Quality matters far more than quantity here.</div>',
        scene: function () {
          return [
            title('SFT data: prompt → ideal response'),
            S.box({ key: 'e1p', x: 270, y: 150, anchor: 'center', w: 400, h: 54, text: 'What is the capital of France?', size: 15, tone: 'accent', label: 'prompt' }),
            S.box({ key: 'e1r', x: 730, y: 150, anchor: 'center', w: 400, h: 54, text: 'Paris.', size: 15, tone: 'green', label: 'response' }),
            S.box({ key: 'e2p', x: 270, y: 270, anchor: 'center', w: 400, h: 54, text: 'Summarise this email in one line: …', size: 15, tone: 'accent' }),
            S.box({ key: 'e2r', x: 730, y: 270, anchor: 'center', w: 400, h: 54, text: 'Alex moved the meeting to Friday.', size: 15, tone: 'green' }),
            S.box({ key: 'e3p', x: 270, y: 370, anchor: 'center', w: 400, h: 54, text: 'Write Python to reverse a list.', size: 15, tone: 'accent' }),
            S.box({ key: 'e3r', x: 730, y: 370, anchor: 'center', w: 400, h: 54, text: 'xs[::-1]', mono: true, size: 15, tone: 'green' }),
            S.arrow({ key: 'ea1', from: 'e1p@right', to: 'e1r@left', tone: 'muted' }),
            S.arrow({ key: 'ea2', from: 'e2p@right', to: 'e2r@left', tone: 'muted' }),
            S.arrow({ key: 'ea3', from: 'e3p@right', to: 'e3r@left', tone: 'muted' }),
            note('…thousands more like these, covering every kind of request the assistant should handle.', 470)
          ];
        }
      },
      {
        chapter: 'Instruction tuning',
        title: 'The chat template',
        text: '<p>A conversation has to become one token sequence, because the model only reads sequences. The <span class="term">chat template</span> glues the turns together with special tokens:</p>' +
          '<p><code style="font-variant-ligatures:none">&lt;|user|&gt;</code> marks the user\'s turn, <code style="font-variant-ligatures:none">&lt;|assistant|&gt;</code> marks where the model should start answering, and <code style="font-variant-ligatures:none">&lt;|end|&gt;</code> marks the end of the answer.</p>' +
          '<p>These special tokens are new vocabulary entries. After SFT, the model has learned: <i>after &lt;|assistant|&gt; comes an answer, and after the answer comes &lt;|end|&gt;</i> — which is how generation knows when to stop.</p>',
        code: 'msgs = [\n  {"role": "user", "content": "Capital of France?"},\n  {"role": "assistant", "content": "Paris."}]\ntext = tok.apply_chat_template(msgs,\n                               tokenize=False)',
        scene: function () {
          return [title('One conversation → one token sequence')].concat(chatRow(false), [
            S.region({ key: 'rgU', x: 125, y: 165, w: 520, h: 110, title: 'user turn', tone: 'accent' }),
            S.region({ key: 'rgA', x: 665, y: 165, w: 250, h: 110, title: 'assistant turn', tone: 'green' }),
            note('Every model family uses its own exact tokens. Using the wrong template at inference is a classic bug: the model sees a format it was never trained on.', 400)
          ]);
        }
      },
      {
        chapter: 'Instruction tuning',
        title: 'Only the answer is graded',
        text: '<p>The loss is the same next-token cross-entropy as pre-training — with one change: a <span class="term">loss mask</span>.</p>' +
          '<p>The <span class="c-red">prompt tokens</span> are masked out: their losses are ignored. Only the <span class="c-green">response tokens</span> ("Paris", ".", &lt;|end|&gt;) count.</p>' +
          '<p>Why? We do not want the model to learn to write <i>user</i> questions — it will never have to. Every bit of gradient should go into writing good answers.</p>' +
          '<div class="note warn">The prompt still goes through the model — the answer tokens need it as context. Masking removes the prompt from the <i>loss</i>, not from the input.</div>',
        scene: function () {
          return [title('Loss mask: prompt ignored, response trained')].concat(chatRow(true), [
            S.region({ key: 'rgU', x: 125, y: 165, w: 520, h: 110, title: 'user turn — masked', tone: 'red' }),
            S.region({ key: 'rgA', x: 665, y: 165, w: 250, h: 110, title: 'assistant turn — trained', tone: 'green' }),
            S.box({ key: 'mfm', x: 500, y: 400, anchor: 'center', w: 600, h: 56, text: 'loss = mean of −ln p(token) over the 3 green tokens only', size: 15, tone: 'orange' })
          ]);
        }
      },
      {
        chapter: 'Instruction tuning',
        title: 'In code: labels of −100',
        text: '<p>In PyTorch the mask is usually done by setting the target to <code>-100</code> at masked positions. <code>F.cross_entropy</code> skips any target equal to <code>ignore_index=-100</code>.</p>' +
          '<p>Everything else — the model, the optimizer, the loop — is the pre-training code from chapter 2, unchanged. The learning rate is usually 10× smaller so the model keeps what it learned.</p>',
        scene: function () {
          return [
            title('SFT is the pre-training loop plus a mask'),
            S.code({
              key: 'cd', x: 500, y: 90, anchor: 'top', w: 760, h: 300, title: 'sft.py', lang: 'py', hl: [3, 4],
              code: 'inputs, targets = ids[:, :-1], ids[:, 1:].clone()\n\n# targets inside the prompt are masked out\ntargets[is_prompt[:, 1:]] = -100\n\nlogits = model(inputs)\nloss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),\n                       ignore_index=-100)\nloss.backward(); opt.step(); opt.zero_grad()'
            }),
            note('Libraries such as Hugging Face TRL\'s SFTTrainer build this mask from the chat template for you.', 450)
          ];
        }
      },
      {
        chapter: 'Instruction tuning',
        title: 'After SFT: it answers',
        text: '<p>Same prompt, now through the instruction-tuned model: it answers <span class="c-green">"The capital of France is Paris."</span> and stops at <code style="font-variant-ligatures:none">&lt;|end|&gt;</code>.</p>' +
          '<p>But SFT has a ceiling. It can only imitate the examples it was shown, and for most prompts there are many acceptable answers — some clearer, kinder or more accurate than others. Writing the perfect answer for every prompt is expensive; <b>judging</b> which of two answers is better is much cheaper.</p>' +
          '<p>That observation is the basis of stage 3.</p>',
        scene: function () {
          return [
            title('The instruct model follows the request'),
            S.box({ key: 'q', x: 500, y: 140, anchor: 'center', w: 460, h: 56, text: 'What is the capital of France?', size: 17, tone: 'accent', label: 'prompt' }),
            S.box({ key: 'bm', x: 500, y: 260, anchor: 'center', w: 220, h: 60, text: 'instruct model', bold: true, size: 16, tone: 'purple' }),
            S.box({ key: 'ans', x: 500, y: 410, anchor: 'center', w: 620, h: 90, text: 'The capital of France is Paris.', size: 17, tone: 'green', label: 'response' }),
            S.arrow({ key: 'qa1', from: 'q@bottom', to: 'bm@top', tone: 'muted' }),
            S.arrow({ key: 'qa2', from: 'bm@bottom', to: 'ans@top', tone: 'muted' }),
            note('Same weights as the base model, a little further trained. Nothing about the architecture changed.', 510)
          ];
        }
      },

      /* ================= chapter 5: preference tuning ================= */
      {
        chapter: 'Preference tuning',
        title: 'People compare two answers',
        text: '<p>Take a prompt, sample <b>two</b> responses from the current model, and ask a person which one is better. The result is a <span class="term">preference pair</span>: a <span class="c-green">chosen</span> and a <span class="c-red">rejected</span> response.</p>' +
          '<p>Here, response A is accurate and adds a helpful detail; B is wrong. The labeller picks A.</p>' +
          '<p>Collect tens or hundreds of thousands of these. This is the "human feedback" in <span class="term">RLHF</span>.</p>',
        scene: function () {
          return [
            title('A preference pair'),
            S.box({ key: 'pp', x: 500, y: 120, anchor: 'center', w: 560, h: 50, text: 'Why is the sky blue?', size: 17, tone: 'accent', label: 'prompt' }),
            S.box({ key: 'rA', x: 265, y: 290, anchor: 'center', w: 400, h: 120, text: 'Air molecules scatter short\n(blue) wavelengths of sunlight\nmuch more than long (red) ones.', size: 15, tone: 'green', label: 'response A — chosen ✓' }),
            S.box({ key: 'rB', x: 735, y: 290, anchor: 'center', w: 400, h: 120, text: 'Because it reflects the\ncolour of the ocean.', size: 15, tone: 'red', label: 'response B — rejected' }),
            S.arrow({ key: 'pa', from: 'pp@bottom', to: 'rA@top', tone: 'muted' }),
            S.arrow({ key: 'pb2', from: 'pp@bottom', to: 'rB@top', tone: 'muted' }),
            note('The labeller does not write anything — they only choose. Fast, cheap, and it captures taste that is hard to write down.', 470)
          ];
        }
      },
      {
        chapter: 'Preference tuning',
        title: 'A reward model scores answers',
        text: '<p>Humans cannot label every response the model will ever produce, so we train a model to imitate their judgement: the <span class="term">reward model</span>.</p>' +
          '<p>It is usually a copy of the LLM with the vocabulary head (8 logits in our toy) replaced by a <b>single output</b>: one number, the reward. Prompt + response in, score out.</p>' +
          '<p>On our pair it gives <span class="c-green">r(A) = ' + f(RA, 1) + '</span> and <span class="c-red">r(B) = ' + f(RB, 1) + '</span>. Only the <i>difference</i> matters, as the next step shows.</p>',
        scene: function () {
          return [
            title('Reward model: response → one number'),
            S.box({ key: 'rA', x: 160, y: 200, anchor: 'center', w: 250, h: 80, text: 'Air molecules scatter\nshort wavelengths…', size: 14, tone: 'green', label: 'A (chosen)' }),
            S.box({ key: 'rB', x: 160, y: 390, anchor: 'center', w: 250, h: 80, text: 'Because it reflects\nthe ocean.', size: 14, tone: 'red', label: 'B (rejected)' }),
            S.box({ key: 'rm', x: 500, y: 295, anchor: 'center', w: 220, h: 110, text: 'reward model\n(LLM + 1-number head)', size: 15, bold: true, tone: 'purple' }),
            S.token({ key: 'sA', x: 820, y: 200, anchor: 'center', text: 'r(A) = ' + f(RA, 1), size: 18, tone: 'green' }),
            S.token({ key: 'sB', x: 820, y: 390, anchor: 'center', text: 'r(B) = ' + f(RB, 1), size: 18, tone: 'red' }),
            S.arrow({ key: 'ra1', from: 'rA@right', to: 'rm@left', tone: 'muted' }),
            S.arrow({ key: 'ra2', from: 'rB@right', to: 'rm@left', tone: 'muted' }),
            S.arrow({ key: 'ra3', from: 'rm@right', to: 'sA@left', tone: 'muted' }),
            S.arrow({ key: 'ra4', from: 'rm@right', to: 'sB@left', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'Preference tuning',
        title: 'Training the reward model',
        text: '<p>The reward model is trained with the <span class="term">Bradley-Terry</span> model of comparisons: the probability that A beats B is the sigmoid of the score difference.</p>' +
          '<div class="formula">P(A ≻ B) = σ(r(A) − r(B)) = σ(' + f(RA - RB, 1) + ') = ' + f(PAB, 4) + '</div>' +
          '<p>The loss is cross-entropy again — on the human\'s choice: <code>−ln ' + f(PAB, 4) + ' = ' + f(RM_LOSS, 4) + '</code>. Gradient descent widens the gap between chosen and rejected scores, so the loss shrinks.</p>' +
          '<p>Why a difference? Humans are good at "which is better" but inconsistent at absolute scores. Comparing pairs sidesteps that.</p>',
        code: 'r_a = reward_model(prompt, chosen)    # 1.2\nr_b = reward_model(prompt, rejected)  # -0.3\nloss = -F.logsigmoid(r_a - r_b)       # 0.2014',
        scene: function () {
          return [
            title('Bradley-Terry: σ(r_A − r_B)'),
            S.token({ key: 'sA', x: 200, y: 160, anchor: 'center', text: 'r(A) = ' + f(RA, 1), size: 18, tone: 'green' }),
            S.token({ key: 'sB', x: 200, y: 260, anchor: 'center', text: 'r(B) = ' + f(RB, 1), size: 18, tone: 'red' }),
            S.box({ key: 'df', x: 500, y: 210, anchor: 'center', w: 220, h: 60, text: 'r(A) − r(B) = ' + f(RA - RB, 1), mono: true, size: 16, bold: true, tone: 'orange' }),
            S.arrow({ key: 'bt1', from: 'sA@right', to: 'df@left', tone: 'muted' }),
            S.arrow({ key: 'bt2', from: 'sB@right', to: 'df@left', tone: 'muted' }),
            S.box({ key: 'pr', x: 820, y: 210, anchor: 'center', w: 220, h: 60, text: 'σ(' + f(RA - RB, 1) + ') = ' + f(PAB, 4), mono: true, size: 16, bold: true, tone: 'green', label: 'P(A preferred)' }),
            S.arrow({ key: 'bt3', from: 'df@right', to: 'pr@left', tone: 'muted', label: 'sigmoid' }),
            S.box({ key: 'lossbox', x: 500, y: 380, anchor: 'center', w: 460, h: 56, text: 'loss = −ln ' + f(PAB, 4) + ' = ' + f(RM_LOSS, 4), mono: true, size: 17, bold: true, tone: 'orange' }),
            S.arrow({ key: 'bt4', from: 'pr@bottom', to: 'lossbox@right', tone: 'muted' }),
            note('If the scores were equal, P = 0.5 and loss = 0.693. If B scored higher, P < 0.5 and the loss would be large.', 480)
          ];
        }
      },
      {
        chapter: 'Preference tuning',
        title: 'RL: chase the reward, stay close',
        text: '<p>Now the reward model becomes the teacher. In a loop:</p>' +
          '<ol><li>the LLM — called the <span class="term">policy</span> — writes a response to a prompt;</li>' +
          '<li>the reward model scores it;</li>' +
          '<li>an RL algorithm, classically <span class="term">PPO</span>, nudges the policy to make high-reward responses more likely.</li></ol>' +
          '<p>One catch: the reward model has blind spots. Push too hard and the policy finds weird outputs that score highly but are not good — <span class="term">reward hacking</span> (e.g. ever-longer answers, flattery). So the objective subtracts a <span class="term">KL penalty</span> for drifting away from the frozen SFT model:</p>' +
          '<div class="formula">maximise  r(response) − β · KL(policy ‖ SFT model)</div>',
        scene: function () {
          return [
            title('The RLHF loop'),
            S.box({ key: 'pol', x: 220, y: 200, anchor: 'center', w: 220, h: 70, text: 'policy\n(the LLM being trained)', size: 15, bold: true, tone: 'purple' }),
            S.box({ key: 'smp', x: 560, y: 200, anchor: 'center', w: 220, h: 70, text: 'sampled response', size: 15, tone: 'green' }),
            S.box({ key: 'rm', x: 840, y: 330, anchor: 'center', w: 220, h: 70, text: 'reward model\n(frozen)', size: 15, bold: true, tone: 'purple' }),
            S.box({ key: 'obj', x: 560, y: 460, anchor: 'center', w: 300, h: 70, text: 'r − β · KL', mono: true, size: 18, bold: true, tone: 'orange', sub: 'PPO update' }),
            S.box({ key: 'ref', x: 220, y: 460, anchor: 'center', w: 220, h: 70, text: 'reference model\n(frozen SFT copy)', size: 15, tone: 'muted' }),
            S.arrow({ key: 'lp1', from: 'pol@right', to: 'smp@left', tone: 'muted', label: 'generate' }),
            S.arrow({ key: 'lp2', from: 'smp@right', to: 'rm@top', tone: 'muted' }),
            S.arrow({ key: 'lp3', from: 'rm@bottom', to: 'obj@right', tone: 'muted', label: 'reward r', labelDy: 14 }),
            S.arrow({ key: 'lp4', from: 'ref@right', to: 'obj@left', tone: 'muted', label: 'KL', labelDy: -14 }),
            S.arrow({ key: 'lp5', from: 'obj@top', to: 'pol@bottom', tone: 'orange', flow: true, label: 'update weights' })
          ];
        }
      },
      {
        chapter: 'Preference tuning',
        title: 'DPO: skip the reward model',
        text: '<p>The RL loop works but is fiddly: four models in memory (policy, reference, reward, and PPO\'s value model) and many hyper-parameters.</p>' +
          '<p><span class="term">DPO</span> (Direct Preference Optimization, 2023) showed you can get the same effect with a simple loss on the preference pairs directly. It treats how much more the policy likes each response than the reference model does as an implicit reward:</p>' +
          '<div class="formula">loss = −ln σ( β · [ Δ(chosen) − Δ(rejected) ] ),   Δ(y) = ln π(y) − ln π_ref(y)</div>' +
          '<p>It is the Bradley-Terry loss from two steps ago, with the policy itself playing the reward model. No sampling, no RL — just another supervised loop.</p>' +
          '<div class="note scale">Production pipelines mix these: SFT, then several rounds of preference tuning (DPO or PPO-style RL), often with AI-generated feedback as well as human feedback, plus RL on tasks with checkable answers such as maths and code.</div>',
        scene: function () {
          return [
            title('DPO: preferences straight into the policy'),
            S.box({ key: 'rA', x: 170, y: 200, anchor: 'center', w: 240, h: 64, text: 'chosen (A)', size: 15, tone: 'green' }),
            S.box({ key: 'rB', x: 170, y: 340, anchor: 'center', w: 240, h: 64, text: 'rejected (B)', size: 15, tone: 'red' }),
            S.box({ key: 'pol', x: 520, y: 200, anchor: 'center', w: 240, h: 64, text: 'policy  π', size: 16, bold: true, tone: 'purple' }),
            S.box({ key: 'ref', x: 520, y: 340, anchor: 'center', w: 240, h: 64, text: 'reference  π_ref (frozen)', size: 15, tone: 'muted' }),
            S.box({ key: 'obj', x: 850, y: 270, anchor: 'center', w: 200, h: 80, text: 'DPO loss', size: 17, bold: true, tone: 'orange', sub: 'one gradient step' }),
            S.arrow({ key: 'dp1', from: 'rA@right', to: 'pol@left', tone: 'muted' }),
            S.arrow({ key: 'dp2', from: 'rB@right', to: 'ref@left', tone: 'muted' }),
            S.arrow({ key: 'dp3', from: 'pol@right', to: 'obj@left', tone: 'muted', label: 'ln π' }),
            S.arrow({ key: 'dp4', from: 'ref@right', to: 'obj@left', tone: 'muted', label: 'ln π_ref', labelDy: 14 }),
            note('Both A and B go through both models; the arrows are simplified. The loss rises when the policy favours B over A more than the reference does.', 460)
          ];
        }
      },

      /* ================= chapter 6: LoRA ================= */
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'Full fine-tuning is heavy',
        text: '<p>Say you want to specialise a model on your company\'s support tickets. <span class="term">Full fine-tuning</span> updates every weight — and training needs much more memory than running the model.</p>' +
          '<p>Per parameter, mixed-precision training with Adam typically keeps: the weight (2 bytes), its gradient (2), a 32-bit master copy (4) and two <span class="term">optimizer state</span> values (4 + 4) — about <b>16 bytes</b>.</p>' +
          '<p>For a 7B model that is 7 × 10⁹ × 16 ≈ <b>112 GB</b>, before counting activations — more than any single consumer GPU. And every fine-tuned copy is another 14 GB file to store.</p>',
        scene: function () {
          var items = [['weights', 2], ['gradients', 2], ['fp32 master copy', 4], ['Adam state ×2', 8]];
          return [
            title('Memory for full fine-tuning of a 7B model'),
            S.bars({ key: 'mem', x: 120, y: 130, w: 520, h: 280, values: items.map(function (it) { return it[1] * 7; }), labels: items.map(function (it) { return it[0]; }), max: 60, digits: 0, tone: 'purple', label: 'GB per component (7B params)' }),
            S.box({ key: 'memT', x: 820, y: 270, anchor: 'center', w: 240, h: 90, text: '≈ 112 GB', mono: true, bold: true, size: 26, tone: 'red', label: 'total', sub: 'vs 14 GB just to run it' }),
            note('LoRA attacks this by training only a tiny number of new weights and freezing the rest.', 500)
          ];
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'Freeze W, learn a small ΔW',
        text: '<p><span class="term">LoRA</span> (Low-Rank Adaptation) keeps every original weight <span class="c-purple">frozen</span> and learns a correction ΔW built from two thin matrices.</p>' +
          '<p>Take our old friend <span class="c-purple">Wq</span> from the attention lessons, shape <code>4 × 2</code>. LoRA adds <span class="c-orange">A</span> (<code>4 × r</code>) and <span class="c-orange">B</span> (<code>r × 2</code>), where <span class="term">rank</span> r is tiny. Here r = 1.</p>' +
          '<div class="formula">h = x · W + x · A · B</div>' +
          '<p>The input first goes <i>down</i> through A to just r numbers, then back <i>up</i> through B to the full output width. Only A and B get gradients.</p>',
        deeper: '<p>The LoRA paper writes column vectors, <code>h = W₀x + BAx</code>, with A applied first. This course writes row vectors (<code>x · W</code>), so the same thing reads <code>x · A · B</code>. In both, A is the "down" matrix initialised randomly and B is the "up" matrix initialised to zero.</p>',
        scene: function () {
          return [
            title('LoRA: a frozen W plus two small trainable matrices'),
            S.matrix(cp(GW, { dim: false })),
            S.text({ key: 'plus', x: 330, y: 300, anchor: 'center', text: '+', size: 30, bold: true, tone: 'muted' }),
            S.matrix(GLA),
            S.text({ key: 'dot', x: 520, y: 300, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix(GLB),
            S.text({ key: 'lk', x: 140, y: 470, anchor: 'top', text: '🔒 8 numbers, frozen', size: 15, tone: 'purple', bold: true }),
            S.text({ key: 'lt', x: 560, y: 470, anchor: 'top', text: '4 + 2 = 6 numbers, trained', size: 15, tone: 'orange', bold: true }),
            note('At toy size this saves almost nothing. The payoff is at real size — see two steps ahead.', 530)
          ];
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'A · B is a full-size update',
        text: '<p>Multiply them out: a <code>4 × 1</code> times a <code>1 × 2</code> gives a <code>4 × 2</code> matrix — the same shape as W. Each cell is just <code>A[i] × B[j]</code>, e.g. ΔW[2][0] = ' + f(LA[2], 1) + ' × ' + f(LB[0], 2) + ' = ' + f(DW[2][0], 2) + '.</p>' +
          '<p>So the 6 trainable numbers describe a change to all 8 cells of W — but not an arbitrary change. With r = 1, every row of ΔW is a multiple of B. That is what "low rank" means.</p>' +
          '<p>The bet LoRA makes: the change needed to adapt a model to a new task is simple — it lives in a few directions — even if W itself is huge and complicated. In practice that bet pays off remarkably well.</p>',
        scene: function () {
          return [
            title('ΔW = A · B   (4 × 1) · (1 × 2) → (4 × 2)'),
            S.matrix(cp(GW, { dim: true })),
            S.text({ key: 'plus', x: 330, y: 300, anchor: 'center', text: '+', size: 30, bold: true, tone: 'muted' }),
            S.matrix(GLA),
            S.text({ key: 'dot', x: 520, y: 300, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix(GLB),
            S.text({ key: 'eq', x: 735, y: 300, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.matrix(cp(GDW, { hl: { cells: [[2, 0]], tone: 'orange' }, cellFrom: 'LB' })),
            note('Rank 1: every row of ΔW is B scaled by one entry of A. Rows 0, 2 and 3 point the same way as B; row 1 points the opposite way.', 470)
          ];
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'The forward pass, with numbers',
        text: '<p>Run the <span class="c-accent">"cat"</span> row of X from the Self-Attention lesson, <code>x = [1.0, 0.1, 0.9, 0.2]</code> (shape <code>1 × 4</code>), through the adapted layer:</p>' +
          '<ul><li>frozen path: <code>x · W</code> = [' + XW.map(function (v) { return f(v, 2); }).join(', ') + '] — the original query for "cat";</li>' +
          '<li>down: <code>x · A</code> = ' + f(XA, 2) + ' (shape <code>1 × 1</code>);</li>' +
          '<li>up: <code>' + f(XA, 2) + ' · B</code> = [' + XAB.map(function (v) { return f(v, 3); }).join(', ') + '];</li>' +
          '<li>sum: <code>h</code> = [' + H.map(function (v) { return f(v, 3); }).join(', ') + '].</li></ul>' +
          '<p>The adapter adds a small learned correction on top of what the frozen model would have said.</p>',
        scene: function () {
          return [
            title('h = x · W  +  (x · A) · B'),
            S.vector({ key: 'xv', x: 40, y: 140, values: XCAT, cell: 48, cellH: 36, digits: 1, tone: 'accent', label: 'x ("cat")', showShape: '1 × 4' }),
            S.vector({ key: 'xw', x: 420, y: 140, values: XW, cell: 60, cellH: 36, digits: 2, tone: 'purple', label: 'x · W (frozen)', showShape: '1 × 2' }),
            S.vector({ key: 'xa', x: 330, y: 330, values: [XA], cell: 60, cellH: 36, digits: 2, tone: 'orange', label: 'x · A', showShape: '1 × 1' }),
            S.vector({ key: 'xab', x: 520, y: 330, values: XAB, cell: 66, cellH: 36, digits: 3, tone: 'orange', label: '(x · A) · B', showShape: '1 × 2' }),
            S.vector({ key: 'hv', x: 800, y: 235, values: H, cell: 66, cellH: 36, digits: 3, tone: 'green', label: 'h = sum', showShape: '1 × 2' }),
            S.arrow({ key: 'f1', from: 'xv@right', to: 'xw@left', tone: 'purple', label: '· W' }),
            S.arrow({ key: 'f2', from: 'xv@bottom', to: 'xa@left', tone: 'orange', label: '· A', labelDx: -14 }),
            S.arrow({ key: 'f3', from: 'xa@right', to: 'xab@left', tone: 'orange', label: '· B' }),
            S.arrow({ key: 'f4', from: 'xw@right', to: 'hv@left', tone: 'muted' }),
            S.arrow({ key: 'f5', from: 'xab@right', to: 'hv@left', tone: 'muted' }),
            note('Two cheap paths, added together. The frozen path is exactly the old model; the orange path is all that training changes.', 480)
          ];
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'B starts at zero',
        text: '<p>At the start of fine-tuning, A is filled with small random numbers but <b>B is all zeros</b>. So <code>A · B = 0</code>, ΔW = 0, and the adapted model behaves <i>exactly</i> like the original.</p>' +
          '<p>Why? Fine-tuning should begin from the model you already trust, not from a randomly perturbed one. The gradient then grows B away from zero only as far as the new data asks.</p>' +
          '<div class="note warn">If both A and B started at zero, the gradient for each would be zero too (each one\'s gradient is multiplied by the other) and nothing would ever train. One random, one zero is the trick.</div>',
        scene: function () {
          return [
            title('At initialisation: B = 0, so ΔW = 0'),
            S.matrix(cp(GW, { dim: true })),
            S.text({ key: 'plus', x: 330, y: 300, anchor: 'center', text: '+', size: 30, bold: true, tone: 'muted' }),
            S.matrix(GLA),
            S.text({ key: 'dot', x: 520, y: 300, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix(cp(GLB, { data: [[0, 0]], label: 'B (init: zeros)', glow: true })),
            S.text({ key: 'eq', x: 735, y: 300, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.matrix(cp(GDW, { data: [[0, 0], [0, 0], [0, 0], [0, 0]], label: 'ΔW = 0' })),
            note('Step 0 of fine-tuning: the model\'s outputs are unchanged. Training then grows B to the values on the previous steps.', 470)
          ];
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'The savings at real size (try it)',
        text: '<p>A full <code>d × d</code> matrix has <code>d²</code> numbers. LoRA trains <code>d·r + r·d = 2·d·r</code>. Drag the rank.</p>' +
          '<p>For one 4096 × 4096 attention matrix: full = 16,777,216 numbers; LoRA with r = 8 is 65,536 — <b>0.39%</b>.</p>' +
          '<p>Because only A and B need gradients and Adam state, a 7B model that needed ~112 GB to fully fine-tune can be LoRA-tuned on one 24–48 GB GPU, and the trained adapter file is a few tens of megabytes.</p>' +
          '<div class="note scale">Typical ranks are 4–64, applied to the attention (and often feed-forward) matrices of every layer. <b>QLoRA</b> goes further: it stores the frozen W in 4-bit precision, putting fine-tuning of 65B models on a single GPU.</div>',
        scene: function (S2, ctx) {
          var r = ctx.state.r == null ? 8 : ctx.state.r;
          var c = loraCounts(4096, r);
          return [
            title('Trainable numbers for one 4096 × 4096 matrix'),
            S.html({
              key: 'ui', x: 60, y: 130, w: 360, h: 74,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">LoRA rank r = <span id="rv">8</span></div>' +
                '<input id="rs" type="range" min="1" max="128" step="1" value="8" style="width:100%">'
            }),
            S.box({ key: 'cFull', x: 240, y: 290, anchor: 'center', w: 360, h: 60, text: 'full: 4096² = ' + c.full.toLocaleString('en-US'), mono: true, size: 15, bold: true, tone: 'purple' }),
            S.box({ key: 'cLora', x: 240, y: 390, anchor: 'center', w: 360, h: 60, text: 'LoRA: 2·4096·' + r + ' = ' + c.lora.toLocaleString('en-US'), mono: true, size: 15, bold: true, tone: 'orange' }),
            S.bars({ key: 'pct', x: 560, y: 130, w: 380, h: 300, values: [100, c.pct], labels: ['full fine-tune', 'LoRA r = ' + r], max: 100, digits: 2, tone: 'orange', hl: 1, label: '% of numbers trained' }),
            note('LoRA trains ' + c.pct.toFixed(2) + '% of the numbers in this matrix.', 500)
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var sl = el.querySelector('#rs'), out = el.querySelector('#rv');
          if (!sl) return;
          var r = ctx.state.r == null ? 8 : ctx.state.r;
          sl.value = String(r); out.textContent = String(r);
          function onInput() { ctx.state.r = parseInt(sl.value, 10); out.textContent = sl.value; ctx.refresh(); }
          sl.addEventListener('input', onInput);
          return function () { sl.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'Fine-tuning with LoRA',
        title: 'Merge, or swap adapters',
        text: '<p>After training you have two options:</p>' +
          '<ul><li><b>Merge</b>: compute <code>W + A · B</code> once and save it as the new weight. The model is now ordinary again — no extra cost at inference. Here that gives the matrix on the right.</li>' +
          '<li><b>Keep separate</b>: keep one frozen base model and many small <span class="term">adapter</span>s — one per customer or task — and plug in the right one per request.</li></ul>' +
          '<p>That is the end of the pipeline: random weights → pre-training → instruction tuning → preference tuning → (optionally) your own LoRA.</p>',
        code: 'from peft import LoraConfig, get_peft_model\n\ncfg = LoraConfig(r=8, lora_alpha=16,\n    target_modules=["q_proj", "v_proj"])\n# W frozen, A and B trainable:\nmodel = get_peft_model(base_model, cfg)\nmodel.print_trainable_parameters()  # ~0.1%\n# ...train as usual, then W <- W + dW:\nmodel = model.merge_and_unload()',
        scene: function () {
          return [
            title('W + ΔW → one merged matrix'),
            S.matrix(cp(GW, { dim: false, label: 'W' })),
            S.text({ key: 'plus', x: 330, y: 300, anchor: 'center', text: '+', size: 30, bold: true, tone: 'muted' }),
            S.matrix(cp(GDW, { x: 400, label: 'ΔW = A · B' })),
            S.text({ key: 'eq', x: 690, y: 300, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.matrix({ key: 'WM', x: 740, y: 200, data: WM, cell: 62, cellH: 38, digits: 3, tone: 'green', label: 'merged W\'', showShape: '4 × 2', cellFrom: 'DW' }),
            note('A merged LoRA model has exactly the shape and speed of the original — the adapter has disappeared into W.', 470)
          ];
        }
      }
    ],

    summary: [
      'Pre-training is next-token prediction on trillions of tokens: targets are the inputs shifted by one, and the loss is cross-entropy, −ln p(correct token) — ' + f(LOSS0) + ' for a random guess over 8 tokens, ' + f(LOSS) + ' for our trained "mat" prediction.',
      'For softmax + cross-entropy the gradient on the logits is just p − y; backprop carries it to every weight, and AdamW takes the step.',
      'Training cost is about 6 · N · D FLOPs; a 7B model on 2T tokens is ~8.4 × 10²² FLOPs, days on a thousand GPUs.',
      'Instruction tuning is the same loss on chat-formatted conversations, with the prompt tokens masked out so only the response is learned.',
      'Preference tuning learns from "A is better than B": a reward model trained with σ(r_A − r_B), then RL with a KL penalty — or DPO, which skips the reward model.',
      'LoRA freezes W and trains a low-rank ΔW = A · B (B starts at zero), cutting trainable numbers to well under 1% and letting adapters be merged or swapped.'
    ],

    quiz: [
      {
        q: 'A pre-training sequence has 6 tokens. How many next-token predictions does it train in one forward pass?',
        options: ['1 — only the last token', '5 — one per position except the last token, whose target is not in the sequence', '6 — one per token', '36 — every pair of tokens'],
        answer: 1,
        why: 'Inputs are ids[:-1] and targets ids[1:], so 6 tokens give 5 (input, target) positions. The causal mask lets all 5 be predicted honestly in one pass.'
      },
      {
        q: 'The model gives the correct token probability 0.4754. What is the cross-entropy loss, and what would it be for a uniform guess over 8 tokens?',
        options: ['0.4754 and 0.125', '0.744 and 2.079', '0.525 and 0.875', '−0.744 and −2.079'],
        answer: 1,
        why: 'Loss = −ln p. −ln 0.4754 ≈ 0.744, and −ln(1/8) = ln 8 ≈ 2.079. Lower loss means more probability on the right answer.'
      },
      {
        q: 'Why are prompt tokens masked out of the loss during instruction tuning?',
        options: ['So the model never sees the prompt', 'To make training faster by skipping the prompt in the forward pass', 'So all gradient goes into learning to write responses, not into learning to write user questions', 'Because special tokens cannot be predicted'],
        answer: 2,
        why: 'The prompt still flows through the model as context; only its loss is ignored. We want the model to get good at answering, which is the only part it will generate.'
      },
      {
        q: 'In RLHF, why is a KL penalty to the SFT model added to the reward?',
        options: ['To make the reward model train faster', 'To stop the policy drifting into strange outputs that exploit the reward model\'s blind spots (reward hacking)', 'Because PPO cannot work with negative rewards', 'To reduce memory use'],
        answer: 1,
        why: 'The reward model is only an imperfect imitation of human judgement. Without a tether to the original model, optimisation finds outputs that score high but are not actually good.'
      },
      {
        q: 'In LoRA, why is B initialised to zeros?',
        options: ['So ΔW = A · B starts at 0 and fine-tuning begins from exactly the original model', 'To save memory', 'Because zero matrices train faster', 'So that A can also be zero'],
        answer: 0,
        why: 'With B = 0 the adapted model equals the original at step 0. A is random so B still receives a non-zero gradient — if both were zero, neither would ever move.'
      },
      {
        q: 'For a 4096 × 4096 weight matrix, how many trainable numbers does LoRA with rank r = 8 add?',
        options: ['8', '4,096', '65,536', '16,777,216'],
        answer: 2,
        why: 'A is 4096 × 8 and B is 8 × 4096: 2 × 4096 × 8 = 65,536 numbers, about 0.39% of the 16.8 million in the full matrix.'
      }
    ]
  });
})();
