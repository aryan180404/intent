// Browser version of the trained model: word and character features + logistic regression.
// It reproduces scikit-learn's TfidfVectorizer and LogisticRegression exactly, so predictions
// match the Python model. Weights are stored as 8-bit integers with one scale per intent.
(function (root) {
  "use strict";

  function clean(text) {
    return String(text).toLowerCase().trim().replace(/\s+/g, " ");
  }

  // scikit-learn word analyzer: tokens of 2+ word characters, then single words and word pairs
  function wordTerms(text) {
    const tokens = text.match(/[\p{L}\p{N}\p{M}_]{2,}/gu) || [];
    const terms = tokens.slice();
    for (let i = 0; i + 1 < tokens.length; i++) terms.push(tokens[i] + " " + tokens[i + 1]);
    return terms;
  }

  // scikit-learn "char_wb" analyzer: character groups of 2 to 5 inside each padded word
  function charTerms(text, minN = 2, maxN = 5) {
    const out = [];
    for (const raw of text.split(/\s+/).filter(Boolean)) {
      const w = " " + raw + " ";
      const chars = Array.from(w);
      const len = chars.length;
      for (let n = minN; n <= maxN; n++) {
        let offset = 0;
        out.push(chars.slice(offset, offset + n).join(""));
        while (offset + n < len) {
          offset += 1;
          out.push(chars.slice(offset, offset + n).join(""));
        }
        if (offset === 0) break;   // word shorter than n
      }
    }
    return out;
  }

  function vectorise(terms, index, idf, base, into) {
    const counts = new Map();
    for (const t of terms) {
      const i = index.get(t);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    let norm = 0;
    const values = [];
    for (const [i, c] of counts) {
      const v = (1 + Math.log(c)) * idf[i];   // sublinear term frequency times inverse document frequency
      values.push([i, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [i, v] of values) into.push([base + i, v / norm]);
  }

  function IntentModel(json) {
    this.classes = json.classes;
    this.threshold = json.threshold;
    this.intercept = json.intercept;
    this.scale = json.scale;
    this.intentToDomain = json.intent_to_domain;
    this.testResults = json.test_results;
    this.wordIndex = new Map(json.word.terms.map((t, i) => [t, i]));
    this.charIndex = new Map(json.char.terms.map((t, i) => [t, i]));
    this.wordIdf = json.word.idf;
    this.charIdf = json.char.idf;
    this.nWord = json.word.terms.length;
    const bytes = typeof atob === "function"
      ? Uint8Array.from(atob(json.weights), c => c.charCodeAt(0))
      : Uint8Array.from(Buffer.from(json.weights, "base64"));
    this.weights = new Int8Array(bytes.buffer);
    this.nClasses = this.classes.length;
  }

  IntentModel.prototype.probabilities = function (message) {
    const text = clean(message);
    const features = [];
    vectorise(wordTerms(text), this.wordIndex, this.wordIdf, 0, features);
    vectorise(charTerms(text), this.charIndex, this.charIdf, this.nWord, features);
    const K = this.nClasses;
    const sums = new Float64Array(K);
    for (const [f, x] of features) {
      const row = f * K;
      for (let k = 0; k < K; k++) sums[k] += x * this.weights[row + k];
    }
    let max = -Infinity;
    const scores = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      scores[k] = this.intercept[k] + this.scale[k] * sums[k];
      if (scores[k] > max) max = scores[k];
    }
    let total = 0;
    for (let k = 0; k < K; k++) { scores[k] = Math.exp(scores[k] - max); total += scores[k]; }
    for (let k = 0; k < K; k++) scores[k] /= total;
    return scores;
  };

  IntentModel.prototype.understand = function (message, threshold) {
    const p = this.probabilities(message);
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, 5);
    const t = threshold === undefined ? this.threshold : threshold;
    const best = order[0];
    const intent = p[best] >= t ? this.classes[best] : "oos";
    return {
      intent,
      confidence: p[best],
      domain: this.intentToDomain[intent] || "out_of_scope",
      top5: order.map(i => ({ intent: this.classes[i], probability: p[i] })),
    };
  };

  root.IntentModel = IntentModel;
  if (typeof module !== "undefined") module.exports = { IntentModel };
})(typeof window !== "undefined" ? window : globalThis);
