# Key centering: why and how (summary, Nov 18, 2026)

## 1. The problem

All keys of one (sentence, layer, head) share a common average vector $\bar{\mathbf k}$, called the **key offset**. With LayerNorm output $\mathbf u_i + \mathbf b$ and an optional key bias $\mathbf b_K$:

$$\mathbf k_i = \tilde{\mathbf k}_i + \bar{\mathbf k}, \qquad \bar{\mathbf k} = \underbrace{\mathbf b_K}_{\text{key bias (0 in our models)}} + \underbrace{\mathbf W_K\mathbf b}_{\text{LayerNorm bias}} + \underbrace{\mathbf W_K\bar{\mathbf u}}_{\text{direction all tokens share}}$$

Bias-free models (RMSNorm, `bias=False`) still have the third term, so "modern transformers have no biases" does not remove the offset.

## 2. Attention can't see it

Shifting every key by $\mathbf c$ adds $\beta\,\mathbf c^\top\mathbf q$ to every logit of a query. That term is the same for all keys, so softmax cancels it:

$$\mathrm{softmax}\big(\beta(\tilde{\mathbf k}_i + \mathbf c)^\top\mathbf q\big) = \mathrm{softmax}\big(\beta\,\tilde{\mathbf k}_i^\top\mathbf q\big)$$

- The attention weights $\mathbf p$, the head output, and the loss are identical for any $\mathbf c$.
- **Untied model:** the key offset gets **zero gradient**. Softmax gradients sum to zero across keys, so $\partial L/\partial\mathbf b_K = \beta\mathbf q\sum_i \partial L/\partial\ell_i = 0$. The same holds for the $\mathbf W_K\mathbf b$ part through the keys. Training never adjusts the offset to make attention work. (Checked: key-bias gradient about $10^{-7}$ vs 2.1 for the query bias.)
- **Tied model:** the key bias is also the value bias, so it does get a gradient (8.1 in the same check) and really reaches the output.

## 3. The energy landscape *can* see it

$$E_{\text{raw}}(\boldsymbol\xi) = E_{\text{centred}}(\boldsymbol\xi) - \bar{\mathbf k}^\top\boldsymbol\xi$$

The raw landscape is the centred one plus a linear **tilt**. Equivalently, it is a sum of Gaussian bumps on the keys, each weighted by $e^{\beta\|\mathbf k_i\|^2/2}$. Shifting the keys changes their lengths by different amounts:

$$\|\tilde{\mathbf k}_i+\mathbf c\|^2 = \|\tilde{\mathbf k}_i\|^2 + 2\tilde{\mathbf k}_i^\top\mathbf c + \|\mathbf c\|^2$$

So the shift gives key $i$ a weight $w_i = e^{\beta\,\tilde{\mathbf k}_i^\top\mathbf c}$, called a "prior". Keys pointing along the offset get bigger valleys; keys pointing away get smaller ones.

Where the offset enters the iteration:

- **Step 1** (the only step the transformer takes): same $\mathbf p$; the new state is shifted by $\mathbf c$.
- **Step 2 onward** (the probe): each key gets the extra score $\beta\tilde{\mathbf k}_i^\top\mathbf c$. This changes the fixed points, basins, `steps`, `one_step_gap`, and so on.

**1-D example** (two keys, $\beta = 2$):

- Centred keys $\pm1$: the update is $\eta_{t+1} = \tanh(\beta\eta_t)$, with two valleys at $\pm0.958$.
- Shifted by $c = 0.5$: the update is $\eta_{t+1} = \tanh(\beta\eta_t + \beta c)$. It has one valley; the other disappears.

This is Curie–Weiss with an **external field** $\beta c$. The offset acts on the probe like a field that attention never feels.

**Toy check:** one random head with three different key biases gave identical outputs, but 10, 9 and 10 fixed points (8.3, 7.4, 8.7 effective basins). The raw landscape depends on how the network is written down, not only on what it computes.

## 4. Measured in our untied model

| | English | fragmented English | Finnish |
|---|---|---|---|
| cross `offset_norm` | 0.28–0.32 | 0.49–0.53 | 0.59–0.61 |
| cross `tilt` | 0.24–0.32 | 0.59–0.69 | 0.65–0.79 |
| enc `tilt` | 0.20–0.24 | 0.35–0.43 | 0.39–0.48 |

- `offset_norm` = $\|\bar{\mathbf k}\|$ divided by the key spread.
- `tilt` = spread of the priors divided by spread of the real logits.
- Fragmentation bunches the keys together, so the same offset matters about twice as much for OOD input. It does **not** cancel in paired comparisons.

Raw vs centred results (100 sentences, Finnish):

- **Fragmentation (table C) survives.** Separation AUC is 0.01–0.07 both ways. `sym_separation`, which uses $\tfrac12\min_j\|\mathbf k_i-\mathbf k_j\|^2$ and is shift-invariant, gives identical rows in both versions.
- **Language alone (table B) in cross-attention changes.** For example, cross layer 2 `effective_basins` goes 0.54 → 0.28 and `one_step_gap` 0.35 → 0.17. Not settled until the 4-language, 300-sentence centred run.
- **RQ2 is not affected.** Basin consistency is about the same raw and centred (lift +0.25 to +0.41).

## 5. Which metrics depend on the offset

| Same raw or centred | Can change |
|---|---|
| `entropy_start`, `n_eff_start`, `k90_start`, `rho_start` | `effective_basins`, `largest_basin`, `n_fixed_points` |
| `averaging_ratio`, `global_condition` | `steps`, `one_step_gap`, `n_eff_end`, `dist_end` |
| `sym_separation` | `dist_start`, `energy_drop`, `separation_margin`, `frac_separated` |

Rule: anything built from key differences or from $\mathbf p$ is unaffected. Anything built from key lengths, dot products, or repeated updates is affected.

## 6. Decision: what to centre

| | Centre? | Why |
|---|---|---|
| **Keys** | **Yes** | Attention can't see the shift, so nothing about the model changes. Centring is the only version that gives the same landscape for every network with the same attention. |
| **Queries** | **No**, keep the bias | A query bias adds $\tilde{\mathbf k}_i^\top\mathbf a$, which differs per key and **does** change $\mathbf p$. It only sets the starting point of the probe. |
| **Values** | Not needed | Not in the energy. Constants drop out of basin consistency $C$ and of $R^2$ fitted with an intercept. In the tied model they are the keys, so they are centred automatically. |

The same rule applies to all models (tied, untied, Marian): **centred keys as the main result, raw keys as the robustness check, claim only what holds in both.**

## 7. What is exact in each model

| | Tied | Untied | Real (Marian) |
|---|---|---|---|
| $\mathbf p$ at real queries | exact | exact ($1.6\times10^{-6}$) | exact (check) |
| Centred key landscape | exact function of the model's keys | same | same |
| Step 1 = head output | yes, up to a constant: $\tilde{\mathbf K}^\top\mathbf p = \mathbf o - \bar{\mathbf k}$ | no (`hopfield_gap` 1.8–3.5) | no |
| Iteration past step 1 | probe | probe | probe |
| Link to output | step 1 *is* the output | measured: basin consistency, $R^2$ 0.27–0.52 | measured |

Justification for the untied model:

1. The landscape describes how attention groups tokens, not the output vector.
2. That description is exact at step 1.
3. Centering makes it depend only on what attention uses.
4. Basin consistency shows the grouping carries through to the real output, even though the key-space vectors don't. Still to do: the attention-clustering control.

## 8. Code changes

- `get_mhn_inputs`, after the decoder slice: `X = X - X.mean(axis=1, keepdims=True)`. Each decoder step is centred over its own memories $0..t$. This also fixes the Stage 7 plots.
- `measure_landscape`: base the merge radius on the key spread so it is the same in both versions: `radius = rel_radius * np.linalg.norm(X - X.mean(axis=1, keepdims=True), axis=0).mean()`.
- Add `sym_separation` to `theory_specs` next to `separation_margin`.
- Write to a new output folder (e.g. `untied-landscapes_centred`) and keep the raw pickles.
- Optional fairer gap: compare $\tilde{\mathbf K}^\top\mathbf p$ with $\mathbf o - \bar{\mathbf v}$.

## 9. If Q/K/V biases are added (retraining both models)

- Not required, because centering makes the analysis the same with or without key biases. Do it only to match Marian, GPT-2 and BERT.
- Zero-initialise the biases (`nn.init.zeros_`). The untied key bias never trains, so it stays at its starting value.
- Tied: `self.Wv = self.Wk` shares the bias, so $\mathbf b_V = \mathbf b_K$ and it trains.
- Update `head_qkv`, `get_mhn_inputs` and `returnWeights` to add the biases (`h @ W[rows].T + b[rows]`). The exactness check catches a missing bias: the error jumps from about $10^{-6}$ to order 1.
- Treat the retrained models as new models: new BLEU, and keep in mind that seed effects are mixed in.

## 10. Real model (Marian) checklist

1. Log `q_proj` / `k_proj` / `v_proj` outputs, biases included. Hugging Face applies the $1/\sqrt{64}$ scaling after the query bias.
2. Exactness check with raw keys against `output_attentions=True`.
3. Print `k_proj.bias.norm()`. Hugging Face models usually start biases at zero, so the key bias is probably about 0.
4. Run `gauge_tilt` to see how much the offset matters there.
5. Build landscapes with centred keys; report raw alongside.
6. Shift invariance holds for any dot-product softmax attention. Only models that add position terms to the logits (T5 relative bias, ALiBi) would need an extra term. Marian does not.
