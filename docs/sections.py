"""Reusable text blocks (methods) shared by Report 2, the final report and the paper."""
from docs.common import NAMES, KEYS


def arch_table_rows(d):
    rows = []
    info = {
        "resnet50": ("resnet50.tv2_in1k", "ImageNet-1k (torchvision v2 recipe)", "stem + layer1-3", "layer4 (3 bottleneck blocks) + fc", "2048x7x7"),
        "efficientnet_b0": ("efficientnet_b0.ra_in1k", "ImageNet-1k (RandAugment)", "stem + MBConv stages 1-5", "MBConv stages 6-7 + 1x1 conv head + fc", "1280x7x7"),
        "vit_b16": ("vit_base_patch16_224.augreg2_in21k_ft_in1k", "ImageNet-21k -> 1k (AugReg)", "patch embed + blocks 1-11", "block 12 + LayerNorm + head", "197x768 tokens"),
    }
    for k in KEYS:
        h = d["hist"][k]
        w, pre, trunk, tail, fm = info[k]
        rows.append([NAMES[k], f"<code>{w}</code>", pre, trunk, tail, f"{h['params_total'] / 1e6:.2f}", f"{h['params_trainable'] / 1e6:.2f}"])
    return rows


LOSS_HTML = """
<p>Let <i>z</i> &isin; &#8477;<sup>5</sup> be the logits and <i>p</i><sub>k</sub> = exp(<i>z</i><sub>k</sub>) / &Sigma;<sub>j</sub> exp(<i>z</i><sub>j</sub>)
the softmax probabilities. Plain cross-entropy is the negative log-likelihood of a categorical model,
&#8467; = &minus;log <i>p</i><sub>y</sub>. Its minimiser is the empirical posterior, which under imbalance embeds the training prior
&pi;<sub>k</sub> = <i>n</i><sub>k</sub>/<i>N</i>: by Bayes' rule <i>p</i>(<i>k</i>|<i>x</i>) &prop; <i>p</i>(<i>x</i>|<i>k</i>) &pi;<sub>k</sub>, so a Severe image
(&pi; = 0.05) needs ~9x stronger image evidence than a No DR image (&pi; = 0.49) to win the arg-max. Since the empirical risk is a sum
over samples, the majority class also dominates the gradient.</p>
<p>We use a <b>class-weighted, label-smoothed cross-entropy</b>:</p>
<div class="eq">&#8467;(<i>x</i>, <i>y</i>) = &minus; <i>w</i><sub>y</sub> &Sigma;<sub>k</sub> <i>q</i><sub>k</sub> log <i>p</i><sub>k</sub>,&nbsp;&nbsp;
<i>q</i><sub>k</sub> = (1&minus;&epsilon;)&middot;[<i>k</i>=<i>y</i>] + &epsilon;/5,&nbsp;&nbsp;
<i>w</i><sub>c</sub> = <i>n</i><sub>c</sub><sup>&minus;&beta;</sup> &middot; <i>N</i> / &Sigma;<sub>j</sub> <i>n</i><sub>j</sub><sup>1&minus;&beta;</sup></div>
<p>with &beta; = 0.5 and &epsilon; = 0.05 (PyTorch normalises the batch loss by &Sigma;<i>w</i><sub>y<sub>i</sub></sub>).
<b>(i) Re-weighting.</b> With weights the expected risk becomes &Sigma;<sub>k</sub> &pi;<sub>k</sub><i>w</i><sub>k</sub> E[&#8467;|<i>k</i>], i.e. the effective
class prior is &pi;<sub>k</sub><i>w</i><sub>k</sub> &prop; <i>n</i><sub>k</sub><sup>1&minus;&beta;</sup>. &beta; = 1 gives a uniform effective prior
(inverse-frequency weighting, optimal for balanced accuracy but with gradient variance dominated by ~140 Severe training images);
&beta; = 0 is plain CE. &beta; = 0.5 shrinks the 9.4:1 imbalance to an effective &radic;9.4 &asymp; 3.1:1, a variance/bias compromise in the
spirit of the effective-number weighting of Cui et al. The normalisation makes the expected weight per sample 1, so the learning
rate keeps its meaning. On our training split the weights are
w = [<span class="wts"></span>] for grades 0-4.
<b>(ii) Label smoothing</b> replaces the one-hot target by <i>q</i>: the optimal logit gap becomes finite,
log((1&minus;&epsilon;+&epsilon;/5)/(&epsilon;/5)) = log 96 &asymp; 4.6, which prevents over-confident fits to the 79 images whose duplicates carry
conflicting grades and improves calibration of the probabilities shown in the application.
<b>(iii) Ordinality.</b> Cross-entropy treats all errors equally, whereas a Mild&rarr;PDR error is clinically worse than Mild&rarr;Moderate.
We keep a nominal loss for a fair architecture comparison and capture ordinality in evaluation with quadratic weighted kappa;
ordinal losses are listed as future work.</p>
"""

METRICS_HTML = """
<p>With TP<sub>k</sub>, FP<sub>k</sub>, FN<sub>k</sub> the one-vs-rest counts of class <i>k</i>:
precision<sub>k</sub> = TP<sub>k</sub>/(TP<sub>k</sub>+FP<sub>k</sub>), recall<sub>k</sub> = TP<sub>k</sub>/(TP<sub>k</sub>+FN<sub>k</sub>),
F1<sub>k</sub> = 2PR/(P+R). <b>Macro</b> averages give every grade the same weight (1/5 &Sigma;<sub>k</sub>), so a model cannot hide poor
Mild or Severe performance behind No DR, unlike accuracy. <b>One-vs-rest ROC-AUC</b> and <b>PR-AUC</b> (average precision) are computed per
grade from the softmax probabilities and macro-averaged; PR-AUC is informative for rare classes because its chance level equals the
class prevalence. <b>Quadratic weighted kappa</b> (the official APTOS metric) measures ordinal agreement:
&kappa; = 1 &minus; &Sigma;<sub>ij</sub> W<sub>ij</sub>O<sub>ij</sub> / &Sigma;<sub>ij</sub> W<sub>ij</sub>E<sub>ij</sub>, W<sub>ij</sub> = (i&minus;j)<sup>2</sup>/16,
with O the confusion matrix and E its expectation under independent marginals. <b>Referable-DR AUC</b> uses P(grade &ge; 2) =
<i>p</i><sub>2</sub>+<i>p</i><sub>3</sub>+<i>p</i><sub>4</sub>. We also report total and trainable parameters and CPU inference latency
(batch 1 and batch 32, 2 threads, after warm-up).</p>
"""
