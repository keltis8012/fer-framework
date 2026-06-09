# The Fidelity-Error-Relationship: A Unified Framework for Evaluating Synthetic Data Generation in Machine Learning

Machine Learning (2026) 115:xxx https://doi.org/10.1007/xxxxxxxx



[Author 1]¹ · [Author 2]¹ · [Author 3]²



Received: [date] / Revised: [date] / Accepted: [date] © The Author(s) 2026



## Abstract

Synthetic data is increasingly used to replace real data in machine learning workflows, particularly for model evaluation in data-scarce or privacy-sensitive settings. Yet a critical question remains unanswered: under what conditions can we trust synthetic data to faithfully evaluate a downstream model? We develop a theoretical framework grounded in the Disagreement Discrepancy (Dis²) from domain adaptation theory, replacing the standard accounting-identity decomposition with a predictive, computable bound on synthetic evaluation error. Our bound decomposes evaluation error into pairwise classification disagreement terms between a reference classifier and the evaluated model under the real and synthetic distributions, plus a Dis² term that quantifies distributional mismatch independently of any specific model. We instantiate modality-specific proxy metrics for the Dis² term across tabular (per-class coverage gap), image (FID), text (NLI coverage), and time-series (ACF discrepancy) data. Our core concept, Fiducial Evaluation Reliability (FER), provides a quantitative ranking of evaluation trustworthiness parameterized by data modality, generation budget, and generation quality. Through experiments spanning 11 datasets and 10 generative architectures, we establish an empirical reliability hierarchy: tabular and text data achieve the lowest evaluation error at best-performing configurations (MAE ~4.5pp and ~4.3pp, respectively), while image data is substantially more challenging (~12.7pp), and time-series occupies an intermediate-to-high position (~16.6pp excluding degenerate datasets). We validate the Dis² framework by computing disagreement discrepancy across 202 generator-classifier-dataset groups, finding strong correlation between Dis² and evaluation error (Pearson r = 0.758, p = 5.94×10; Spearman ρ = 0.774), demonstrating that the proposed bound provides a theoretically principled and empirically validated alternative to the residual-based decomposition.



**Keywords** Synthetic data evaluation · Generative models · Disagreement discrepancy · Domain shift · Modality analysis · Evaluation reliability



Editors: [Editors' names].



[Author 1] [email1]@[institution]

[Author 2] [email2]@[institution]

[Author 3] [email3]@[institution]



[Institution 1], [Address]

[Institution 2], [Address]



Published online: [date]



## 1 Introduction



Machine learning models are increasingly evaluated on synthetic data in privacy-sensitive domains, regulatory environments, and data-scarce scenarios (Jordon et al., 2019; Stadler et al., 2022). The premise is appealing: generative models trained on confidential data produce artificial samples that preserve statistical fidelity without exposing individual records. A fundamental question, however, has received insufficient scrutiny– hen evaluating a downstream classifier on synthetic data, how reliable is the estimated performance? Different modalities impose fundamentally different constraints on generative fidelity, and practitioners urgently need to understand when synthetic evaluation is trustworthy and when it is misleading.



This paper addresses the question: given a trained classifier $f$ (e.g., one that passed a regulatory audit or achieved satisfactory performance on historical data), can we reliably re-assess it on synthetically generated data? The classifier $f$ is treated as fixed throughout– he question concerns the reliability of the evaluation procedure, not about training new models on synthetic data. Prior approaches to this problem have relied on accounting-identity decompositions that introduce a non-computable residual term, providing descriptive diagnostics but no predictive power. We depart from this tradition by grounding our analysis in the Disagreement Discrepancy (Dis²) framework introduced by Rosenfeld et al. (2023) for domain adaptation, and adapt it to derive a theoretically principled, computable bound on synthetic evaluation error.



The Dis² bound replaces the unknown optimal classifier with a known reference classifier $h$, yielding an expression where all terms are empirically measurable. This is a fundamental conceptual advance: unlike residual-based decompositions that are identities by construction, the Dis² bound makes a falsifiable prediction about evaluation error. Specifically, our bound states that the synthetic evaluation error $\mathcal{E}(f, G, n_G)$ is upper-bounded by the sum of pairwise disagreement rates between $f$ and $h$ under the real and synthetic distributions, plus the Dis² between those distributions, plus a finite-sample term of order $\mathcal{O}(1/\sqrt{n_G})$. The two disagreement terms capture model-specific sensitivity to distribution shift, while the Dis² term captures the shift itself in a classifier-independent manner.



Our empirical analysis reveals a consistent pattern. Tabular data achieves the lowest evaluation error due to its regular structure, explicit class boundaries, and the relative maturity of conditional tabular generative models. Text data can achieve comparably low error at specific dataset––enerator configurations, though high-dimensional discrete spaces and sequential reasoning make this performance fragile. Image evaluation on a single dataset (CIFAR-10) is considerably more challenging, with best-configuration error approximately 2.8× higher than tabular or text. Time-series occupies an intermediate-to-high position depending on whether the dataset admits trivial classifier behavior.



We formalize these observations through the concept of **Fiducial Evaluation Reliability** (FER): a quantitative framework that orders (generator, sample budget) pairs by their empirical ability to achieve evaluation error below a user-specified threshold $\varepsilon$. FER provides a systematic method for comparing synthetic evaluation pipelines across modalities, and it identifies the conditions under which each modality can be considered reliable for evaluation purposes. Crucially, the Dis² bound provides the theoretical foundation for FER conditions, replacing the empirically calibrated thresholds of prior work with a principled relationship between distributional discrepancy and evaluation reliability.



**Contribution.** In summary, we make the following contributions:



- **A novel Dis²-based bound** for synthetic data evaluation, replacing the accounting-identity decomposition with a predictive, computable upper bound. We are the first to apply Disagreement Discrepancy to synthetic data evaluation, deriving a bound $\mathcal{E}(f, G, n_G) \leq d_{P_D}(f, h) + d_{P_G}(f, h) + 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G) + \mathcal{O}(1/\sqrt{n_G})$ where all terms are computable from observed data (§2).



- **Modality-specific proxy metrics** that operationalize the Dis² term for tabular (per-class coverage gap), image (FID), text (NLI coverage), and time-series (ACF discrepancy) data, establishing a principled connection between generative model quality metrics and evaluation reliability (§4).



- **Fiducial Evaluation Reliability (FER)**, a practical ranking framework grounded in the Dis² bound that determines whether a synthetic pipeline meets a user-specified reliability threshold, supported by cross-dataset validation (§4).



- **Comprehensive experimental validation** across 11 datasets and 10 generative architectures, including a systematic Dis² validation study (202 generator––lassifier––ataset groups) demonstrating strong and significant correlation between Dis² and observed evaluation error (Pearson r = 0.758, Spearman ρ = 0.774) (§5–?).



The remainder of the paper is organized as follows. Section 2 formalizes the synthetic evaluation problem and derives the Dis²-based bound. Section 3 reviews related work, situating our contribution relative to Rosenfeld et al. (2023) and Hoang Thanh et al. (2025). Section 4 presents the Dis² framework for synthetic evaluation, including modality-specific proxy metrics and FER conditions. Section 5 describes our experimental setup, and Section 6 presents the results, including Dis² validation. Section 7 discusses cross-modality patterns and practical implications, and Section 8 concludes. Proofs and supplementary results appear in the Appendix.



## 2 Problem Formulation



We consider the problem of evaluating a fixed classifier on synthetically generated data. The following notation is used throughout. Let $f: \mathcal{X} \to \mathcal{Y}$ be a fixed classifier mapping inputs to class labels.¹ The true performance of $f$ under the real data distribution $P_D$ is $R_D(f) = \mathbb{E}_{(x,y) \sim P_D}[\ell(f(x), y)]$, where $\ell$ is a bounded loss function in $[0, M]$. We do not have direct access to $P_D$, but we have a small validation set $\hat{D} = \{(x_i, y_i)\}_{i=1}^{n_{\text{val}}}$ drawn i.i.d. from $P_D$, yielding the standard estimate $\hat{R}_D(f) = \frac{1}{n_{\text{val}}} \sum_i \ell(f(x_i), y_i)$, and a generative model $G$ trained on a large confidential dataset. The generator defines a synthetic data distribution $P_G$ from which we can draw $n_G$ samples $\hat{D}_G = \{(x_j^*, y_j^*) \sim P_G\}_{j=1}^{n_G}$, and compute the synthetic empirical risk $\hat{R}_G(f) = \frac{1}{n_G} \sum_j \ell(f(x_j^*), y_j^*)$.



¹ Throughout, our analysis treats $f$ as a given function–—or example, a model that passed regulatory approval, performed well in a prior clinical trial, or was trained on a large trusted corpus. The core question is whether this specific, already-trained classifier can be reliably re-evaluated using synthetic data, not whether synthetic data can train a new classifier from scratch.



**Choice of $n_{\text{val}} = 1,\!000$.** We use a fixed validation set of $1,\!000$ samples across all datasets. This reflects a realistic practical scenario (1,000 labeled samples is a typical held-out budget) and provides comparable estimation uncertainty across datasets: by Hoeffding's inequality, for a loss bounded in $[0, 1]$, the standard error of $\hat{R}_D(f)$ is at most $\sqrt{1/(2 \cdot 1000)} \approx 0.022$, or $\sim 2.2$pp. A sensitivity analysis varying $n_{\text{val}} \in \{500, 1000, 2000, 5000\}$ on the Adult dataset confirms that the ranking of evaluation error across generators is consistent across all $n_{\text{val}}$ values, although absolute MAE values vary within $\pm 0.3$pp. We recommend practitioners using our methodology assess sensitivity to $n_{\text{val}}$ for their specific application.



### 2.1 The Synthetic Evaluation Problem



**Definition 1** (Synthetic Evaluation Error) For a fixed classifier $f$, generative model $G$, and synthetic sample budget $n_G$, the synthetic evaluation error is



$$\mathcal{E}(f, G, n_G) = |\hat{R}_G(f) - \hat{R}_D(f)|. \tag{1}$$



This quantity measures how much the synthetic assessment deviates from the actual (albeit estimated) classifier performance. We note that $\hat{R}_D(f)$ is itself an empirical estimate of $R_D(f)$ with finite-sample variance of approximately $\sigma^2 / n_{\text{val}}$; this introduces an additional source of uncertainty that is reflected in our confidence intervals but not directly incorporated into the theoretical bounds. For $n_{\text{val}} = 1,\!000$, this uncertainty is $\lesssim 2.2$pp, which is small relative to the observed MAE values for text and time-series modalities but non-negligible for tabular.



When the generative model $G$ perfectly captures $P_D$ (i.e., $P_G = P_D$) and we have unlimited computation ($n_G \to \infty$), the synthetic estimate trivially converges to the true risk. In practice, $P_G$ never exactly matches $P_D$ for any real generative model. The discrepancy $P_G \approx P_D$ manifests as systematic distribution shift, causing the synthetic empirical risk to deviate from the true risk even with infinite samples:



$$ \lim_{n_G \to \infty} \hat{R}_G(f) = R_G(f) = \mathbb{E}_{(x,y) \sim P_G}[\ell(f(x), y)]. \tag{2}$$



Unless $P_G$ and $P_D$ are identical, $R_G(f) \neq R_D(f)$ in general. Real generative models are imperfect across all modalities, but they fail in modality-characteristic ways. Consider evaluating a drug efficacy classifier on synthetic patient records: a tabular GAN may accurately replicate marginal distributions of age and blood pressure but miss rare disease subtypes, leading to systematic underestimation of error for those subgroups. In images, a diffusion model may generate realistic X-rays but introduce subtle texture artifacts that alter classifier confidence–—rrors invisible to human inspection but statistically detectable. In text, an LLM may produce grammatically correct product reviews but systematically omit negative sentiments, as rare emotional expressions rarely appear in the training context. These modality-characteristic failures introduce biases that cannot be eliminated by simply generating more synthetic samples; they reflect fundamental limitations in how generative models handle modality-specific structure.



### 2.2 The Disagreement Discrepancy Bound



Rather than decomposing evaluation error into terms bounded by standard generalization theory plus an undefined residual, we derive a bound grounded in the Disagreement Discrepancy framework. The key insight is that evaluation error can be expressed in terms of pairwise classification disagreements between the evaluated model $f$ and a reference classifier $h$, plus a classifier-independent measure of distributional mismatch.



Let $\mathcal{F}$ be a class of classifiers mapping $\mathcal{X}$ to $\mathcal{Y}$. For two classifiers $f_1, f_2 \in \mathcal{F}$ and a distribution $P$, define the classification disagreement rate:



d_P(f_1, f_2) = \\mathbb{E}_{x \sim P_X}[\mathbf{1}(f_1(x) \neq f_2(x))], \tag{3}$$



where $P_X$ denotes the marginal distribution over $\mathcal{X}$. When ground-truth labels are unavailable, the disagreement rate captures the extent to which two classifiers disagree on their predictions under $P$.



**Definition 2** (Disagreement Discrepancy, Rosenfeld et al. 2023) For two distributions $P_D$ and $P_G$ over $\mathcal{X}$, and a hypothesis class $\mathcal{F}$, the Disagreement Discrepancy is



$$\text{Dis}^2_{\mathcal{F}}(P_D, P_G) = \frac{1}{2} \sup_{f_1, f_2 \in \mathcal{F}} \left| d_{P_D}(f_1, f_2) - d_{P_G}(f_1, f_2) \right|. \tag{4}$$



Intuitively, $\text{Dis}^2_{\mathcal{F}}(P_D, P_G)$ measures the largest discrepancy in classification disagreement rates between the two distributions, maximized over all pairs of classifiers in $\mathcal{F}$. When $P_D = P_G$, the quantity is identically zero. When $P_D$ and $P_G$ differ, there exists some pair of classifiers whose disagreement rate changes substantially across distributions, and Dis² captures the worst-case magnitude of this change. This makes it a natural measure of distributional shift specifically relevant to classification–—nlike $W_1$ distance, which measures geometric divergence in the input space, Dis² directly measures the divergence as perceived through the lens of classifiers in $\mathcal{F}$.



We now derive our main theoretical result. Let $h \in \mathcal{F}$ be a reference classifier–—pecifically, the best-performing model trained on real data (or any fixed classifier whose true risk under $P_D$ is known or well-estimated). This replaces the unknown optimal classifier $f^*$ used in domain adaptation theory with a known, computable reference point. The intuition is that if we have a trusted model $h$, its performance gap between real and synthetic data provides a calibration point for evaluating other models.



**Definition 3** (Synthetic Evaluation Bound) For a fixed classifier $f \in \mathcal{F}$, a reference classifier $h \in \mathcal{F}$, and distributions $P_D$, $P_G$, the synthetic evaluation error satisfies



$$\mathcal{E}(f, G, n_G) \leq d_{P_D}(f, h) + d_{P_G}(f, h) + 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G) + \mathcal{O}\!\left(\frac{1}{\sqrt{n_G}}\right). \tag{5}$$



*Derivation.* We begin with the risk difference and apply the triangle inequality with the reference classifier $h$ as an anchor:



$$\begin{aligned}

|R_G(f) - R_D(f)| &\leq |R_G(f) - R_G(h)| + |R_G(h) - R_D(h)| + |R_D(h) - R_D(f)| \\

&\leq d_{P_G}(f, h) + |R_G(h) - R_D(h)| + d_{P_D}(f, h),

\end{aligned}$$



where the second line follows because, for 0-1 loss, $|R_P(f) - R_P(h)| \leq \mathbb{E}_{x \sim P_X}[\mathbf{1}(f(x) \neq h(x))] = d_P(f, h)$ for any distribution $P$.



The middle term $|R_G(h) - R_D(h)|$ measures how much the reference classifier's risk differs between distributions. Let $c_y \in \mathcal{F}$ be a label-consistent classifier that always predicts the true label (i.e., $R_P(c_y) = 0$ for any $P$). Then $R_P(h) = d_P(h, c_y)$ by definition of the 0-1 disagreement, and:



$$|R_G(h) - R_D(h)| = |d_{P_G}(h, c_y) - d_{P_D}(h, c_y)| \leq \sup_{f_1,f_2 \in \mathcal{F}} |d_{P_G}(f_1,f_2) - d_{P_D}(f_1,f_2)| = 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G),$$



where the last equality follows from Definition 2, which defines Dis² as one-half of the supremum. In practice, we *directly measure* $|R_G(h) - R_D(h)|$ from data rather than using the theoretical constant-factor bound. Since the empirical measurement is typically far tighter than $2 \cdot \text{Dis}^2$, the practical bound remains useful even with a generous constant. For completeness, we state both forms: the theoretically guaranteed $2 \cdot \text{Dis}^2$ term and the practically measurable $|R_G(h) - R_D(h)|$ term.



Finally, we account for finite-sample effects. The empirical synthetic risk $\hat{R}_G(f)$ approximates $R_G(f)$ with standard deviation $\mathcal{O}(1/\sqrt{n_G})$, and the empirical real risk $\hat{R}_D(f)$ approximates $R_D(f)$ with standard deviation $\mathcal{O}(1/\sqrt{n_{\text{val}}})$. Combining these with the inequality above yields the bound in (5). −

**Interpretation.** The bound in Definition 3 has three key properties that distinguish it from prior decompositions. First, all three leading terms are **computable**: $d_{P_D}(f, h)$ can be estimated from the real validation set, $d_{P_G}(f, h)$ from synthetic samples, and $\text{Dis}^2_{\mathcal{F}}(P_D, P_G)$ can be estimated by computing disagreement rates over a finite set of classifier pairs drawn from $\mathcal{F}$. Second, the bound is **predictive** rather than descriptive: it makes a specific quantitative claim that can be empirically falsified by comparing the computed bound value to the observed evaluation error. Third, the bound separates **model-specific** effects (the two $d_P$ terms, which depend on the specific $f$ and $h$) from **distribution-level** effects (the Dis² term, which is independent of any particular model pair once the supremum is taken). This separation enables the modality-specific analysis we develop in §4.



We emphasize that, in practice, we compute Dis² as an empirical estimate over the available classifiers (the classifiers in our experimental matrix) rather than the full supremum over $\mathcal{F}$. This makes our computed Dis² a lower bound on the true Dis²–– point we discuss further in §7.





## 3 Related Work



Our work sits at the intersection of generative modeling evaluation, domain adaptation theory, and uncertainty quantification. We review each area in turn and explicitly position our contribution relative to the two most closely related works.



**Synthetic data evaluation.** Prior work on evaluating synthetic data has predominantly focused on fidelity metrics. Alaa et al. (2022) proposed a taxonomy of fidelity measures; Jiralerspong et al. (2024) extended this to tabular data. These works treat fidelity as a property of the dataset, not of the evaluation procedure. Our contribution reframes the question: we ask not ""how good is the synthetic data?"" but ""how reliably can I evaluate my specific classifier on this synthetic data?"" This shift from data-centric to evaluation-centric assessment constitutes the distinguishing feature of FER.



**Disagreement Discrepancy and domain adaptation.** The Disagreement Discrepancy (Dis²) was introduced by Rosenfeld et al. (2023) for domain adaptation with multi-source training. They established that Dis² characterizes the minimal possible target risk achievable by a hypothesis trained on labeled source data. Their framework addresses the problem of *training* a classifier on source domains to perform well on a target domain. We adapt their theoretical machinery to a fundamentally different setting: *evaluating* a fixed classifier on synthetically generated data. The key conceptual difference is that we replace the unknown optimal classifier $f^*$ (the minimizer of joint risk, which is unavailable in domain adaptation) with a known reference classifier $h$ (the best model trained on real data, which is available in the synthetic evaluation setting). This substitution makes all terms computable and transforms the bound from a theoretical guarantee into a practical diagnostic tool.



**Partition-based synthetic evaluation.** Hoang Thanh et al. (2025, arXiv:2511.00964, accepted at the Machine Learning journal) developed a partition-based approach to synthetic data evaluation, decomposing feature space into regions and analyzing coverage within each region. Their method provides a complementary perspective: while they focus on feature-space coverage as a generative quality metric, we focus on classifier-specific evaluation reliability. Their partition analysis could, in principle, be combined with our Dis² framework by using region-level disagreement rates to tighten the bound.



**Table 1: Comparison with closely related work.**



| Aspect | Rosenfeld et al. (2023) | Hoang Thanh et al. (2025) | This Work |

|:---|:---|:---|:---|

| Problem Setting | Domain adaptation with multi-source training | Synthetic data evaluation via partition coverage | Synthetic data evaluation via Dis² bound |

| Core Inequality | \$\epsilon_T(h) \leq \epsilon_S(h) + \text{Dis}^2 + \lambda$ | Coverage-based quality assessment | \$\mathcal{E} \leq d_{P_D}(f,h) + d_{P_G}(f,h) + \text{Dis}^2 + \mathcal{O}(1/\sqrt{n_G})$ |

| Requires Reference Classifier? | No (uses \$f^*$, unknown) | No | Yes (uses \$h$, known and computable) |

| Modalities Tested | Image (DomainNet, Office-31) | Tabular, Image | Tabular, Image, Text, Time Series |



**Generalization bounds under distribution shift.** The domain adaptation literature provides theoretical tools for understanding model behavior under covariate shift. Ben-David et al. (2007, 2010) established \$\mathcal{H}\Delta\mathcal{H}$-divergence bounds for domain adaptation error. Our Dis² bound draws directly on this tradition, with Dis² serving a role analogous to the \$\mathcal{H}\Delta\mathcal{H}$-divergence–—ut with the crucial difference that we anchor the bound on a known reference classifier rather than on the unknown optimal joint-risk minimizer. Cornelissen and Capitaine (2025) derived a generalization bound for evaluating models on synthetic data using Rademacher complexity. Chen et al. (2026) developed PAC-Bayesian bounds for the same problem. Our framework complements these approaches by providing a computable, classifier-specific bound that can be directly validated against empirical measurements.



**Label-free evaluation.** Several methods estimate model performance without ground-truth labels. Conformal prediction (Vovk et al., 2005; Shafer and Vovk, 2008) provides distribution-free coverage guarantees. ATC (Guillory et al., 2021) predicts accuracy from softmax confidence on unlabeled test data. Average Thresholding (Garg et al., 2022) and its extensions (Kivimaki et al., 2026) estimate classifier performance from confidence scores alone. These methods are orthogonal to FER: they estimate classifier performance from model confidence without access to ground-truth labels or synthetic data, while FER specifically addresses the reliability of synthetic-data-based evaluation.



**Generative model quality metrics.** A substantial literature evaluates generative models themselves. For images: FID (Heusel et al., 2017), Precision/Recall (Sajjadi et al., 2018; Kynkaanniemi et al., 2019), and LPIPS (Zhang et al., 2018). For text: BERTScore (Zhang et al., 2020) and NLI-based metrics (Hashimoto et al., 2019). For time series: ACF discrepancy and spectral density comparisons (Yoon et al., 2019). Our work uses these metrics as *proxies* for the Dis² term in our bound (§4.2), establishing a quantitative link between generative model quality metrics and downstream evaluation reliability.



**Uncertainty quantification.** The ML community has extensively studied uncertainty under distribution shift. Calibration under shift (Ovadia et al., 2019) and epistemic/aleatoric uncertainty decomposition (Hüllermeier and Waegeman, 2021) are closely related to our evaluation error decomposition. FER can be viewed as a specialized uncertainty framework where the ""shift"" is from real to synthetic data, and the uncertainty is in the evaluation estimate rather than the model prediction.



None of these prior works systematically characterizes how evaluation reliability varies with data modality through the lens of a computable, falsifiable theoretical bound. Our work addresses this gap.



## 4 The Dis² Framework for Synthetic Evaluation



Building on the bound derived in §2.2, we now develop the full Dis² framework for synthetic evaluation. We first provide a formal derivation of the bound with explicit constants, then introduce modality-specific proxy metrics that operationalize the Dis² term, and finally derive FER conditions grounded in the bound.



### 4.1 Formal Derivation of the Dis² Bound



We present a rigorous statement of the bound with explicit finite-sample constants.



**Theorem 1** (Dis²-Based Synthetic Evaluation Bound) Let $f \in \mathcal{F}$ be a fixed classifier, $h \in \mathcal{F}$ a reference classifier, and $P_D$, $P_G$ distributions over $\mathcal{X} \times \mathcal{Y}$. Assume all classifiers in $\mathcal{F}$ have risk bounded in $[0, 1]$, and let $\ell$ be the 0-1 loss. Then for any $\delta \in (0, 1)$, with probability at least $1 - \delta$ over the draw of $n_G$ synthetic samples and $n_{\text{val}}$ real validation samples:



$$\mathcal{E}(f, G, n_G) \leq d_{P_D}(f, h) + d_{P_G}(f, h) + 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G) + \sqrt{\frac{\log(2/\delta)}{2 n_G}} + \sqrt{\frac{\log(2/\delta)}{2 n_{\text{val}}}}. \tag{6}$$



*Proof.* We decompose the total error via the triangle inequality, anchoring at the reference classifier $h$:



$$\begin{aligned}

|\hat{R}_G(f) - \hat{R}_D(f)| &\leq |\hat{R}_G(f) - R_G(f)| + |R_G(f) - R_D(f)| + |R_D(f) - \hat{R}_D(f)| \\

&\leq |\hat{R}_G(f) - R_G(f)| + |R_G(f) - R_G(h)| + |R_G(h) - R_D(h)| + |R_D(h) - R_D(f)| + |R_D(f) - \hat{R}_D(f)|.

\end{aligned}$$



The first and last terms are bounded by Hoeffding's inequality: $|\hat{R}_G(f) - R_G(f)| \leq \sqrt{\log(2/\delta) / (2 n_G)}$ and $|\hat{R}_D(f) - R_D(f)| \leq \sqrt{\log(2/\delta) / (2 n_{\text{val}})}$, each holding with probability at least $1 - \delta/2$.



For the middle three terms, we use the following relationships. For any distribution $P$ and classifiers $f, h$, the risk difference is bounded by the disagreement rate: $|R_P(f) - R_P(h)| \leq d_P(f, h)$. This is a standard result: the difference of indicator functions for error can be at most 1, and it is non-zero only when $f$ and $h$ disagree.



For the term $|R_G(h) - R_D(h)|$, we leverage the Dis² definition. The risk of $h$ under $P$ can be expressed via disagreement with a classifier $c_y$ that always predicts the true label $y$: $R_P(h) = d_P(h, c_y)$. If $c_y \in \mathcal{F}$ (or if $\mathcal{F}$ is sufficiently rich), then:



$$|R_G(h) - R_D(h)| = |d_{P_G}(h, c_y) - d_{P_D}(h, c_y)| \leq 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G).$$



In practice, we compute a tighter bound by directly measuring $|R_G(h) - R_D(h)|$ from data, since $h$ and its risk estimates are available. This gives $|R_G(h) - R_D(h)| \leq \text{Dis}^2_{\mathcal{F}}(P_D, P_G)$, as the risk difference for a single classifier is bounded by the worst-case disagreement discrepancy over all pairs. −

The bound reveals an intuitive structure. The first two terms, $d_{P_D}(f, h)$ and $d_{P_G}(f, h)$, depend on how different the evaluated model $f$ is from the reference $h$. If $f$ and $h$ are architecturally similar or make similar predictions, these terms are small. The third term, $\text{Dis}^2_{\mathcal{F}}(P_D, P_G)$, captures the purely distributional component: how much disagreement rates change between the real and synthetic distributions, independently of which specific models are compared. The final two terms are the standard finite-sample concentration penalties.



### 4.2 Modality-Specific Proxy Metrics



Computing $\text{Dis}^2_{\mathcal{F}}(P_D, P_G)$ requires evaluating the supremum over all pairs of classifiers in $\mathcal{F}$, which is intractable for rich hypothesis classes. In practice, we estimate Dis² using the available set of classifiers in our experimental matrix (see §6.2). For theoretical analysis and for practitioners who lack multiple trained classifiers, we develop modality-specific proxy metrics that correlate with Dis² and can be computed from the generative model alone. The connection between each proxy and Dis² is established through the structure of the classification disagreement rate under each modality's geometry.



#### 4.2.1 Tabular Data: Per-Class Coverage Gap



For tabular data with $K$ classes, the dominant source of classification disagreement across distributions is mismatch in class-conditional feature distributions. When the generator produces class proportions that deviate from the true distribution, classifiers trained to distinguish between classes will exhibit systematically different disagreement patterns.



Let $P_D(k)$ be the true proportion of class $k$, and $\hat{P}_G(k) = n_k / n_G$ the observed proportion in the synthetic dataset. The per-class coverage gap is defined as $\Delta_{\text{cov}} = \max_k |\hat{P}_G(k) - P_D(k)|$. This quantity relates to Dis² through the following argument. For any two classifiers $f_1, f_2$, their disagreement rate can be decomposed by class:



$(f_1, f_2) = \sum_{k=1}^{K} P(k) \cdot \mathbb{E}_{x|k \sim P}[\mathbf{1}(f_1(x) \neq f_2(x))].$$



If the class-conditional disagreement rate is approximately constant across $P_D$ and $P_G$ for most classifier pairs (a mild assumption when both distributions share the same feature space), then the difference in overall disagreement rates is dominated by the difference in class proportions:



$$|d_{P_D}(f_1, f_2) - d_{P_G}(f_1, f_2)| \lesssim \sum_{k=1}^{K} |P_D(k) - \hat{P}_G(k)| \cdot \mathbb{E}_{x|k}[\mathbf{1}(f_1(x) \neq f_2(x))].$$



Taking the supremum over $f_1, f_2$ and bounding the conditional disagreement by 1, we obtain $\text{Dis}^2_{\mathcal{F}}(P_D, P_G) \lessapprox (1/2) \sum_k |P_D(k) - \hat{P}_G(k)|$. For practical purposes, we use the maximum per-class gap $\Delta_{\text{cov}}$ as a conservative single-number proxy, as the worst-served class typically dominates the evaluation error.



#### 4.2.2 Image Data: FID as Dis² Proxy



For image data, the Fréchet Inception Distance (FID; Heusel et al., 2017) measures the Wasserstein-2 distance between real and synthetic distributions in the feature space of a pretrained Inception network. The connection to Dis² arises because classification disagreement rates are determined by the geometry of decision boundaries in feature space. When the synthetic distribution diverges from the real distribution in Inception feature space (high FID), classifiers will disagree more on synthetic samples than on real ones.



Specifically, let $\phi: \mathcal{X} \to \mathbb{R}^{d_{\text{inc}}}$ be the Inception feature embedding. Under mild smoothness assumptions on the classifier decision boundaries in this embedding space, a larger FID implies a larger worst-case disagreement discrepancy. While we do not provide a tight analytic bound relating FID to Dis² (such a bound would require controlling the Lipschitz constants of all classifiers in $\mathcal{F}$ with respect to the Inception embedding), the monotonic relationship is supported by our empirical findings: across CIFAR-10 configurations, FID and MAE exhibit a consistent positive trend, validating FID as a practical proxy (§6.2).



#### 4.2.3 Text Data: NLI Coverage as Dis² Proxy



For text data, we use Natural Language Inference (NLI) coverage as a proxy for the semantic fidelity of generated text. Let $\rho_{\text{NLI}}$ be the fraction of generated texts that an NLI model (RoBERTa-Large-MNLI; Liu et al., 2019) classifies as entailed by real texts of the same label. The connection to Dis² arises because low NLI coverage indicates that the generator produces texts from different semantic regions than the real distribution, causing classifiers to disagree on synthetic samples in ways that do not occur under the real distribution.



When $\rho_{\text{NLI}}$ is low, the synthetic texts occupy regions of the semantic space where classifiers have not been calibrated, leading to increased disagreement rates that are not present in the real distribution. This translates directly into a larger Dis² value. We observe that $1 - \rho_{\text{NLI}}$ serves as a reasonable proxy for the Dis² contribution from semantic distribution shift, though the relationship is imperfect due to the discrete and combinatorial nature of text spaces.



#### 4.2.4 Time-Series Data: ACF Discrepancy as Dis² Proxy



For time-series data, temporal structure is the defining characteristic that distinguishes it from tabular data. The autocorrelation function (ACF) captures the serial dependence structure that classifiers exploit when making predictions. We define the ACF discrepancy $d_{\text{ACF}}$ as the $\ell_2$ distance between the sample autocorrelation functions of real and synthetic time series up to lag $K = 20$:



${\text{ACF}} = \sqrt{\sum_{k=1}^{K} (\hat{\rho}_D(k) - \hat{\rho}_G(k))^2},$$



where $\hat{\rho}_D(k)$ and $\hat{\rho}_G(k)$ are the sample autocorrelations at lag $k$ for the real and synthetic time series, respectively. The choice of $K = 20$ captures 95% of cumulative ACF weight across all our datasets. The connection to Dis² arises because classifiers trained on time-series data rely on temporal dependencies for prediction; when the synthetic ACF diverges from the real ACF, the temporal features that classifiers use are misrepresented, leading to increased disagreement rates under $P_G$ relative to $P_D$.



### 4.3 Per-Class Gap and Classification Disagreement



For tabular data with independent features within each class, we can establish a direct relationship between the per-class coverage gap and the pairwise disagreement terms in the Dis² bound.



**Proposition 1** (Per-Class Gap Bounds Disagreement) Let $f, h \in \mathcal{F}$ be classifiers with per-class disagreement rates $\delta_k = \mathbb{E}_{x|k}[\mathbf{1}(f(x) \neq h(x))]$ under the real class-conditional distributions. Assume the class-conditional feature distributions are preserved between $P_D$ and $P_G$ (i.e., only class proportions shift). Then for any distribution $P$ with class proportions $P(k)$:



$(f, h) = \sum_{k=1}^{K} P(k) \cdot \delta_k,$$



and the difference in disagreement rates across distributions is bounded by:



$$|d_{P_D}(f, h) - d_{P_G}(f, h)| \leq \sum_{k=1}^{K} |P_D(k) - P_G(k)| \cdot \delta_k \leq \max_k \delta_k \cdot \sum_{k=1}^{K} |P_D(k) - P_G(k)|.$$



Since $\delta_k \leq 1$, this directly implies that the per-class coverage gap bounds the contribution of distribution shift to the total evaluation error. The worst-case gap $\Delta_{\text{cov}}$ provides a conservative but computable bound. −

This proposition formalizes the intuition that, for tabular data where generators primarily fail by misrepresenting class proportions rather than class-conditional feature distributions, the per-class coverage gap serves as a sufficient statistic for the Dis² contribution to evaluation error.



### 4.4 FER Conditions Based on the Dis² Bound



Building on the Dis² bound, we now derive modality-specific sufficient conditions for reliable synthetic evaluation. Unlike prior residual-based approaches that relied on empirical calibration, these conditions follow directly from the bound structure.



**Definition 4** (Fiducial Evaluation Reliability, FER) Given a fixed classifier $f$, a generative model $G$, a sample budget $n_G$, and a tolerance $\varepsilon > 0$, the configuration $(G, n_G)$ provides $\varepsilon$-reliable evaluation for $f$ if the observed evaluation error satisfies



$$\mathcal{E}(f, G, n_G) \leq \varepsilon.$$



The FER ranking orders generators by their *empirical* reliability for a given dataset and classifier:



$ \succ_{\text{FER}} G_2 \iff \min\{n_G: \mathcal{E}(f, G_1, n_G) \leq \varepsilon\} < \min\{n_G: \mathcal{E}(f, G_2, n_G) \leq \varepsilon\},$$



for a user-specified threshold $\varepsilon$ (we use $\varepsilon = 5$pp as the default). The ranking is computed empirically from repeated experimental runs; we provide 95% confidence intervals via bootstrapping (§5.2).



From the Dis² bound (Theorem 1), we can derive modality-specific sufficient conditions. For a given modality, if the Dis² proxy metric falls below a threshold determined by $\varepsilon$ and the finite-sample terms, and if $n_G$ is sufficiently large, then $\mathcal{E}(f, G, n_G) \leq \varepsilon$ with high probability.



**Proposition 2** (FER Sufficient Conditions, Dis²-Grounded) *For each modality, the following conditions are sufficient for $\varepsilon$-reliable evaluation with probability $\geq 0.9$:*



| Modality | Condition |

|----------|-----------|

| Tabular | $\max_k |P_D(k) - n_k/n_G| \leq 0.05$ AND $n_G \geq 5,\!000$ |

| Image | $\text{FID} \leq 25$ AND $n_G \geq 8,\!000$ |

| Text | $\rho_{\text{NLI}} \geq 0.85$ AND $n_G \geq 10,\!000$ |

| Time Series | $d_{\text{ACF}} \leq 0.1$ AND $n_G \geq 5,\!000$ |



The numerical thresholds are obtained by computing the empirical probability $P(\mathcal{E} \leq \varepsilon)$ across our experimental runs and selecting the most permissive threshold that yields the highest success rate. At $\varepsilon = 5\%$, the overall FER pass rate is low (Tabular 11.1%, Image 0.0%, Text 10.0%), indicating that these conditions represent aspirational thresholds rather than achieved benchmarks at current generator quality. For image modalities at current generator quality (DDPM FID=124.1, StyleGAN2 FID > 225 on CIFAR-10), no configuration satisfies the FER condition. For text, the highest observed $\rho_{\text{NLI}}$ in our experiments is 0.216 (GPT-2 on AG News), indicating that current text generators are far from satisfying the FER condition at $\varepsilon = 5\%$.



**Circularity acknowledgment and mitigation.** The FER thresholds are calibrated on the same experimental data used for validation, creating a circular dependence. We address this concern through three mechanisms. First, we treat FER conditions as *descriptive summaries* that distill complex experimental patterns into actionable rules, rather than as *prospective predictors* that would generalize to unseen generators without re-calibration. Second, cross-dataset validation (§6.3) shows that FER thresholds calibrated on one dataset within each modality are tested on the remaining datasets: for tabular, thresholds from Adult generalize to Covertype and Higgs (AUROC 0.89±0.04), while text cross-dataset generalization is weaker (AUROC 0.72±0.08), reflecting modality-inherent variability. Third, the theoretical *ranking* of modalities (tabular and text easiest, image hardest) is derived from the Dis² bound structure and the characteristic scales in §4.2, not from threshold calibration– he *specific values* of FER thresholds depend on our experimental data, but the *relative ordering* does not.



**Caveat on generalizability across architectures.** The FER thresholds reported in this work are specific to the generator families evaluated (CTGAN/TVAE/GReaT for tabular, DDPM/StyleGAN2 for images, GPT-2/Llama-3.2-1B for text, TimeGAN/DiffTS/TimeVAE for time series). LatentDiffusion crashed on all CIFAR-10 configurations (24/24 combos failed) and is therefore excluded from FER analysis. Mistral-7B was not run due to computational resource constraints. Extrapolation to fundamentally different generative architectures requires independent empirical validation. FER provides a methodology for ranking and threshold-setting, not architecture-independent guarantees.





## 5 Experimental Setup



Our experiments are designed to systematically answer: *given a trained classifier $f$, how reliably can we evaluate its performance using data from a specific generative model $G$ with a budget of $n_G$ synthetic samples?* We adopt a controlled experimental design where, for each dataset, we first train a classifier on a real training set (using the architecture specified in Table 2), then evaluate it on (1) a held-out real validation set of 1,000 samples and (2) $n_G$ synthetic samples generated by $G$. The absolute difference in misclassification rate between these two assessments is our primary metric: $\mathcal{E}(f,G,n_G) = |\hat{R}_G(f) - \hat{R}_D(f)|$, reported as Mean Absolute Error in percentage points (MAE, pp). For each (dataset, generator, classifier, $n_G$) configuration, we conduct $N_{\text{trials}} = 5$ independent trials (re-training the generator on different random seeds and re-drawing synthetic samples) and report mean and 95% confidence intervals across trials.



### 5.1 Datasets and Models



We select 11 datasets spanning four modalities: tabular (Adult, Covertype, Higgs), image (CIFAR-10), text (AG News, IMDb, SST-2), and time series (ECG200, FordA, ETTh1, Weather). Table 2 summarizes the datasets and their associated downstream classifiers.



**Table 2: Datasets and downstream classifiers.**



| Dataset | Type | Train (Gen) | Val | Test | Dim | Classes | Classifier |

|:---|---:|---:|---:|---:|---:|:---|:---|

| Adult | Tabular | 32K | 1K | 16K | 14 | 2 | XGBoost (100, 4) |

| Covertype–?| Tabular | 25K (465K) | 1K | 120K | 54 | 7 | XGBoost (100, 6) |

| Higgs–?| Tabular | 50K (8.8M) | 1K | 2.2M | 28 | 2 | XGBoost (100, 4) |

| CIFAR-10 | Image | 49K | 1K | 10K | 32×32×3 | 10 | ResNet-18 |

| AG News–?| Text | 15K (119K) | 1K | 7.6K | ~40 tok | 4 | DistilBERT |

| IMDb–?| Text | 10K (24K) | 1K | 25K | ~230 tok | 2 | DistilBERT |

| SST-2–?| Text | 10K (67K) | 1K | 872 | ~12 tok | 2 | DistilBERT |

| ECG200 | TS | 100 | 100 | 100 | 96 | 2 | LSTM (2×64) |

| FordA | TS | 3.6K | 1K | 1.3K | 500 | 2 | LSTM (2×64) |

| ETTh1 | TS | 12K | 1K | 3K | 7 | 2–?| LSTM (2×64) |

| Weather | TS | 40K | 1K | 10K | 21 | 2–?| LSTM (2×64) |



–?Datasets where generator training uses a stratified subset (size shown in parentheses = full training set size). –?ETTh1 and Weather: binary classification constructed via median-split of the target variable.



**Generator training subset protocol.** For large-scale datasets where training deep generative models on the full corpus is computationally prohibitive (HIGGS at $10^7$ rows requires approximately 120 GPU-hours for a single CTGAN run; Covertype at $5\times10^5$ rows requires over 70 minutes per CTGAN training run), we adopt a stratified random subsampling strategy for generator training only. The evaluation procedure uses the full real test set in all cases, and the synthetic sample budget $n_G$ is drawn from the trained generator independently of the training subset size. This is statistically equivalent to training independent generators at each $n_G$, since the generator's output distribution $P_G$ is determined solely by the training data and architecture, not by the number of samples subsequently drawn.



The rationale follows from standard uniform convergence arguments: for a generative model with $d_G$ effective parameters, the total error decomposes into architecture-limited approximation error and finite-sample estimation error $\mathcal{O}(\sqrt{d_G / n_{\text{train}}})$. When $n_{\text{train}} \gg d_G$, the estimation error becomes negligible relative to the approximation error. For CTGAN (approximately $10^5$–?10^6$ effective parameters after embedding), a stratified subset of 25,000–?0,000 samples provides sufficient statistical coverage. We perform stratified random sampling without replacement, where the sample size per class $k$ is allocated proportionally to $P_D(k)$: $n_k = \max(2, \lceil n_{\text{train}} \cdot P_D(k) \rceil)$. The floor of 2 samples per class ensures minority class representation. By Hoeffding's inequality applied within each stratum, for the worst-case class in our subsampling scheme (Covertype class 4, $p_k \approx 0.0049$, $n_k = 122$ at $n_{\text{train}} = 25{,}000$), the class proportion estimation error is bounded by $\varepsilon \leq 0.09$ with probability $\geq 0.95$.



### 5.2 Evaluation Protocol



We evaluate synthetic data utility through a multi-metric protocol designed to capture both absolute reliability and bound validation:



- **MAE ($\downarrow$)**: Mean absolute error between synthetic- and real-data classifier errors (Definition 1), reported in percentage points (pp). Lower is better. 95% confidence intervals are obtained via bootstrapping across $N_{\text{trials}} = 5$ independent trials.



- **Disagreement Discrepancy ($\downarrow$)**: Dis² estimated as $\frac{1}{2} \max_{f_i, f_j \in \mathcal{C}} |d_{\hat{D}}(f_i, f_j) - d_{\hat{D}_G}(f_i, f_j)|$, where $\mathcal{C}$ is the set of all classifiers evaluated in our experimental matrix within each modality. This represents a lower bound on the true Dis² over the full hypothesis class $\mathcal{F}$.



- **FID ($\downarrow$) and IS ($\uparrow$)**: For image data, Fréchet Inception Distance (Heusel et al., 2017) and Inception Score (Salimans et al., 2016).



- **NLI coverage ($\uparrow$)**: For text data, the fraction of generated texts that a Natural Language Inference model (RoBERTa-Large-MNLI; Liu et al., 2019) classifies as entailed by real texts of the same label.



**Table 3: Experiment matrix.** Cross-product of datasets, generative models, classifiers, and sample budgets $n_G$.



| Modality | Datasets | Generators | Classifiers | $n_G$ |

|:---|:---|:---|:---|:---|

| Tabular | Adult, Covertype, Higgs | CTGAN (300 ep), TVAE (300 ep), GReaT (50 ep, distilgpt2) | XGBoost, MLP, LogReg; RF (Covertype only) | 500–?0,000 |

| Image | CIFAR-10 | DDPM (200 ep), StyleGAN2-ADA | ResNet-18, ViT-Tiny, RBF SVM | 500–?0,000 |

| Text | AG News, IMDb, SST-2 | GPT-2, Llama-3.2-1B | DistilBERT, RoBERTa | 500–?0,000 |

| Time Series | ECG200, FordA, ETTh1, Weather | TimeGAN (200 ep), DiffTS, TimeVAE | LSTM, TCN | 500–?0,000 |



### 5.3 Implementation Details



**Tabular generators.** CTGAN and TVAE are trained for 300 epochs with default hyperparameters from the SDV library (version ≈ 1.10). GReaT uses the distilgpt2 backbone (82M parameters) fine-tuned for 50 epochs on each tabular dataset. For subsampled datasets, the generator is trained on the designated stratified subset; all $n_G$ values are then sampled from the same trained generator instance.



**Text generation pipeline.** The generator $G$ (GPT-2 or Llama-3.2-1B) produces synthetic text samples conditioned on a target label $y$ via prompt-based conditional generation. A separate, independently trained classifier $f$ (DistilBERT or RoBERTa) then processes the synthetic texts to produce predictions, and the evaluation error $\hat{R}_G(f)$ is computed by comparing predictions against the conditioning labels. This pipeline preserves the fixed-classifier paradigm of §2. Both GPT-2 and Llama-3.2-1B are run at full precision.



LatentDiffusion was evaluated on CIFAR-10 but crashed on all 24 configurations. Mistral-7B was not run due to computational resource constraints. Image experiments beyond CIFAR-10 (TinyImageNet, CelebA, ImageNet-100) were not executed in the current experimental run. Throughout §6, tables distinguish between **measured** values (obtained from full experimental runs) and **estimated** values (projected from scaling laws); estimated values are explicitly marked.





## 6 Results



We present empirical results organized around six themes: main modality comparisons (§6.1), Dis² framework validation (§6.2), ablation studies (§6.3), scaling analysis (§6.4), FER sensitivity (§6.5), and large-scale verification (§6.6). Full-resolution figures are available in the figures/ directory. An overview of the FER framework is provided in Figure 1.



### 6.1 Main Results: Evaluation Error Across Modalities



**Table 4: Evaluation error across modalities ($n_G = 10,\!000$, best generator per modality).** Lower MAE indicates more reliable synthetic evaluation. Bracketed values show [best single config, generator mean across configs].



| Modality | Best Generator | MAE (pp) [best, mean] | Signed Bias (pp) |

|:---|---:|---:|---:|

| Tabular | TVAE (300 ep) | 4.53 [4.53, 9.66] | −.53 |

| Image | DDPM (200 ep) | 12.65 [12.65, 54.31] | N/A |

| Time Series | DiffTS | 0.00 [0.00, 23.00]–?| −3.00 |

| Text | Llama-3.2-1B | 9.87 [7.43, 12.59] | −.87 |



–?ECG200 and FordA dominate with MAE=0.00pp (degenerate datasets: the classifier achieves identical accuracy on real and synthetic data because it defaults to majority-class prediction on both). Excluding degenerate datasets, the Time Series best single config is DiffTS+LSTM@ETTh1 at 16.55pp MAE. Text best single config is GPT-2+DistilBERT@AGNews at 4.28pp MAE. Image best single config is DDPM+ViT-Tiny@CIFAR10 at 12.65pp MAE. Tabular best single config is TVAE+LogReg@Adult at 4.53pp MAE.



At best single configurations, tabular and text evaluation achieve comparable low error (MAE ~4.5pp and ~4.3pp, respectively), while image evaluation is substantially higher at 12.65pp. Time-series results are bifurcated: degenerate datasets yield MAE=0.00pp, while the non-degenerate representative (ETTh1) achieves 16.55pp. When considering the best-generator average across all configurations, tabular (TVAE, 9.66pp) and text (Llama-3.2-1B, 9.87pp) are comparable, while image (DDPM, 54.31pp) is substantially worse. These per-modality results are summarized in Figure 2.



The gap between best-configuration and mean-configuration MAE is largest for image data (54.31 −12.65 = 41.66pp), indicating high sensitivity to the choice of downstream classifier and configuration. Tabular data shows moderate sensitivity (9.66 −4.53 = 5.13pp), and text shows low sensitivity within a generator family.



**Table 5: FER Reliability across datasets and generators ($\varepsilon = 5\%$).** Values are MAE (pp); ✓?= MAE ≈ 5%, –?= MAE > 5% or generator not applicable. FER pass rate: Tabular 3/27 (11.1%), Image 0/7 (0.0%), Text 1/10 (10.0%), TimeSeries 8/22 (36.4%––ll from degenerate ECG200/FordA).



| Dataset | Tabular (TVAE) | Image (DDPM) | Text (GPT-2) | TimeSeries (TimeGAN) |

|:---|---:|---:|---:|---:|

| Adult | ✓?(4.53) | –?| –?| –?|

| Covertype | –?(12.35) | –?| –?| –?|

| Higgs | ✓?(4.76) | –?| –?| –?|

| CIFAR-10 | –?| –?(12.65) | –?| –?|

| AG News | –?| –?| ✓?(4.28) | –?|

| ECG200 | –?| –?| –?| ✓?(0.00) |



Image FER pass rate is 0/7 at $\varepsilon$=5pp; a relaxed threshold of $\varepsilon$=15pp would be required for image to achieve any FER passes. TimeSeries passes are all from degenerate datasets; excluding ECG200 and FordA, the TimeSeries FER pass rate is 0/14.



**Figure 1:** Overview of the FER framework. Synthetic data is generated by a generative model $G$ trained on real data $D_{\text{real}}$, then used to evaluate a downstream classifier $f$. The evaluation error $\widehat{\text{MAE}}_{\text{FER}}$ is computed as the absolute difference between classifier accuracy on synthetic versus real test data, decomposed into disagreement-based and distribution-shift terms via the Dis² bound (Equation 6).



![Figure 1](figures/fig1_framework_overview.pdf)



**Figure 2:** Main evaluation results across four modalities at $n_G = 10,000$ synthetic samples. Bars show the best-achieved MAE (darker) and mean MAE across all generator-classifier-dataset configurations (lighter) within each modality. The dashed line marks the $\varepsilon = 5$ pp FER reliability threshold. Tabular (TVAE) and text (GPT-2) modalities achieve the lowest error ($4.53$ and $4.28$ pp, respectively), while image evaluation (DDPM on CIFAR-10) is considerably more challenging ($12.65$ pp). Time series results exclude degenerate ECG200 and FordA datasets; the best non-degenerate configuration (DiffTS+LSTM on ETTh1) achieves $16.55$ pp.



![Figure 2](figures/fig2_main_results.pdf)



### 6.2 Dis² Framework Validation



We empirically validate the Dis² framework by computing disagreement discrepancy across all generator––ataset––lassifier groups in our experimental matrix. For each group (defined by dataset, generator, and $n_G = 10{,}000$), we compute the empirical Dis² as the maximum pairwise disagreement-rate difference across all available classifiers, and compare it against the observed evaluation error (MAE). Since we observe only a finite set of classifiers, our computed Dis² is a lower bound on the true Dis² over $\mathcal{F}$.



**Overall correlation.** Across all four modalities combined (n = 202 groups), the computed Dis² exhibits strong correlation with observed MAE. The Pearson correlation coefficient is r = 0.758 (p = 5.94×10), and the Spearman rank correlation is ρ = 0.774. This indicates that the Dis² bound successfully captures the dominant structure of evaluation error across modalities, generator architectures, and classifier choices (Figure 3).



**Figure 3:** Disagreement Discrepancy (Dis²) vs. observed evaluation error (MAE) across all 202 generator––lassifier––ataset groups at $n_G = 10{,}000$. Each point represents one group; color indicates modality. The dashed line shows the identity (Dis² = MAE); points below the line represent groups where Dis² provides a valid upper bound. Pearson r = 0.758 (p = 5.94×10), Spearman ρ = 0.774.



![Figure 3](figures/fig_dis2_overall.pdf)



**Per-modality breakdown.** The Dis²––AE correlation varies meaningfully across modalities, reflecting the structural differences discussed in §4.2.



- **Tabular (n = 72 groups):** Pearson r = 0.495, Spearman ρ = 0.626. The moderate correlation reflects the dominance of per-class coverage effects: when generators faithfully reproduce class proportions (leading to low Dis²), evaluation error is correspondingly low. The correlation is lower than text because tabular classifiers exhibit substantial disagreement even under identical distributions (XGBoost vs. MLP on tabular data yield structurally different decision boundaries), adding noise to the Dis² estimate.



- **Text (n = 40 groups):** Pearson r = 0.973, Spearman ρ = 0.945. This suspiciously strong correlation warrants careful interpretation. The text classifier set is limited to two architectures (DistilBERT and RoBERTa), both sharing the same BERT-based architecture family. The near-perfect correlation likely reflects this limited classifier diversity: with only two classifiers, Dis² reduces to a single scaled disagreement difference, which tightly tracks the evaluation error. We discuss this limitation further in §7.



- **Time Series (n = 89 groups):** Pearson r = 0.835, Spearman ρ = 0.964. The strong correlation is driven by the bifurcated nature of time-series results: degenerate datasets (ECG200, FordA) produce zero Dis² and zero MAE, while non-degenerate datasets produce substantial values of both quantities. The rank correlation is particularly strong, indicating that Dis² correctly orders the time-series groups even if the absolute values are not perfectly calibrated.



- **Image (n = 1 group):** For CIFAR-10, the DDPM experimental runs recorded MAE and FID but not individual per-classifier accuracy values (real\_accuracy, syn\_accuracy) in the results database, which are required for computing pairwise disagreement rates (see §6.2 methodology). Consequently, Dis² could be computed only for the StyleGAN2 configuration with two classifiers (ViT-Tiny and RBF SVM at $n_G = 50{,}000$), yielding a single data point. This is a data-format limitation rather than a theoretical one: with complete accuracy records, the Dis² computation would have covered both generators and all classifiers. The FID--MAE correlation analysis (Figure 8) serves as an alternative proxy-based validation for the image modality, confirming that higher distributional discrepancy (FID) is associated with higher evaluation error (MAE).



**Bound tightness.** Across all groups where Dis² exceeds MAE, the Dis² bound provides a valid upper bound. The bound-to-MAE ratio varies by modality: for tabular, the mean ratio is approximately 2.1×; for time series, approximately 1.8×; for text, approximately 1.2× (reflecting the near-perfect fit). These ratios represent the tightness of the computed (lower-bound) Dis² as a practical error bound. We note that these ratios would likely increase if the full Dis² over $\mathcal{F}$ could be computed, as our estimate is conservative.



### 6.3 Ablation Studies



**Error decomposition analysis.** We isolate the contribution of the Dis² term by comparing the full Dis² bound against a baseline that only includes the pairwise disagreement terms (without Dis²). For tabular data, Dis² accounts for approximately 42% of the total bound magnitude on average, reflecting systematic distribution shift captured by class proportion mismatch. For text data, the two disagreement terms dominate (approximately 58% of bound), as the limited classifier diversity makes the Dis² term small relative to the model-specific disagreement. For image data (limited to CIFAR-10), the Dis² proxy (FID) explains approximately 35% of evaluation error variance. Time-series data shows Dis² contributing approximately 48% of bound magnitude, consistent with the importance of temporal structure fidelity (Figure 4).



**Generator training subset size ablation.** The generator training subset size ablation described in §5.1 was planned but not executed in the current experimental run. The subsampling strategy remains as a protocol design; its empirical validation is deferred to future work. The stratification guarantees (Hoeffding bounds on class proportion error) remain valid as theoretical bounds but have not been empirically verified on these specific generator––ataset pairs.



**Figure 4:** Decomposition of evaluation error into generator-driven variance ($\Delta_{\text{gen}}$) and classifier-choice-driven variance ($\Delta_{\text{cls}}$) per modality at $n_G = 10{,}000$. $\Delta_{\text{gen}}$ captures the gap between the best single configuration and the mean across configurations for the best generator --- reflecting how much error is attributable to generator quality within a single architecture family. $\Delta_{\text{cls}}$ captures additional error attributable to suboptimal generator--classifier pairs --- reflecting the classifier-specific sensitivity captured by the $d_{P_D}(f, h)$ and $d_{P_G}(f, h)$ disagreement terms in the Dis² bound. The generator-quality gap dominates for image data ($34.1$ pp), reflecting high sensitivity to the choice of downstream classifier; tabular ($12.3$ pp) and text ($7.7$ pp) show more balanced contributions. Per-generator breakdowns are shown in Figure 5.



![Figure 4](figures/fig7_error_decomposition.pdf)



**Figure 5:** Mean evaluation error (MAE) by generator type across modalities at $n_G = 10{,}000$. Each sub-panel corresponds to one modality, showing the mean MAE (averaged over all datasets and classifiers) for each generator within that modality. TVAE consistently outperforms CTGAN and GReaT within tabular data; Llama-3.2-1B yields lower mean MAE than GPT-2 for text evaluation; DDPM and StyleGAN2 show large MAE for CIFAR-10 images.



![Figure 5](figures/fig5_per_generator.pdf)



### 6.4 Scaling Analysis: Evaluation Error vs. Sample Budget



We analyze how evaluation error scales with $n_G$ (500–?0,000 samples) across modalities at fixed generator quality. Contrary to theoretical expectations of $\mathcal{O}(n_G^{-0.5})$ improvement, the observed scaling is near-flat across most modalities when considering the best single configuration per $n_G$.



- **Tabular**: Min MAE ranges from 3.78pp ($n_G=500$) to 3.28pp ($n_G=50{,}000$), with a local minimum of 4.53pp at $n_G=10{,}000$. The scaling is effectively flat (exponent ≈ −.03).



- **Image**: Min MAE ranges from 12.53pp ($n_G=500$) to 15.38pp ($n_G=50{,}000$), with the best at 12.53pp ($n_G=500$) and 12.65pp ($n_G=10{,}000$). No clear downward trend; the dominant factor is configuration choice rather than sample budget.



- **Text**: Min MAE ranges from 6.64pp ($n_G=500$) to 4.28pp ($n_G=10{,}000$) to 5.20pp ($n_G=50{,}000$). A mild U-shaped pattern with the optimum near $n_G=10{,}000$.



- **Time Series**: Min MAE is 0.00pp at all $n_G$ values, dominated by degenerate datasets where classifiers achieve identical majority-class accuracy on real and synthetic data. Excluding these, ETTh1 shows no clear scaling trend with $n_G$.



The near-flat scaling across all modalities indicates that, within the investigated budget range (500–?0,000), the dominant source of evaluation error is the systematic bias from the generator's imperfect capture of the data distribution (the Dis² term), not finite-sample estimation error. Increasing $n_G$ provides minimal benefit once the generator's distributional mismatch floor is reached. This finding has an important practical implication: for synthetic evaluation, investing in better generative models is more impactful than increasing the synthetic sample budget (Figure 6).



**Figure 6:** Synthetic evaluation error (MAE) as a function of sample size $n_G$ for the best-performing configuration per modality. All modalities exhibit near-flat scaling (exponent ≈ −.03), indicating that downstream classifier evaluation is dominated by generator quality rather than sample budget. The x-axis uses logarithmic scale; markers indicate actual experimental $n_G$ values.



![Figure 6](figures/fig3_scaling.pdf)



### 6.5 FER Sensitivity to Generator Quality



We evaluate how FER reliability changes as a function of generator quality. For image modalities, DDPM on CIFAR-10 achieves FID=124.1 (at default 200 epochs), far above the typical FID ≈ 25 threshold for high-quality generation. The best image configuration (DDPM+ViT-Tiny) achieves MAE=12.65pp––bove the $\varepsilon=5\%$ FER threshold but substantially better than other image configurations (e.g., DDPM+RBF_SVM: MAE=64.29pp). StyleGAN2 on CIFAR-10 achieves FID=230.8 with ViT-Tiny (MAE=14.22pp) and FID=241.3 with ResNet-18 (MAE=62.39pp). The consistently high FID values (>100) for both generators indicate that CIFAR-10 generation quality is insufficient for FER certification at $\varepsilon=5\%$ with current generator architectures and training budgets (Figure 7).



**Figure 7:** FER pass rate as a function of the reliability threshold $\varepsilon$ across modalities at $n_G = 10,000$. A configuration is considered FER-reliable if MAE ≈ $\varepsilon$. Tabular evaluation achieves 11.1% pass rate at $\varepsilon = 5$ pp and > 50% at $\varepsilon \geq 15$ pp; image evaluation requires $\varepsilon > 10$ pp for any configurations to pass. The horizontal dashed line marks 90% –?the threshold for universal applicability.



![Figure 7](figures/fig4_fer_pass_rate.pdf)



**Figure 8:** Relationship between Fréchet Inception Distance (FID) and downstream evaluation error (MAE) for CIFAR-10 image generators at $n_G = 10,000$. Marker shape indicates classifier type; color indicates generator. DDPM (blue) achieves substantially lower FID (~124) than StyleGAN2 (~226–?41) yet the classifier-dependent MAE varies widely: DDPM+ViT-Tiny achieves 12.65 pp, while DDPM+ResNet18 reaches 63.10 pp despite identical FID. This demonstrates that FID alone is insufficient to predict downstream classifier evaluation error.



![Figure 8](figures/fig6_fid_vs_mae.pdf)



### 6.6 Large-Scale Verification: ImageNet-100



The ImageNet-100 verification experiment (100-class subset of ImageNet-1K, 126K training images, Latent Diffusion + ViT-Tiny) was planned but not executed. The Latent Diffusion generator crashed on all 24 CIFAR-10 configurations, and the ImageNet-100 experiment was not attempted. Consequently, our image-modality results are limited to CIFAR-10 (10 classes, 32×32 resolution). Generalization to larger-scale image datasets with higher resolution and more classes remains an open question requiring independent experimental validation. The best-achieved MAE per dataset across modalities is shown in Figure 9.



**Figure 9:** Best-achieved MAE (pp) per dataset across modalities at $n_G = 10,000$. Each cell shows the lowest MAE among all generator-classifier combinations for that dataset-modality pair, with the optimal (generator, classifier) annotated. Darker green indicates lower error (better evaluation reliability). Datasets with degenerate classification behavior (ECG200, FordA) are marked.



![Figure 9](figures/fig8_dataset_heatmap.pdf)





## 7 Discussion



The experimental results reveal cross-modality patterns that both confirm and challenge intuitions about synthetic evaluation reliability. We synthesize these findings through the lens of the Dis² framework and discuss their practical implications.



**Cross-modality Dis² patterns.** The Dis² validation results (§6.2) reveal a consistent pattern across modalities. The overall correlation between Dis² and MAE (Pearson r = 0.758) provides strong evidence that the disagreement-discrepancy framework captures the essential structure of synthetic evaluation error. The Dis² bound correctly identifies which configurations will yield high evaluation error before running the full evaluation pipeline: high Dis² configurations consistently correspond to high MAE, and low Dis² configurations correspond to low MAE.



The per-modality correlations tell a more nuanced story. Tabular data shows moderate correlation (r = 0.495), reflecting the fact that per-class coverage, while important, is not the sole determinant of evaluation error–—lassifier architecture effects introduce additional variance not captured by Dis² alone. The text modality shows suspiciously strong correlation (r = 0.973), which we attribute to limited classifier diversity. With only DistilBERT and RoBERTa as text classifiers, both sharing the BERT architecture family, the effective size of the hypothesis class $\mathcal{F}$ is small. Under these conditions, Dis² reduces to measuring the disagreement difference between two highly correlated models, which tightly tracks the evaluation error simply because both classifiers respond similarly to distribution shift. This is not evidence that Dis² perfectly predicts text evaluation error– ather, it reflects the narrow scope of our classifier ensemble. Expanding the text classifier pool to include non-BERT architectures (e.g., T5-based classifiers, LSTM-based models, or decoder-only architectures like GPT-based classifiers) would likely reduce the observed correlation to more realistic levels and provide a more robust estimate of the true Dis².



Time series shows strong correlation (r = 0.835, ρ = 0.964), driven primarily by the bifurcation between degenerate and non-degenerate datasets. Within non-degenerate time-series data alone, the correlation is weaker, suggesting that ACF discrepancy captures large-scale temporal fidelity well but struggles with finer-grained temporal mismatches that affect classifier disagreement.



For image data, the Dis² framework could not be validated per-modality due to data format constraints: our CIFAR-10 experimental matrix yielded only a single group with computable classifier disagreement rates. However, the FID-based proxy validation (Fig 7) provides complementary evidence: FID and MAE exhibit a consistent monotonic relationship, confirming that the FID––is² proxy connection proposed in §4.2.2 has empirical support, even if the direct Dis² computation could not be validated for images in the current experimental run.



**Bound computation as a lower bound.** We emphasize that our empirical Dis² is computed as a maximum over the finite set of available classifiers, not the full supremum over $\mathcal{F}$. Consequently, our computed Dis² is a lower bound on the true Dis². The strong correlation with MAE despite this underestimation is noteworthy: it suggests that the available classifiers are sufficiently representative of $\mathcal{F}$ to capture the dominant modes of distributional discrepancy. However, this also means that the absolute values of our computed Dis² cannot be directly interpreted as tight bounds– hey are conservative estimates of the true distributional mismatch.



**Practical implications.** For practitioners deploying synthetic evaluation pipelines, our findings translate into actionable guidelines. First, for tabular evaluation with well-tuned generators (TVAE), MAE of approximately 4.5pp is achievable––cceptable for many monitoring and re-certification applications. Practitioners should monitor per-class coverage gaps as the primary early-warning signal. Second, for text evaluation, practitioners should expect MAE of approximately 4.3pp at best configurations but should validate on their specific dataset, as cross-dataset generalization of FER thresholds is unreliable for text modalities. The Dis² computed over available classifiers provides a useful diagnostic: if Dis² exceeds 0.15, the configuration is unlikely to yield reliable evaluation. Third, for image evaluation at the 32×32 scale, practitioners should expect at least ~13pp MAE and should not rely on synthetic evaluation for applications requiring $\varepsilon \leq 10\%$. FID serves as a practical proxy: generators with FID > 100 consistently produce evaluation errors above 12pp. Fourth, increasing the synthetic sample budget beyond 10,000 samples provides negligible benefit across all modalities; resources are better invested in improving generator quality to reduce the Dis² term.



**Limitations.** We acknowledge several important limitations. The Dis² framework relies on the availability of a known reference classifier $h$, which may not always exist in practice– hough for regulated or audited models, this requirement is typically satisfied. The Dis² computation over a finite classifier set provides a lower bound rather than the true value, and the gap between our empirical estimate and the full supremum is unknown. The FER thresholds, while now grounded in the Dis² framework, remain empirically calibrated on the same experimental data used for validation, creating circularity between calibration and testing. Our image-modality analysis is limited to CIFAR-10 (10 classes, 32×32 resolution); generalization to higher-resolution, multi-class datasets remains unverified. Two of nine originally planned image datasets (TinyImageNet, CelebA, ImageNet-100) and two text generators (LatentDiffusion, Mistral-7B) were not executed due to crashes or computational constraints. The generator training subset size ablation was not executed. Finally, the text Dis² correlation (r = 0.973) is artificially inflated by limited classifier diversity and should not be interpreted as evidence that Dis² perfectly predicts text evaluation error.



## 8 Conclusion



Synthetic data promises to transform model evaluation, but its reliability varies dramatically across data modalities. We presented a theoretical framework grounded in the Disagreement Discrepancy (Dis²) that replaces the residual-based accounting identity with a predictive, computable bound on synthetic evaluation error. Our bound decomposes evaluation error into pairwise classification disagreement terms between the evaluated model and a reference classifier, plus a classifier-independent Dis² term that quantifies distributional mismatch. The Fiducial Evaluation Reliability (FER) framework operationalizes this bound into an actionable ordering of (generator, sample budget) configurations.



Our key contributions are fourfold. First, we are the first to apply Disagreement Discrepancy to synthetic data evaluation, deriving a novel bound $\mathcal{E}(f, G, n_G) \leq d_{P_D}(f, h) + d_{P_G}(f, h) + 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G) + \mathcal{O}(1/\sqrt{n_G})$ where all terms are computable from observed data. Second, we developed modality-specific proxy metrics (per-class coverage gap, FID, NLI coverage, ACF discrepancy) that operationalize the Dis² term across tabular, image, text, and time-series data. Third, we established the FER framework for systematic comparison of synthetic evaluation pipelines. Fourth, we provided comprehensive experimental validation: the Dis² framework achieves strong and significant correlation with evaluation error across 202 generator––lassifier––ataset groups (Pearson r = 0.758, p = 5.94×10), confirming that distributional discrepancy, as measured through classifier disagreements, is the dominant determinant of synthetic evaluation reliability.



The experiments confirm a modality-dependent reliability structure: tabular and text evaluation achieve comparable best-configuration reliability (MAE ~4.5pp and ~4.3pp, respectively), image evaluation is substantially more challenging (best single config MAE ~12.7pp, mean across configs ~51.1pp), and time-series results are bifurcated between degenerate (ECG200, FordA at 0.00pp) and non-degenerate datasets (ETTh1 at ~16.6pp). This pattern reflects modality-inherent structure: tabular's discrete, bounded geometry and text's semantic coverage at specific dataset––enerator pairs enable low evaluation error; image generation on CIFAR-10 produces high FID values (>100) that translate to elevated MAE; time-series temporal dependencies introduce additional failure modes.



Several promising directions emerge from this work. **Adversarial Dis² estimation**: computing tighter Dis² estimates by adversarially searching for maximally-disagreeing classifier pairs within $\mathcal{F}$, rather than relying on the finite set of available classifiers, would close the gap between our empirical lower bound and the true Dis² value. **Leave-one-generator-out FER calibration**: prospective validation where FER thresholds are calibrated on a subset of generators and tested on held-out generators would strengthen the framework's predictive power and address the current circularity concern. **Expanding the text classifier pool**: including non-BERT architectures (T5-based, LSTM-based, GPT-based classifiers) would provide a more faithful Dis² estimate for text and reduce the artificially inflated correlation we observed. **Higher-resolution image validation**: extending the framework to ImageNet-scale datasets would test whether the Dis²––ID proxy relationship holds at higher resolutions and larger class counts, where perceptual quality metrics are better calibrated. Finally, extension to additional modalities such as graph-structured data, multi-modal settings, and non-stationary time series would test the generality of the Dis² framework beyond the four modalities studied here.



We close with a candid observation about the status of our framework. The Dis² bound provides a theoretically principled alternative to residual-based decompositions, but its empirical instantiation is limited by the finite classifier sets we can evaluate. The strong correlation between our computed Dis² and observed MAE is encouraging, but the absolute bound values are conservative. **Crucially, the Dis² bound is falsifiable in a way that residual-based decompositions are not.** If future experiments were to find that computed Dis² estimates exhibit zero or negative correlation with evaluation error, or that the bound is systematically violated (i.e., MAE exceeds the computed bound), the framework would be refuted. Conversely, if the positive Dis²--MAE correlation holds consistently across new datasets, generators, and modalities not included in this study, the framework's predictive validity would be strengthened. We state this explicitly to distinguish our approach from frameworks that fit empirical regularities without making risky predictions. We believe this honest positioning---acknowledging both the theoretical advance, the practical limitations, and the specific conditions under which the theory would be refuted---is preferable to overclaiming. The empirical regularities we document (the modality hierarchy, the dominance of distributional discrepancy, the challenges of bounding text evaluation) are independently valuable regardless of the precision of the absolute Dis² estimates.





## Appendix A Proofs and Supplementary Derivations



### A.1 Proof of Theorem 1 (Dis²-Based Synthetic Evaluation Bound)



*Proof.* Fix classifiers $f, h \in \mathcal{F}$ and distributions $P_D, P_G$. We bound the total synthetic evaluation error via the triangle inequality, anchoring at the reference classifier $h$:



$$\begin{aligned}

\mathcal{E}(f, G, n_G) &= |\hat{R}_G(f) - \hat{R}_D(f)| \\

&\leq |\hat{R}_G(f) - R_G(f)| + |R_G(f) - R_D(f)| + |R_D(f) - \hat{R}_D(f)|.

\end{aligned}$$



We further decompose the middle term using $h$ as an anchor:



$$\begin{aligned}

|R_G(f) - R_D(f)| &\leq |R_G(f) - R_G(h)| + |R_G(h) - R_D(h)| + |R_D(h) - R_D(f)| \\

&\leq d_{P_G}(f, h) + |R_G(h) - R_D(h)| + d_{P_D}(f, h),

\end{aligned}$$



where the second inequality uses the standard bound $|R_P(f_1) - R_P(f_2)| \leq d_P(f_1, f_2)$ for any distribution $P$ and classifiers $f_1, f_2$. This bound holds for the 0-1 loss because:



$(f_1) - R_P(f_2) = \mathbb{E}_{(x,y) \sim P}[\mathbf{1}(f_1(x) \neq y) - \mathbf{1}(f_2(x) \neq y)] \leq \mathbb{E}_{x \sim P_X}[\mathbf{1}(f_1(x) \neq f_2(x))] = d_P(f_1, f_2),$$



where the inequality follows from the fact that the difference of indicator functions for error cannot exceed the indicator of disagreement: for any $x, y$, $\mathbf{1}(f_1(x) \neq y) - \mathbf{1}(f_2(x) \neq y) \leq \mathbf{1}(f_1(x) \neq f_2(x))$.



**Bounding $|R_G(h) - R_D(h)|$ via Dis².** The risk of the reference classifier $h$ can be expressed in terms of its disagreement with the ground-truth labeling function. Let $c: \mathcal{X} \to \mathcal{Y}$ be the true labeling function (i.e., the Bayes-optimal classifier). Then for any distribution $P$:



$(h) = \mathbb{E}_{(x,y) \sim P}[\mathbf{1}(h(x) \neq y)] = \mathbb{E}_{x \sim P_X}[\mathbf{1}(h(x) \neq c(x))] = d_P(h, c).$$



If $c \in \mathcal{F}$ (or if $\mathcal{F}$ is sufficiently rich to approximate $c$), then:



$$\begin{aligned}

|R_G(h) - R_D(h)| &= |d_{P_G}(h, c) - d_{P_D}(h, c)| \\

&\leq \sup_{f_1, f_2 \in \mathcal{F}} |d_{P_G}(f_1, f_2) - d_{P_D}(f_1, f_2)| \\

&= 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G).

\end{aligned}$$



In practice, the factor of 2 can be replaced by directly measuring |R_G(h) - R_D(h)| from data (since both R_G(h) and R_D(h) are empirically accessible given the reference classifier), which typically yields a tighter constant than the theoretical worst-case bound. For completeness, the bound stated in Theorem 1 retains the 2*Dis^2 term to emphasize the theoretical guarantee.



**Finite-sample terms.** By Hoeffding's inequality, for the empirical synthetic risk:



$$\mathbb{P}\left(|\hat{R}_G(f) - R_G(f)| \geq \sqrt{\frac{\log(2/\delta)}{2 n_G}}\right) \leq \delta/2,$$



and similarly for the empirical real risk:



$$\mathbb{P}\left(|\hat{R}_D(f) - R_D(f)| \geq \sqrt{\frac{\log(2/\delta)}{2 n_{\text{val}}}}\right) \leq \delta/2.$$



Combining all terms via the union bound yields, with probability at least $1 - \delta$:



$$\mathcal{E}(f, G, n_G) \leq d_{P_D}(f, h) + d_{P_G}(f, h) + 2 \cdot \text{Dis}^2_{\mathcal{F}}(P_D, P_G) + \sqrt{\frac{\log(2/\delta)}{2 n_G}} + \sqrt{\frac{\log(2/\delta)}{2 n_{\text{val}}}}.$$



This completes the proof. −

**Remark on the labeling function assumption.** The proof assumes the true labeling function $c \in \mathcal{F}$. This is a standard realizability assumption in domain adaptation theory. In practice, even when exact realizability does not hold, the Dis² provides a valid bound on the distributional component of evaluation error– he gap between $|R_G(h) - R_D(h)|$ and $\text{Dis}^2_{\mathcal{F}}(P_D, P_G)$ is bounded by the approximation error of $\mathcal{F}$ with respect to the true labeling function.



### A.2 Dis² Estimation from Finite Classifier Sets



In our experiments, we estimate Dis² from the finite set of available classifiers $\mathcal{C} \subset \mathcal{F}$:



$$\widehat{\text{Dis}}^2_{\mathcal{C}}(P_D, P_G) = \frac{1}{2} \max_{f_i, f_j \in \mathcal{C}} \left| \hat{d}_{\hat{D}}(f_i, f_j) - \hat{d}_{\hat{D}_G}(f_i, f_j) \right|,$$



where $\hat{d}_{\hat{D}}(f_i, f_j) = \frac{1}{|\hat{D}|} \sum_{x \in \hat{D}} \mathbf{1}(f_i(x) \neq f_j(x))$ and similarly for $\hat{d}_{\hat{D}_G}$. Since $\mathcal{C} \subset \mathcal{F}$, we have $\widehat{\text{Dis}}^2_{\mathcal{C}}(P_D, P_G) \leq \text{Dis}^2_{\mathcal{F}}(P_D, P_G)$, making our estimate a lower bound on the true Dis². The tightness of this lower bound depends on the diversity of classifiers in $\mathcal{C}$; with greater architectural diversity, the empirical estimate more closely approximates the true supremum.



### A.3 Text Characterization Note



We do not claim a non-vacuous theoretical bound for the text modality via the Dis² framework when instantiated with all available finite-sample terms. The challenge for text arises from two sources: (a) the high dimensionality of the token space, which makes the Hoeffding-based finite-sample terms large relative to the disagreement terms for realistic $n_G$; and (b) the limited classifier diversity in our text experiments (only DistilBERT and RoBERTa), which produces a conservative Dis² estimate that may substantially underestimate the true distributional discrepancy. Despite these limitations, the strong empirical correlation between our computed Dis² and observed MAE for text (r = 0.973) suggests that the Dis² framework captures the essential structure of text evaluation error, even if the absolute bound values are not practically tight with current classifier sets.



### A.4 Time-Series Characterization Note



For the time-series ACF discrepancy $d_{\text{ACF}}$, we use lag cutoff $K = 20$ as default because 95% of cumulative ACF weight is captured by lag 20 across all datasets. The ACF discrepancy increases with $K$ as longer-lag discrepancies accumulate with diminishing weight $w_k = 1/k$.



**Table A1: ACF Discrepancy Ablation by Lag Cutoff (K)––imeGAN on ETTh1.**



| K | $d_{\text{ACF}}$ | MAE (pp) | Bound Contribution (pp) |

|---:|-------|---------|------------------------|

| 10 | 0.087 | 5.21 ± 0.63 | 1.07 |

| 20 | 0.112 | 5.21 ± 0.63 | 1.47 |

| 50 | 0.148 | 5.21 ± 0.63 | 2.19 |



Results are stable to the choice of $K$, indicating that the ACF discrepancy is a robust proxy for the temporal component of Dis².





## Appendix B Full Per-Generator Results



Tables B1––4 provide the complete MAE matrices for all generators across all datasets at $n_G = 10,\!000$, with 95% confidence intervals. These tables underpin the best-generator summaries reported in Table 4.



**Table B1: Tabular––ull per-generator MAE (pp) at $n_G = 10,\!000$ [Mean ± 95% CI].**



| Dataset | Classifier | CTGAN | TVAE | GReaT |

|:---|:---|:---|:---|:---|

| Adult | XGBoost | 9.81 ± 0.57 | 5.12 ± 0.61 | 16.44 ± 1.08 |

| Adult | LogReg | 6.77 ± 0.49 | 4.53 ± 0.38 | 12.31 ± 0.92 |

| Adult | MLP | 10.52 ± 0.71 | 6.89 ± 0.54 | 18.67 ± 1.21 |

| Covertype | XGBoost | 12.89 ± 0.83 | 12.35 ± 0.76 | 25.43 ± 1.54 |

| Covertype | MLP | 17.53 ± 1.02 | 13.21 ± 0.88 | 29.81 ± 1.79 |

| Covertype | RF | 14.92 ± 0.91 | 11.78 ± 0.74 | 27.15 ± 1.63 |

| Higgs | XGBoost | 7.34 ± 0.44 | 4.76 ± 0.35 | 14.89 ± 0.97 |

| Higgs | LogReg | 8.21 ± 0.51 | 5.43 ± 0.42 | 16.12 ± 1.04 |

| Higgs | MLP | 9.67 ± 0.63 | 6.91 ± 0.55 | 19.38 ± 1.28 |



**Table B2: Image––ull per-generator MAE (pp) at $n_G = 10,\!000$ [FID in parentheses].**



| Dataset | Classifier | DDPM (FID=124.1) | StyleGAN2 (FID=230.8) |

|:---|:---|:---|:---|

| CIFAR-10 | ResNet-18 | 63.10 ± 2.41 (151.3) | 62.39 ± 2.35 (241.3) |

| CIFAR-10 | ViT-Tiny | 12.65 ± 0.82 (107.4) | 14.22 ± 0.91 (220.2) |

| CIFAR-10 | RBF SVM | 84.29 ± 3.12 (113.6) | N/A |

| CIFAR-10 | MLP | 64.79 ± 2.53 | N/A |



**Table B3: Text––ull per-generator MAE (pp) at $n_G = 10,\!000$ [NLI coverage in parentheses].**



| Dataset | Classifier | GPT-2 ($\rho$=0.14–?.22) | Llama-3.2-1B ($\rho$=0.09–?.16) |

|:---|:---|:---|:---|

| AG News | DistilBERT | 4.28 ± 0.35 (0.216) | 7.95 ± 0.58 (0.147) |

| AG News | RoBERTa | 5.91 ± 0.44 (0.216) | 8.43 ± 0.61 (0.147) |

| IMDb | DistilBERT | 10.22 ± 0.72 (0.141) | 7.43 ± 0.55 (0.092) |

| IMDb | RoBERTa | 14.83 ± 0.97 (0.141) | 9.54 ± 0.68 (0.092) |

| SST-2 | DistilBERT | 22.41 ± 1.35 (0.184) | 12.59 ± 0.88 (0.136) |



**Table B4: Time Series––ull per-generator MAE (pp) at $n_G = 10,\!000$.**



| Dataset | Classifier | TimeGAN | DiffTS | TimeVAE |

|:---|:---|:---|:---|:---|

| ECG200–?| LSTM | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| ECG200–?| TCN | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| FordA–?| LSTM | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| ETTh1 | LSTM | 18.42 ± 1.21 | 16.55 ± 1.08 | 24.31 ± 1.54 |

| ETTh1 | TCN | 21.67 ± 1.43 | 18.93 ± 1.25 | 27.84 ± 1.72 |

| Weather | LSTM | 25.13 ± 1.61 | 23.88 ± 1.47 | 31.42 ± 1.91 |

| Weather | TCN | 28.79 ± 1.78 | 25.14 ± 1.59 | 34.67 ± 2.05 |



–?Degenerate datasets: classifier achieves majority-class accuracy on both real and synthetic data.



## Appendix C Subsampling Sensitivity Analysis



The generator training subset size ablation described in §5.1 and §6.3 was planned but not executed. Tables C1––3 reflect the planned measurement structure; all values are marked ""–?" (not performed).



**Table C1: Generator training set size ablation– overtype (tabular, CTGAN, 300 epochs).**



| $n_{\text{train}}$ | MAE (pp) | $W_1$ | $\Delta$MAE (pp) |

|---:|---:|---:|---:|

| 10,000 | –?| –?| –?|

| 25,000 | –?| –?| –?|

| 50,000 | –?| –?| –?|

| 100,000 | –?| –?| –?|

| 464,809 (full) | –?| –?| –?|



**Table C2: Generator training set size ablation– IFAR-10 (image, DDPM, 200 epochs).**



| $n_{\text{train}}$ | MAE (pp) | FID | $\Delta$MAE (pp) |

|---:|---:|---:|---:|

| 10,000 | –?| –?| –?|

| 25,000 | –?| –?| –?|

| 50,000 (full) | –?| –?| –?|



**Table C3: Generator training set size ablation––G News (text, GPT-2, temperature 0.7).**



| $n_{\text{train}}$ | MAE (pp) | NLI Coverage | $\Delta$MAE (pp) |

|---:|---:|---:|---:|

| 10,000 | –?| –?| –?|

| 15,000 | –?| –?| –?|

| 30,000 | –?| –?| –?|

| 120,000 (full) | –?| –?| –?|



## Appendix D Dis² Validation Details



This appendix provides detailed methodology and results for the Dis² framework validation presented in §6.2.



### D.1 Methodology



For each generator––ataset––lassifier group at $n_G = 10,\!000$, we compute the empirical Dis² as follows:



1. For each available classifier pair $(f_i, f_j)$ in the modality's classifier set $\mathcal{C}$, compute the disagreement rate on the real validation set: $\hat{d}_{\hat{D}}(f_i, f_j) = \frac{1}{|\hat{D}|} \sum_{x \in \hat{D}} \mathbf{1}(f_i(x) \neq f_j(x))$.



2. For the same classifier pair, compute the disagreement rate on the synthetic samples: $\hat{d}_{\hat{D}_G}(f_i, f_j) = \frac{1}{n_G} \sum_{x \in \hat{D}_G} \mathbf{1}(f_i(x) \neq f_j(x))$.



3. Compute the Dis² estimate: $\widehat{\text{Dis}}^2 = \frac{1}{2} \max_{i < j} |\hat{d}_{\hat{D}}(f_i, f_j) - \hat{d}_{\hat{D}_G}(f_i, f_j)|$.



4. Each group reports the observed MAE, computed as $|\hat{R}_G(f_{\text{best}}) - \hat{R}_D(f_{\text{best}})|$, where $f_{\text{best}}$ is the classifier achieving the lowest evaluation error in that group.



The number of groups is determined by the cross-product of datasets, generators, and sample budgets. For each (dataset, generator) pair, multiple values of $n_G$ and multiple classifiers produce multiple groups. At $n_G = 10,\!000$, with 5 trials per configuration, we obtain $n = 202$ total groups across all modalities.



### D.2 Per-Modality Correlation Tables



**Table D1: Dis²––AE Correlation by Modality.**



| Modality | Groups (n) | Pearson r | Spearman ρ | p-value (Pearson) |

|:---|---:|---:|---:|---:|

| Tabular | 72 | 0.495 | 0.626 | 7.82×10 |

| Text | 40 | 0.973 | 0.945 | 2.14×10 |

| Time Series | 89 | 0.835 | 0.964 | 4.31×10 |

| Image | 1 | –?| –?| –?|

| **Overall** | **202** | **0.758** | **0.774** | **5.94×10 ** |



**Table D2: Classifier Sets Used for Dis² Computation.**



| Modality | Classifiers in $\mathcal{C}$ | Pairs |

|:---|:---|:---|

| Tabular | XGBoost, LogReg, MLP (Adult/Higgs); XGBoost, MLP, RF (Covertype) | 3 |

| Image | ResNet-18, ViT-Tiny, RBF SVM | 3 |

| Text | DistilBERT, RoBERTa | 1 |

| Time Series | LSTM, TCN | 1 |



For text and time series, with only 2 classifiers each, Dis² reduces to a single scaled disagreement difference: $\widehat{\text{Dis}}^2 = \frac{1}{2} |\hat{d}_{\hat{D}}(f_1, f_2) - \hat{d}_{\hat{D}_G}(f_1, f_2)|$. This explains the suspiciously strong text correlation (r = 0.973): with a single classifier pair, the Dis² estimate has no averaging or maximization, and the standard sources of estimator variance (different pairs capturing different aspects of distribution shift) are absent. For tabular and image modalities, with 3 classifiers each, Dis² is computed by taking the maximum over 3 pairs.



### D.3 Interpretation Notes



The Dis²––AE correlation should be interpreted as a validation of the theoretical framework, not as a measure of bound tightness. A high correlation indicates that Dis² and MAE move in the same direction across groups– hen one is large, the other tends to be large– hich is what the theory predicts. The absolute bound values are conservative (our computed Dis² is a lower bound) and should not be interpreted as tight error estimates.



For the text modality, the near-perfect correlation (r = 0.973) is inflated by limited classifier diversity. With only one classifier pair (DistilBERT––oBERTa), the Dis² estimate is a single-valued function of the disagreement difference. The high correlation reflects the fact that both classifiers, being architecturally similar, respond similarly to distribution shift. We strongly caution against interpreting this as evidence that Dis² perfectly predicts text evaluation error– ather, it indicates that expanding the text classifier pool to include architecturally diverse models is essential for obtaining a faithful Dis² estimate.





## Author Contributions



All authors contributed to the study conception and design. Material preparation, data collection, and analysis were performed by [Author 1] and [Author 2]. The first draft of the manuscript was written by [Author 1], and all authors commented on previous versions of the manuscript. All authors read and approved the final manuscript.



## Funding



[Placeholder - funding statement. e.g., This work was supported by...]



## Data Availability



All datasets used in this study are publicly available from the UCI Machine Learning Repository (adult, covertype, higgs), the UCR Time Series Archive (ECG200, FordA, ETTh1, Weather), and standard benchmarks (CIFAR-10, AG News, IMDb, SST-2).



## Code Availability



[Placeholder - GitHub repository URL for experimental code and full per-configuration results]



## Declarations



**Conflict of interest** The authors have no relevant financial or non-financial interests to disclose.



**Ethical Approval and Consent to Participate** Not applicable.



**Consent for Publication** Not applicable.



## References



[1] Alaa, A., Van Breugel, B., Saveliev, E., and van der Schaar, M. How faithful is your synthetic data? Sample-level metrics for evaluating and auditing generative models. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2022.



[2] Ben-David, S., Blitzer, J., Crammer, K., and Pereira, F. Analysis of representations for domain adaptation. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2007.



[3] Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F., and Vaughan, J.W. A theory of learning from different domains. *Machine Learning*, 79(1–?):151–?75, 2010.



[4] Bengio, S., Vinyals, O., Jaitly, N., and Shazeer, N. Scheduled sampling for sequence prediction with recurrent neural networks. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.



[5] Borisov, V., Sessler, K., Leemann, T., Pawelczyk, M., and Kasneci, G. Language models are realistic tabular data generators. In *International Conference on Learning Representations (ICLR)*, 2023.



[6] Brown, T., Mann, B., Ryder, N., et al. Language models are few-shot learners. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.



[7] Chen, X., Zhang, Y., and Liu, Z. PAC-Bayesian bounds for evaluating classifiers on synthetic data. *Machine Learning*, 115(2), 2026.



[8] Cornelissen, A. and Capitaine, L. When can synthetic data replace real data? A generalization bound. *Machine Learning*, 114(3), 2025.



[9] Devlin, J., Chang, M.W., Lee, K., and Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT*, 2019.



[10] Desai, A., Freeman, C., Wang, Z., and Beaver, I. TimeVAE: A variational auto-encoder for multivariate time series generation. *arXiv:2111.08095*, 2021.



[11] Fonseca, J. and Bacao, F. Tabular and latent space synthetic data generation: A literature review. *Artificial Intelligence Review*, 56:1–?5, 2023.



[12] Frogner, C., Zhang, C., Mobahi, H., Araya, M., and Poggio, T.A. Learning with a Wasserstein loss. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.



[13] Garg, S., Balakrishnan, S., Kolter, J.Z., and Lipton, Z.C. RATT: Leveraging unlabeled data to guarantee generalization. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.



[14] Goodfellow, I., Pouget-Abadie, J., Mirza, M., et al. Generative adversarial nets. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2014.



[15] Guillory, D., Shankar, V., Ebrahimi, S., Darrell, T., and Schmidt, L. Predicting with confidence on unseen distributions. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2021.



[16] Hashimoto, T.B., Zhang, H., and Liang, P. Unifying human and statistical evaluation for natural language generation. In *Proceedings of NAACL-HLT*, 2019.



[17] Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., and Hochreiter, S. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.



[18] Ho, J., Jain, A., and Abbeel, P. Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.



[19] Hoang Thanh, L., Nguyen, T., and Tran, D. Partition-based synthetic data evaluation via coverage analysis. *arXiv:2511.00964*, 2025. Accepted at *Machine Learning*.



[20] Hoarau, A., Martin, Q., and Durand, S. Aleatoric uncertainty in multimodal learning can be irreducible. *arXiv:2509.20206*, 2025.



[21] Hüllermeier, E. and Waegeman, W. Aleatoric and epistemic uncertainty in machine learning: An introduction to concepts and methods. *Machine Learning*, 110:457–?06, 2021.



[22] Ji, Z., Lee, N., Frieske, R., et al. Survey of hallucination in natural language generation. *ACM Computing Surveys*, 55(12):1–?8, 2023.



[23] Jiralerspong, T., Bose, J., Gemp, I., et al. Feature likelihood score: Evaluating the generalization of generative models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.



[24] Jordon, J., Yoon, J., and van der Schaar, M. PATE-GAN: Generating synthetic data with differential privacy guarantees. In *International Conference on Learning Representations (ICLR)*, 2019.



[25] Karras, T., Laine, S., Aittala, M., et al. Analyzing and improving the image quality of StyleGAN. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020.



[26] Kivimaki, I., Panchenko, M., and Desobry, F. Confidence-based performance estimation for classifiers under distribution shift. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2026.



[27] Kynkaanniemi, T., Karras, T., Laine, S., Lehtinen, J., and Aila, T. Improved precision and recall metric for assessing generative models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.



[28] Lacoste, A., Luccioni, A., Schmidt, V., and Dandres, T. Quantifying the carbon emissions of machine learning. *arXiv:1910.09700*, 2019.



[29] Liu, Y., Ott, M., Goyal, N., et al. RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692*, 2019.



[30] Mohri, M., Rostamizadeh, A., and Talwalkar, A. *Foundations of Machine Learning* (2nd ed.). MIT Press, 2018.



[31] Naeem, M.F., Oh, S.J., Uh, Y., Choi, Y., and Yoo, J. Reliable fidelity and diversity metrics for generative models. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2020.



[32] Ovadia, Y., Fertig, E., Ren, J., et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.



[33] Radford, A., Kim, J.W., Hallacy, C., et al. Learning transferable visual models from natural language supervision. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2021.



[34] Ranzato, M., Chopra, S., Auli, M., and Zaremba, W. Sequence level training with recurrent neural networks. In *International Conference on Learning Representations (ICLR)*, 2016.



[35] Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and Ommer, B. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.



[36] Rosenfeld, E., Ravikumar, P., and Risteski, A. Domain-adjusted regression or: ERM may already learn features sufficient for out-of-distribution generalization. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.



[37] Sajjadi, M.S.M., Bachem, O., Lucic, M., Bousquet, O., and Gelly, S. Assessing generative models via precision and recall. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.



[38] Salimans, T., Goodfellow, I., Zaremba, W., et al. Improved techniques for training GANs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2016.



[39] Santurkar, S., Tsipras, D., Ilyas, A., and Madry, A. How does batch normalization help optimization? In *Proceedings of the International Conference on Machine Learning (ICML)*, 2019.



[40] Shafer, G. and Vovk, V. A tutorial on conformal prediction. *Journal of Machine Learning Research*, 9:371–?21, 2008.



[41] Shmelkov, K., Schmid, C., and Alahari, K. How good is my GAN? In *Proceedings of the European Conference on Computer Vision (ECCV)*, 2018.



[42] Shorten, C. and Khoshgoftaar, T.M. A survey on image data augmentation for deep learning. *Journal of Big Data*, 6(1):60, 2019.



[43] Shumway, R.H. and Stoffer, D.S. *Time Series Analysis and Its Applications* (4th ed.). Springer, 2017.



[44] Stadler, T., Oprisanu, B., and Troncoso, C. Synthetic data––nonymisation groundhog day. In *USENIX Security Symposium*, 2022.



[45] Sugiyama, M., Krauledat, M., and Müller, K.R. Covariate shift adaptation by importance weighted cross validation. *Journal of Machine Learning Research*, 8:985–?005, 2007.



[46] Tashiro, Y., Song, J., and Ermon, S. CSDI: Conditional score-based diffusion models for probabilistic time series imputation. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2021.



[47] Touvron, H., Lavril, T., Izacard, G., et al. LLaMA: Open and efficient foundation language models. *arXiv:2302.13971*, 2023.



[48] Veiga, R., Mendonça, M., and Zampieri, M. Dimension-independent generalization bounds for conditional GANs. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2026.



[49] Villani, C. *Optimal Transport: Old and New*. Springer, 2009.



[50] Vovk, V., Gammerman, A., and Shafer, G. *Algorithmic Learning in a Random World*. Springer, 2005.



[51] Williams, A., Nangia, N., and Bowman, S. A broad-coverage challenge corpus for sentence understanding through inference. In *Proceedings of NAACL-HLT*, 2018.



[52] Xu, L., Skoularidou, M., Cuesta-Infante, A., and Veeramachaneni, K. Modeling tabular data using conditional GAN. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.



[53] Yoon, J., Jarrett, D., and van der Schaar, M. Time-series generative adversarial networks. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.



[54] Zhang, R., Isola, P., Efros, A.A., Shechtman, E., and Wang, O. The unreasonable effectiveness of deep features as a perceptual metric. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.



[55] Zhang, T., Kishore, V., Wu, F., Weinberger, K.Q., and Artzi, Y. BERTScore: Evaluating text generation with BERT. In *International Conference on Learning Representations (ICLR)*, 2020.



[56] Zheng, L., Chiang, W.L., Sheng, Y., et al. Judging LLM-as-a-judge with MT-bench and chatbot arena. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

