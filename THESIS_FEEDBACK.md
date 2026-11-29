# Thesis Feedback — Current Draft

**Scope of review:** current PDF and report sources. I ignored formatting, section numbering and the fact that the results chapter is still being revised.

**Overall grade: 7.5/10 (provisional)**

With the consistency issues below fixed, this is realistically an **8.5–9/10** thesis. The engineering work, the amount of empirical evaluation and the honesty of the negative LLM result are strong. The main weakness is not lack of work; it is that the thesis currently contains **two different LLM architectures and two different result narratives**.

---

## 1. Main strengths

- **Real end-to-end system.** The thesis does not stop at a model; it integrates perception, rule-based geometry, a multi-head CNN, an LLM layer, evaluation and resource measurements.
- **Strong empirical scope.** Five evaluation dimensions (D1–D5) are substantially more informative than a single accuracy table. Classification, event-level latency, recovery and resources are all covered.
- **Honest negative result.** The finding that the LLM is not a competitive state estimator, and that its value is explanatory rather than safety-critical, is scientifically stronger than a forced “LLM wins” narrative.
- **Good methodological awareness.** Participant-level splitting, frozen test data, macro-F1 instead of accuracy, per-driver oracle calibration and explicit limitations are all positives.
- **Reproducibility.** Structured outputs, checkpoints, CSV/JSON artifacts, fixed seeds and documented commands are a real strength.
- **Clear engineering progression.** CNN-V1 → CNN-V2 is presented as a reasoned architectural change, not as an arbitrary model swap.

---

## 2. The single biggest issue: two incompatible LLM narratives

The thesis currently describes **two different LLM systems**:

1. **Old narrative** — LangGraph with an `aggregator`, a `risk_evaluator` and an `hmi_orchestrator`; qwen2.5:3b; risk levels, primary cause and HMI actions; two LLM calls; deterministic guardrails; raw/guarded variants.
2. **New narrative** — two independent measurement-only LLMs (Qwen2.5-3B and Qwen2.5-7B), one state call, no thresholds, no CNN output, no risk/HMI output, structured JSON with `driver_state` and `reasoning`.

Both narratives appear in the current document. This is not a formatting issue; it changes what the thesis claims to have built and evaluated.

Examples of the conflict:

- The abstract reports “raw LLM 0.749/0.567” and “guarded 0.742/0.790”. The current results report 3B as 0.325/0.237 and 7B as 0.561/0.337.
- The introduction and Chapter 3 describe two LLM calls and risk/HMI orchestration. The new LLM section and Chapter 4 describe one measurement-only state call.
- Chapter 3 states that the LLM receives CNN probabilities, PERCLOS, microsleep duration and thresholds. The new LLM section explicitly excludes all of these.
- Chapter 4 says the LLM is the “fair arm” and that no guardrails are applied to the score, while Chapter 3 presents the guarded graph as the system.

**Required fix:** choose one architecture and propagate it through the abstract, introduction, Chapter 2, Chapter 3, Chapter 4 and the conclusion. Based on the current code and results, the correct choice is the **simplified measurement-only 3B/7B system**. The old risk/HMI graph should either be removed or clearly framed as an earlier prototype that is not part of the final evaluation.

This issue alone costs at least one full grade point.

---

## 3. Abstract and introduction need to be rewritten

The abstract is currently a summary of the old system. It should be rewritten after the architecture is fixed. It should state:

- the two model sizes (3B and 7B),
- that they are independent and measurement-only,
- the five evaluation dimensions,
- the main empirical result: CNN is the best state estimator; LLM is not competitive; LLM is an explanation layer, not a safety mechanism,
- the small test set and the resulting limits on generalisation.

The introduction is broad and readable, but it overlaps heavily with Chapter 3. It should end with a precise list of contributions. Right now the contribution is not stated explicitly enough. A good formulation would be:

1. an end-to-end DMS with rule-based, CNN and LLM components;
2. a multi-head CNN that separates state from distraction;
3. a five-dimensional evaluation protocol;
4. an empirical demonstration that a small local LLM is not a competitive state estimator under a fair measurement-only protocol;
5. a documented architecture in which the LLM is an explanation layer and the safety path remains deterministic.

---

## 4. Chapter 2: background is useful but needs focus and updating

The background chapter covers a lot of ground: MediaPipe, CNNs, MobileNet, transfer learning, SLMs, Transformer decoder, Qwen2.5, LangGraph, Ollama. This is appropriate for a bachelor thesis, but it is currently **descriptive rather than critical**. For each technology, the reader needs to know not only what it is, but **why it was chosen and what its alternatives were**.

Specific issues:

- The Qwen section focuses on Qwen2.5-3B. The thesis now uses **3B and 7B**, so the family description must cover both and explain the difference in context length and parameter count.
- The LLM background should define LLM, small vs large model and the Qwen family in one coherent place. It should not repeat the same material in the LLM architecture chapter.
- The LangGraph/Ollama section describes the old risk/HMI graph. If the final system is simplified, this section must be reduced to the runtime role of Ollama and, if LangGraph is no longer used, removed or reframed.
- The chapter needs a short **related work** discussion: LLMs for driver monitoring, explainable DMS, small language models on edge devices, and the trade-off between local inference and cloud inference. At present, the bibliography is technically correct but thin on positioning.

---

## 5. Chapter 3: the strongest engineering chapter, but too long and internally inconsistent

Chapter 3 is where the thesis is strongest. The rule-based pipeline, the CNN-V1/V2 progression, the multi-head design, the data splits and the evaluation protocol are described with real technical detail. The V1 → V2 analysis is particularly good: it explains *why* the architecture changed, not just *what* changed.

However:

- The LLM sections still describe the old risk/HMI graph. They must be rewritten to match the simplified 3B/7B system.
- The same material appears in several places: Chapter 1 overview, Chapter 3 overview, Chapter 3.5, Chapter 3.6, Chapter 3.10. The thesis repeats itself. A reader should be able to read Chapter 3 once and not see the same architecture three times.
- Some claims are stronger than the evidence. For example, “the bottleneck is the global EAR threshold” is supported by the oracle calibration, but the oracle uses test labels. This is acknowledged later, but the wording should be softened throughout.
- The chapter would benefit from one clear system diagram and one clear data-flow diagram, not several overlapping text descriptions.
- The LLM section should state explicitly that the model receives **measurements, not decisions**; that it produces **state + reasoning**, not risk/HMI; and that the output is enforced by structured output and Pydantic validation. The new 3.6.4–3.6.8 text does this well; the older 3.5 text contradicts it.

---

## 6. Chapter 4: strong empirical chapter, but interpretation needs discipline

The results chapter is ambitious and generally well organised. The five dimensions are a good idea and the tables are informative. The negative LLM result is presented honestly, which is a strength.

Specific issues:

- **Consistency with Chapter 3.** The results use the fair measurement-only LLM, while Chapter 3 describes the guarded graph. This must be fixed before the results can be trusted by a reader.
- **Small test set.** Two participants, 22 drowsiness events and 8 yawns is a very small evaluation. The thesis acknowledges this, but some sentences still read as general conclusions. Keep the language explicitly scoped to “this test set”.
- **No confidence intervals.** This is acceptable for a bachelor thesis if stated clearly, but it limits the strength of comparative claims. Avoid “proves”, “shows clearly” and “outperforms” where the difference is within a handful of events.
- **D1 sampling.** The 271 one-second samples and the full frame-level CNN/rule results are not identical. The thesis explains this, which is good, but it should be made explicit in the abstract and conclusion as well.
- **D2.** The conclusion that all methods are weak on distraction is well supported. The 3B FPR of 1.000 and the 7B FPR of 0.846 are important negative results. Keep them prominent.
- **D3/D4.** The “already alert at end” issue is handled well, but the interpretation should be careful: a method that is already `ALERT` at the event end is not necessarily “fast”; it may simply have stopped signalling the event early. The thesis says this, but it should be repeated wherever the 95.2% / 100% recovery numbers are quoted.
- **D5.** The 7B memory/artifact values are inconsistent in one place: the D5 table uses 4,755 MB memory and 4,683.1 MB artifact, while the cross-model discussion says 4.76 GB memory and 4.76 GB artifact. Use one set of numbers.
- **D4/D5 interpretation.** The statement that the LLM is “the right tool for explanation” is a design claim, not an empirical result. The thesis does not evaluate explanation quality. Either measure reasoning quality or phrase this as a design role, not a demonstrated benefit.

---

## 7. Claims that need to be softened or supported

The following claims are currently too strong or not fully supported:

- “The LLM adds explanation.” This is a design role. No experiment measures whether the explanation is correct, useful or trustworthy.
- “The bottleneck is the global EAR threshold.” Supported by oracle calibration, but the oracle is not deployable. Say “suggests” or “is consistent with”.
- “CNN-V2 is the best method.” True on this test set, but not a general claim. Scope it.
- “The LLM is not suitable as a safety mechanism.” Strongly supported. Keep it.
- “The model collapses to one class.” Supported by D1/D2, but the class changes with prompt/model. The thesis already says this well in Chapter 4; make sure the abstract and conclusion say the same.
- “The 7B is better because it is larger.” The 7B improves accuracy but not specificity or yawn recall. Do not imply a monotonic scaling law.

---

## 8. What is missing from the thesis as a scientific document

- **A clear contribution statement.** The thesis has a lot of engineering, but the reader should be told in one paragraph what is new: the five-dimensional protocol, the state/distraction separation, the fair LLM comparison, or the negative result.
- **A related-work section that positions the work.** The current bibliography is a list of tools. It needs a discussion of prior DMS work, LLM-based driver monitoring, explainable AI in safety-critical systems, and edge LLM deployment.
- **A threats-to-validity section that is integrated into the conclusions.** It exists in Chapter 3, but the conclusion should repeat the three biggest threats: small test set, oracle calibration, and the fact that the LLM is evaluated without guardrails.
- **A clear distinction between “system behaviour” and “model accuracy”.** The thesis sometimes mixes the two. The fair LLM score measures the model; the guarded system measures the architecture. These are different questions and should be separated explicitly.
- **A clear statement of what was not evaluated.** Explanation quality, real-car deployment, driver state under occlusion, and cross-dataset generalisation are all outside the current evaluation.

---

## 9. Priority fixes

If you only fix five things, fix these:

1. **Choose one LLM architecture** and propagate it through the abstract, introduction, Chapter 2, Chapter 3, Chapter 4 and the conclusion.
2. **Rewrite the abstract** so that its numbers and architecture match the final results.
3. **Update the Qwen/LLM background** to cover both 3B and 7B, and remove duplication between Chapter 2 and Chapter 3.
4. **Scope every empirical claim** to the two-participant test set and avoid causal language where the evidence is only suggestive.
5. **Add a short related-work/positioning section** and a clear contribution statement.

---

## 10. Final grade

**7.5/10 (provisional).**

Why not higher:

- the thesis currently contradicts itself on the LLM architecture;
- the abstract reports results that no longer correspond to the final evaluation;
- the LLM background and the LLM architecture chapter are not yet aligned;
- some conclusions are stronger than the small test set supports;
- the “explanation” contribution is asserted but not evaluated.

Why not lower:

- the implementation is substantial and real;
- the evaluation is broad and technically careful;
- the negative LLM result is honest and scientifically useful;
- the thesis shows good awareness of leakage, class imbalance, latency and edge constraints;
- the CNN-V1 → V2 analysis and the five-dimensional evaluation are genuine strengths.

With the consistency fixes and a disciplined rewriting of the abstract, introduction and LLM sections, this can become an **8.5–9/10** thesis. The core work is there; the main task now is to make the thesis tell **one coherent story**.
