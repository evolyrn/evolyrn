# Evolyrn evolution roadmap

## Product outcome

Evolyrn should help a model respond when the conditions around its use change.
It should gather evidence about those changes, judge whether they matter to
the model, choose an appropriate response, and keep a traceable record of
what happened.

The first release is a local Python library for batch, tabular workflows.
External signal integrations and automatic scheduling come later.

## What the repository already has

- CSV ingestion, dataset validation, and profiling.
- Cleaning, encoding, scaling, feature preparation, and preprocessing state.
- Training, evaluation, and single-run model selection.
- Feature distribution drift detection and reports.
- A local versioned model registry.
- Evolution rules and run data structures.

The main gap is the lifecycle contract that connects these pieces and defines
what evidence is sufficient to act. `ModelEvolutionEngine` work currently in
the workspace is a prototype of that connection; treat it as a spike until
the decisions below are reflected in the lifecycle design.

## Product and engineering rules

1. A distribution change is evidence, not by itself a reason to replace a
   model. Consider model outcomes and impact where labels are available.
2. Environment context (for example, season, policy, or market conditions)
   must have a timestamp and source. Keep context distinct from model features
   unless the user explicitly configures it as a feature.
3. New observations may arrive before their outcomes are known. Evolyrn can
   monitor these observations, but it must wait for labels before claiming a
   candidate performs better.
4. Candidate and incumbent comparisons must use the same recent evaluation
   period. For changing environments, preserve time order instead of randomly
   mixing past and future rows.
5. A candidate is not active until configured acceptance rules pass. Keep the
   prior version available for rollback and record the evidence and decision.
6. Schema changes, invalid data, or unsupported signals should produce a
   clear blocked or failed run with an explanation, not a silent adaptation.

## Execution sequence

### Milestone 0: Agree on the run contract

Define one run as: reference snapshot + current observation window + optional
environment context + incumbent version + policies. Specify whether current
labels are present, how timestamps are represented, and how the target and
feature columns are identified.

**Deliverable:** a short lifecycle design and stable request/result types.

**Complete when:** a caller can tell what data to provide, what outcomes are
possible, and why a run may wait, skip, fail, reject, or promote.

### Milestone 1: Make observations trustworthy

Connect ingestion, schema validation, profiling, and snapshots. Report schema,
missingness, quality, and feature distribution changes separately. Allow
explicit feature selection and identify which incoming signals are model
features versus environment context.

**Deliverable:** an observation report that describes what changed without
training or promoting a model.

**Complete when:** the report identifies the affected fields, direction or
magnitude where supported, data quality issues, and the comparison windows.

### Milestone 2: Interpret whether the change matters

Add outcome/performance monitoring when labels arrive. Distinguish feature
drift, target/outcome changes, and measured model degradation. When labels are
not yet available, report that impact is unknown and keep monitoring.

**Deliverable:** an impact assessment with evidence and confidence limits,
separate from the raw drift statistics.

**Complete when:** a distribution shift alone cannot be presented as proof of
reduced model quality.

### Milestone 3: Choose an adaptation action

Turn evidence into explicit decisions: continue monitoring, request labels,
raise an alert, retrain a candidate, or block pending data/schema review.
Keep thresholds and policy configurable and include a human-review option.

**Deliverable:** a strategy result with chosen action, reasons, and evidence
references.

**Complete when:** each decision can be explained from the configured policy
and the observation/impact reports.

### Milestone 4: Train and compare candidates safely

Fit preprocessing only on training history. Preserve time order and evaluate
on a later current window. Compare the candidate and incumbent on the same
rows and metric. Support delayed labels by keeping a run pending until a
valid evaluation set exists.

**Deliverable:** candidate artifacts, preprocessing state, metrics, and a
comparison report; no promotion yet unless acceptance is explicit.

**Complete when:** candidate evaluation is reproducible and does not use its
holdout data during fitting.

### Milestone 5: Manage model versions and decisions

Promote only after acceptance rules pass. Record run ID, data windows, signal
summary, selected action, candidate and incumbent metrics, and version
changes. Preserve the previous active version and provide rollback.

**Deliverable:** an auditable evolution report and reliable registry lifecycle.

**Complete when:** every promotion or rejection can be reconstructed and the
active model can be restored to the previous version.

### Milestone 6: Automate and connect signals

Add input adapters for external context, then scheduling or event triggers,
operational logging, and a user-facing interface. Add these after the batch
contract and decisions are stable.

**Deliverable:** repeatable operation across selected data and context
sources, with visibility into run status and decisions.

## First end-to-end release boundary

Start with a manually invoked batch run over two tabular snapshots. It should
validate and describe changes, make a transparent action decision, and produce
a candidate comparison when current labels are available. Keep promotion
behind an explicit acceptance policy. Do not claim to understand arbitrary
real-world change: the first release can only reason about supplied data and
context signals.

## Immediate next work

1. Review the run contract and decide how current windows, labels, timestamps,
   and optional context are represented.
2. Adjust the evolution request/result types to that contract.
3. Build the observation report before adding automatic retraining or
   promotion.
4. Connect candidate training and registry lifecycle after the decision
   outputs are clear.

