# Judging rubric for the generated descriptions

Each test image has three generated descriptions (shown as D1, D2, D3 in random order, so the judge
does not know which mode wrote which) and its true question-answer pairs from PathVQA. For every
question and every description, the judge decides what the description says about the true answer.
The judge sees only the description text, the question and the true answer; it never sees the image
or the retrieved notes.

## Verdicts

- **supports**: the description states or clearly implies the true answer. Different wording, or a
  more or less specific term with the same meaning, counts.
  - true answer "oral", description "floor of the mouth"
  - true answer "liver", description describes liver tissue
  - true answer "brain", description "cerebral cortex"
  - yes/no question with true answer "no": supports only if the description says the thing is
    absent, or clearly identifies something incompatible with it ("is liver present?", true "no",
    description identifies the tissue as heart).
- **contradicts**: the description states or clearly implies a different answer.
  - true answer "liver", description says it is lung
  - "is liver present?", true "no", description says it is liver
  - "is necrosis present?", true "yes", description says there is no necrosis
  - "is heart present?", true "yes", description identifies the organ as kidney
- **not_stated**: the description does not address the question. Not mentioning something is not
  evidence that it is absent: "is necrosis present?" with a description that never talks about
  necrosis is not_stated, whatever the true answer.

## Special cases

- Long yes/no questions copied from figure captions ("does this image show spleen, chronic
  congestion due to portal hypertension?"): judge the main claim, i.e. the organ and the main
  finding. If the description names the same organ or finding, it agrees with the claim; if it
  clearly names a different one, it conflicts with the claim. Then map to supports or contradicts
  using the true answer. If the description touches neither, not_stated.
- Questions about the figure itself (arrows, labels, "the right photomicrograph") or about textbook
  context an image cannot show (for example pathogenesis): not_stated, unless the description
  actually states the answer.
- Judge only from the description text, not from your own guess about what the image shows.
- Be consistent: the same kind of statement always gets the same verdict.
