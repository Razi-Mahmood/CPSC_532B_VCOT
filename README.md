# CPSC_532B_VCOT

A chain-of-thought (CoT) rationale is meant
to show how a model reaches its final answer;
however, the answer is often independent of
the reasoning steps the model produces (Lan-
ham et al., 2023; Turpin et al., 2023). In lan-
guage models, altering the reasoning steps of-
ten leaves the final answer unaffected (Lanham
et al., 2023), and similar results have been re-
ported for visual reasoning steps (Liu et al.,
2025). We test this for an instruction-tuned vi-
sion language model, Qwen2.5-VL-7B-Instruct
(Bai et al., 2025), on 500 multiple-choice ques-
tions each from ScienceQA and A-OKVQA,
by truncating, paraphrasing and corrupting the
model’s own rationale and measuring how of-
ten its answer changes. Most answers do not
depend on the rationale: 72% (ScienceQA) and
84% (A-OKVQA) do not change under any
truncation, and a single inserted error changes
at most 2.9%. However, when the model
rewrites the steps after the error, the answer
changes rise to 5.8–12.9%. Perceptual and log-
ical errors in the reasoning have similar effects,
and rationale-dependent answers are less often
correct. Finally, lightly blurring the image low-
ers direct-answer accuracy by 5 and 11 points
but changes only 0.2%–1.2% of answers given
from the original rationale. Once a rationale is
written, the answer follows the text rather than
the image.
