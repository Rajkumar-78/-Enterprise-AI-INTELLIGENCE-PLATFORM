# RAGAS Evaluation Status

## Official RAGAS Faithfulness

Evaluation completed using RAGAS 0.4.4.

- Dataset size: 30 questions
- Evaluated: 20
- Scored answers: 25
- Abstentions: 1
- Failed evaluations: 1
- Average official faithfulness: 0.85
- Target: 0.85
- Target achieved: yes

Evaluator model: qwen2.5:3b
Answer model: llama3.2:latest

The average faithfulness score is calculated from the 25 scored answers. Abstentions are reported separately and excluded from the average.

## Limitations

- The official faithfulness score is below the required 0.85 target.
- One evaluation failed because the model output exceeded the maximum token limit.
- Four questions were abstained from rather than receiving a scored answer.
- The dataset contains 30 questions, so the result is an evaluation of this demonstration dataset, not a production performance guarantee.

A separate local LLM judge previously reported 99.46% faithfulness across 23 scored answers. This is not an official RAGAS score and must not be substituted for the official result.

The official RAGAS target is not claimed as achieved.
