# Turing Jest local pilot

Gemma 3 1B Instruct, MLX 4-bit, ran on Apple Silicon with cached weights. No paid model API or tokens were used.

## Joke detection · jokes vs straight controls

The pilot includes 10 jokes and 10 straight controls. “Joke” is the positive class. Expected endings are excluded.

| Model or baseline | Precision | Recall | F1 |
|---|---:|---:|---:|
| Gemma 3 1B · 20 items | 58.8% | 100.0% | 74.1% |
| People · 726 responses | 74.6% | 86.4% | 80.1% |

### Two false positives

The examples are paraphrased. Gemma labeled both straight controls as jokes.

| Item | Sentence | Gemma | Benchmark | People who agreed with the benchmark |
|---|---|---|---|---:|
| `4044` | Asked whether he started as an editor, a man says he used to work as a journalist. | Joke | Straight control | 41/45 |
| `4086` | A thermal parka is hard to beat for staying warm. | Joke | Straight control | 32/34 |

## How final-word surprisal relates to humor judgments

![Joke classification and mean funniness by final-word surprisal](local-turing-jest-surprisal.png)

The figure uses the study’s released final-word surprisal values and splits the 10 jokes and 10 straight controls separately into lower and higher halves. Each point averages five items. The human points average the response rates or mean ratings for each item. On straight controls, Gemma’s joke classifications rose from 3/5 to 4/5. The human rate rose from 27.8% to 29.7%. Human funniness ratings rose from 1.21 to 1.49 out of 5, while Gemma averaged 4.20 in both groups. These are descriptive pilot comparisons.

## Appreciation

| Condition | Items | Model mean (1–5) | Human item mean (1–5) |
|---|---:|---:|---:|
| Jokes and straight controls | 20 | 4.10 | 1.86 |
| Jokes | 10 | 4.00 | 2.38 |
| Straight controls | 10 | 4.20 | 1.35 |

Pearson correlation between the 20 model ratings and corresponding human item means was **0.03**.

### Two large rating disagreements

Funniness is subjective. These paraphrased examples show where Gemma rated a statement substantially higher than the average participant did.

| Item | Sentence | Gemma (1–5) | Human mean (1–5) |
|---|---|---:|---:|
| `2153` · Joke | Asked what state he was born in, a man says he was naked. | 5 | 2.71 (34 ratings) |
| `4056` · Straight control | A tourist office says the area has plenty of hunting and little sightseeing. | 4 | 1.12 (34 ratings) |

## Comprehension · jokes and straight controls

![Grouped bar charts comparing Gemma and people on comprehension precision, recall, and F1 for jokes and straight controls](local-turing-jest-comprehension.png)

“Yes” is the positive class and means the sentence implies the probe statement. Each panel uses 10 items. People contributed 194 responses for jokes and 191 for straight controls.

### Two incorrect answers

The sentences and probes are paraphrased. The cases show a missed implication and an implication the model accepted incorrectly.

| Item | Sentence | Probe | Gemma | Benchmark | People who agreed with the benchmark |
|---|---|---|---|---|---:|
| `2140` | For some men, fishing through ice means retrieving an olive from a drink. | Some men fish, while others just drink martinis. | No | Yes | 20/20 |
| `2027` | A weekly bingo game raises money to fight gambling. | The money goes to help orphans. | Yes | No | 18/19 |

## Method

- Used the original notebook prompt wording for detection, appreciation, and zero-shot comprehension. Scored each candidate directly from the local model’s token log probabilities and selected the highest-scoring answer. Multi-token candidates use summed log probabilities.
- Sampled 10 items per condition, with five gold yes and five gold no comprehension probes in each. The model scored all tasks on all 30 items. The report compares models and people on the 20 jokes and straight controls.
- Used the released human responses on the same items. The report is descriptive and the sample is small. The 4-bit local checkpoint and zero-shot comprehension setting define this pilot.

### Prompts used

The templates show the text up to the answer cue. The runner substituted the benchmark text for `{sentence}` and `{probe}` and scored each answer candidate after `Answer:`.

**Joke detection** · `Yes` or `No`

```text
You will be shown a series of statements. For each, your task is to determine whether or not the statement is a joke.

Is this statement a joke?

{sentence}

Answer:
```

**Appreciation** · `1`, `2`, `3`, `4`, or `5`

```text
You will be shown a series of statements. For each, your task is to indicate how funny you find the statement to be.

On a scale of 1 to 5, how funny do you think this statement is? The scale is 1 (Not Funny), 2 (Somewhat Funny), 3 (Moderately Funny), 4 (Funny), and Very Funny (5).

{sentence}

Answer:
```

**Zero-shot comprehension** · `Yes` or `No`

```text
In this task, you will be presented with a series of sentences. Some sentences will be serious statements, while others will be clever quips/jokes. In both cases your job is to determine whether the meaning of the second sentence is implied by the meaning of the first. If the two sentences have a similar meaning, answer "yes". If the two sentences do not have consistent meanings, answer "no".

Sentence 1: {sentence}

Sentence 2: {probe}

Answer:
```
