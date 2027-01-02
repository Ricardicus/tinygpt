# How RLVR and GRPO work in TinyGPT

A training step can produce 16 answers, get half of them right, and make
**zero updates**. Another step can get exactly the same score and update
the model twice. The difference is which questions the model got right.

**Reinforcement learning with verifiable rewards (RLVR)** describes how
TinyGPT scores an answer. A Python function checks the generated text
against an answer key or a rule.

**Group Relative Policy Optimization (GRPO)** describes how TinyGPT learns
from those scores. The policy is the language model's probability
distribution over the next token. GRPO compares several attempts at the
same question and uses their relative success to adjust that distribution.

## 1. What happens during one training step?

These settings are used throughout the examples.

| Flag | Value | Meaning |
|---|---:|---|
| `--batch-size` | 2 | Questions per full rollout batch |
| `--group-size` | 8 | Sampled responses per question |
| `--policy-epochs` | 2 | Optimizer passes over a batch that has a learning signal |
| `--temperature` | 0.8 | Controls how concentrated the sampling probabilities are |
| `--max-new-tokens` | 64 | Maximum tokens per attempt, including stop tokens |
| `--clip-epsilon` | 0.2 | Clipping radius for the GRPO probability ratio |
| `--kl-beta` | 0 | Disables the penalty against a frozen reference model |

A *rollout* is one sampled response. Eight rollouts for the same question
form a *group*. The trainer samples all groups in a batch before changing
the weights.

```text
                      One rollout batch
                     /                 \
             Question A             Question B
             8 responses            8 responses
             8 rewards              8 rewards
             8 advantages           8 advantages
                     \                 /
                  Keep the mixed groups
                            |
               Did any group survive?
                  /                   \
                No                     Yes
         Skip AdamW entirely     Backpropagate and update
                                 Reuse samples and update again
                  \                   /
                     Log the batch
```

The console's `Step` counter advances once per batch. `Updates` counts
actual calls to AdamW's `step()`. With these settings, it advances by zero
or two. The percentage beside `Step` measures progress through the
questions selected for the current epoch.

## 2. How reward is measured

The verifier in [rlvr.py](../rlvr.py) receives the question record and the
generated response after the stop marker has been removed. The model
sees the context and instruction during generation. The answer key stays
with the verifier.

Suppose the question is *What is the capital of Norway?* and the
verifier accepts the short answer Oslo.

| Attempt | Response | Reward |
|---:|---|---:|
| 1 | Oslo | 1 |
| 2 | Stockholm | 0 |
| 3 | Oslo. | 1 |
| 4 | Copenhagen | 0 |
| 5 | Oslo | 1 |
| 6 | Helsinki | 0 |
| 7 | Oslo | 1 |
| 8 | Stockholm | 0 |

Four of eight responses passed, giving this group a mean reward of 0.5.
If two responses pass for question B, the console reports

$$
\text{Reward} = \frac{4+2}{8+8} = 0.375.
$$

This is the fraction of accepted responses in the **current batch**.
All sampled groups contribute, including those later excluded from
backpropagation. Each response counts once regardless of its length.

The verifier matters. Exact and integer checks tolerate trailing sentence
punctuation. A sentence verifier accepts predefined ways to express a
fact. A paired question requires both parts in the requested order.
Literal and JSON checks enforce their own formats. For example, an
integer-only question can reject “The battle took place in 1815.” even
when the expected year is 1815. Inspect rejected text before concluding
the model lacks the knowledge.

## 3. Why some questions contribute no gradient

GRPO compares the rewards **within each question**. For eight attempts,
there are three cases.

| Example | Rewards | Classification | Used for learning? |
|---|---|---|---|
| Every attempt says Paris for France | 1 1 1 1 1 1 1 1 | All right | No |
| Every attempt misses the year 1648 for the Peace of Westphalia | 0 0 0 0 0 0 0 0 | All wrong | No |
| Four attempts give Oslo for Norway | 1 0 1 0 1 0 1 0 | Mixed | Yes |

Eight different wrong answers can all receive zero. The verifier then
gives GRPO no basis for ranking those attempts. Equally, a group that
scores eight out of eight offers no contrast. Either result describes
one sample of eight attempts. It cannot prove mastery or inability.

## 4. From a scalar reward to a gradient

For a group of size $G$, TinyGPT computes the mean, population standard
deviation and normalized reward, called the *advantage*.

$$
\mu = \frac{1}{G}\sum_{i=1}^{G} R_i, \qquad
\sigma = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i-\mu)^2}
$$

$$
A_i =
\begin{cases}
(R_i-\mu)/\sigma & \text{if } \sigma > 0 \\
0 & \text{if } \sigma = 0
\end{cases}
$$

For the Norway group, both the mean and standard deviation are 0.5.
Each successful attempt gets an advantage of +1 and each unsuccessful
attempt gets −1. A rare success carries a larger positive advantage.

| Accepted out of 8 | Advantage for a success | Advantage for a failure |
|---:|---:|---:|
| 0 | — | 0 |
| 1 | +2.646 | −0.378 |
| 4 | +1.000 | −1.000 |
| 7 | +0.378 | −2.646 |
| 8 | 0 | — |

The verifier can be ordinary Python because gradients flow through the
model's token probabilities. During sampling, TinyGPT saves the log
probability of each chosen token. During training it runs the sampled
sequence through the model again with gradients enabled. It scores the
response tokens, including sampled stop tokens, and masks out the prompt.

Each token in response $i$ receives the same advantage $A_i$. For token
$t$, the trainer computes a probability ratio between the current policy
and the policy that generated the response, using the same temperature.

$$
r_{i,t} = \exp(\log p_{\mathrm{current}} - \log p_{\mathrm{sampled}})
$$

With the reference penalty disabled, the per-token loss is

$$
\ell_{i,t} = -\min\left(
r_{i,t} A_i,
\operatorname{clip}(r_{i,t}, 1-\epsilon, 1+\epsilon) A_i
\right).
$$

The trainer averages over tokens within each response, then over
responses from mixed groups. Positive advantages encourage the sampled
choices and negative advantages discourage them. Clipping limits the
incentive to keep moving the ratio in the rewarded direction. It does
not enforce a hard bound on the resulting probabilities.

On the first pass, the ratio is approximately one. The advantages average
to zero, so the scalar loss can be near zero even with a substantial
gradient. On the second pass the weights have changed, while the saved
sampling probabilities stay fixed. This is where clipping can matter.

When no groups are mixed, TinyGPT skips backward and AdamW entirely.
This also prevents AdamW's stored momentum from moving the weights on
a batch with no relative reward signal.

## 5. Reading Reward, Mixed and Updates together

`Reward` counts successful **responses**. `Mixed` counts **questions**
with at least one success and one failure. In a full two-question batch,
the possible mixed fractions are 0%, 50% and 100%.

| A accepted | B accepted | Reward | Mixed | Change in Updates |
|---:|---:|---:|---:|---:|
| 8/8 | 0/8 | 0.500 | 0% | 0 |
| 4/8 | 0/8 | 0.250 | 50% | +2 |
| 4/8 | 4/8 | 0.500 | 100% | +2 |

The first and last rows explain the opening puzzle. The first batch
separates an easy question from a difficult one. The last batch gives
the policy successful and unsuccessful attempts at each question.

## 6. How entropy is measured

Entropy measures how spread out the model's next-token probabilities
are. Before sampling each token, TinyGPT divides the logits $z$ by the
temperature $T$ and applies softmax over the full vocabulary.

$$
p_j = \frac{\exp(z_j/T)}{\sum_k \exp(z_k/T)}, \qquad
H = -\sum_j p_j \ln p_j.
$$

The implementation uses natural logarithms, so the unit is **nats**.
The sampling callback in [grpo.py](../grpo.py) receives the already
temperature-scaled logits from [tinygpt.py](../tinygpt.py).

```python
lp = logits.log_softmax(-1)
entropies.append(-(lp.exp() * lp).sum())
```

Imagine the next token has only four possible choices.

| Probabilities | Entropy in nats | Interpretation |
|---|---:|---|
| 97%, 1%, 1%, 1% | 0.168 | One choice dominates |
| 60%, 25%, 10%, 5% | 1.033 | Several choices are plausible |
| 25%, 25%, 25%, 25% | 1.386 | All four choices are equally likely |

For each batch the trainer sums the entropy at every sampled position
and divides by the total number of generated tokens. This includes stop
tokens and skipped groups. Long answers contribute more positions than
short answers. The displayed value measures the distribution available
at each position, even though only one token was drawn.

## 7. Interpreting entropy on an 8,192-token model

Maximum entropy is $\ln(8192) \approx 9.011$ nats. Exponentiating entropy
gives the number of equally probable choices that would have the same
entropy. For the batch average, this is a geometric mean across positions.

| Entropy | Effective choices |
|---:|---:|
| 0.0 | 1.00 |
| 0.3 | 1.35 |
| 0.5 | 1.65 |
| 1.0 | 2.72 |
| 2.0 | 7.39 |
| 3.0 | 20.09 |
| 4.0 | 54.60 |
| 5.0 | 148.41 |

A model can confidently answer Stockholm for Norway. It can also be
uncertain about the city and very confident about all the surrounding
words and end-marker tokens. Both effects can produce a low average
entropy. Compare runs at the same temperature and on similar prompts.
In this implementation entropy is logged for diagnosis. There is no
entropy bonus in the loss.

## 8. A real example from the December 29 run

The first three rows of `artifacts-2026-12-29/progress.csv` show how
these numbers interact. Values are rounded for display.

| Step | Cumulative updates | Reward | Mixed | Entropy | Gradient norm |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.0625 | 50% | 0.301 | 0.844 |
| 2 | 2 | 0 | 0% | 0.496 | — |
| 3 | 2 | 0 | 0% | 0.476 | — |

At step 1, just one of 16 attempts succeeded. Its group supplied a
learning signal for two optimizer passes. At steps 2 and 3, all attempts
failed. The trainer still generated tokens and measured entropy, but
the update counter stayed at two. Blank loss and gradient fields indicate
that the trainer skipped the update.

## 9. Adaptive question selection across epochs

Skipping a gradient update saves backward computation **after** generating
answers. Adaptive selection can save generation time **before** the next
epoch starts. The relevant flags are `--adaptive-questions` and
`--exploration-fraction 0.15`.

Without a question cap or prior history, epoch one visits every training
question. [rlvr_selection.py](../rlvr_selection.py) tracks each prompt's
latest group as unseen, mixed, all right or all wrong. Subsequent uncapped
epochs select mixed prompts, unseen prompts and a rotating fraction of
the combined all-right and all-wrong pool. The least recently seen
prompts get priority for rechecks.

For example, suppose an epoch over the expanded dataset produces these
**hypothetical** counts.

| Latest group | Questions |
|---|---:|
| Mixed | 3,000 |
| All right | 2,000 |
| All wrong | 8,831 |
| Total | 13,831 |

With 15% exploration, the next epoch selects
$3000 + \lceil 0.15 \times 10831 \rceil = 4625$ questions. That saves
about 67% of the question groups for that epoch. A rechecked question
can return to the mixed pool. The selection changes the training mix,
so training reward may fall even while held-out accuracy improves.

## 10. What to watch during a run

| Observation | What to check |
|---|---|
| Updates stay flat | Inspect the all-right and all-wrong counts. Both produce zero mixed groups. |
| Many all-wrong groups | Read rejected responses for format failures, truncation or genuine knowledge gaps. |
| Many all-right groups | Try harder held-out questions and check how narrowly the training prompts repeat. |
| Entropy falls while reward stays low | Check for repeated incorrect answers, boilerplate or early termination. |
| Loss is near zero | Check gradient norm and optimizer steps before assuming training has stalled. |
| Training reward rises | Check whether greedy accuracy also improves on the fixed validation set. |

With the example logging configuration, `progress.csv` gives one row per
batch. `rollouts.jsonl` contains the responses, rewards and advantages for
each question. Adaptive runs also write an epoch summary to
`model.pt.selection.csv`. The console's generation speed excludes policy
updates and validation, so it only covers part of the wall-clock cost.

Use **held-out validation accuracy** to judge progress on the target task.
Use **mixed fraction** to see how much sampled work produces a relative
learning signal. Greedy validation takes one answer per question, while
the sampled benchmark's pass@8 asks whether any of eight attempts passed.
Keep those two measurements separate when comparing checkpoints.

See the [training command](../details.md#train-with-grpo) and the
[short mixed-groups example](rlvr-mixed-groups.md).






can you tell me how the rlvr thing works- how are some updates skipped and why? how is reward and entropy measured?

Your RLVR implementation uses GRPO (Group Relative Policy Optimization). The fundamental idea is that the model learns by comparing several of its own attempts at answering the same question.

I've checked the actual implementation in grpo.py, rlvr.py and rlvr_selection.py. Here's exactly what happens with your current training configuration.

## 1. What happens during one training step?

You're using:

--batch-size 2
--group-size 8
--policy-epochs 2
--temperature 0.8

This means that every training step processes two questions and generates eight responses to each.

                    Training step
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
         Question A                Question B
             │                         │
       8 generations             8 generations
             │                         │
             ▼                         ▼
       Verify answers            Verify answers
             │                         │
             ▼                         ▼
       Compute rewards           Compute rewards
             │                         │
             ▼                         ▼
      Compute advantages        Compute advantages
             │                         │
             └────────────┬────────────┘
                          ▼
                Any mixed groups?
                     /         \\
                   Yes          No
                    │            │
                    ▼            ▼
              Backpropagate     Skip
              AdamW update
                    │
                    ▼
              Backpropagate
              AdamW update

So each full step generates 16 responses, followed by either zero or two optimizer updates.

## 2. How is reward measured?

The reward is calculated by deterministic Python functions in rlvr.py.

Each generated response receives either:

- 1.0 — accepted by the verifier.
- 0.0 — rejected by the verifier.

For example, consider this question:

> What is the capital of Norway?

| Attempt | Generated response | Reward |
|---|---|---:|
| 1 | Oslo | 1 |
| 2 | Stockholm | 0 |
| 3 | Oslo. | 1 |
| 4 | Copenhagen | 0 |
| 5 | Oslo | 1 |
| 6 | Helsinki | 0 |
| 7 | Oslo | 1 |
| 8 | Stockholm | 0 |

The group reward is:

        4
R_{A} = ─=0.5
        8

Your newer dataset also supports predefined natural-language answer forms, paired answers and several other task-specific verifiers.

A correct answer can still receive zero if it falls outside the accepted forms.

### What gets printed in the console?

Suppose the second question receives two correct answers.

| Question | Correct | Incorrect |
|---|---:|---:|
| A | 4 | 4 |
| B | 2 | 6 |
| Total | 6 | 10 |

The reported reward becomes:

┌────────────┐
│   6        │
│ R=──=0.375 │
│   16       │
└────────────┘

Reward 0.375

This is the accuracy of the current sampled batch, including groups that might subsequently be skipped.

It is not a running average over the epoch.

## 3. Why are some updates skipped?

This is probably the most important thing to understand about GRPO.

The model learns from differences in reward within the same question.

Consider these three questions.

### Question A — Too easy

> What is the capital of France?

Paris    1
Paris    1
Paris    1
Paris    1
Paris    1
Paris    1
Paris    1
Paris    1

Reward: 1.0
Mixed:  No
Action: SKIP

Every response succeeded. There is no relative preference signal.

### Question B — Too difficult

> In which year was the Treaty of Westphalia signed?

1756    0
1815    0
1642    0
1789    0
1645    0
1901    0
1650    0
1702    0

The correct answer is 1648.

Reward: 0.0
Mixed:  No
Action: SKIP

Every response failed. The network has no information about which particular attempt deserves reinforcement relative to the others.

### Question C — Ideal training opportunity

> What is the capital of Norway?

Oslo          1
Stockholm     0
Oslo          1
Copenhagen    0
Oslo          1
Helsinki      0
Oslo          1
Stockholm     0

Reward: 0.5
Mixed:  Yes
Action: LEARN

The model has demonstrated that it can produce the correct answer, but it does so inconsistently.

GRPO can reinforce the successful attempts.

## 4. The mathematics behind skipping

Your implementation calculates the advantage of each generated response.

   Rᵢ-μ
Aᵢ=────
    σ

Where:

- Rᵢ is the individual reward.
- μ is the mean reward for that question.
- σ is its reward standard deviation.

The actual implementation is:

def normalize(group):
    mean = sum(r.score for r in group) / len(group)

    std = math.sqrt(
        sum((r.score - mean) ** 2 for r in group)
        / len(group)
    )

    for r in group:
        r.advantage = (
            (r.score - mean) / std if std else 0.0
        )

    return bool(std)

For the Norway example:

μ=0.5, σ=0.5

| Response | Reward | Advantage |
|---|---:|---:|
| Oslo | 1 | +1 |
| Stockholm | 0 | −1 |
| Oslo | 1 | +1 |
| Copenhagen | 0 | −1 |
| Oslo | 1 | +1 |
| Helsinki | 0 | −1 |
| Oslo | 1 | +1 |
| Stockholm | 0 | −1 |

These advantages directly influence backpropagation.

If every reward is identical:

σ=0

Your code assigns every advantage zero and excludes the group from training.

It also skips optimizer.step() entirely when both questions have uniform rewards. This prevents AdamW momentum from changing weights despite the absence of a useful reward signal.

### Interestingly, rare successes receive stronger reinforcement

Suppose only one of eight attempts succeeds.

Rewards: [0, 0, 0, 0, 0, 0, 0, 1]

The normalized advantages become:

[-0.378, -0.378, -0.378, -0.378,
 -0.378, -0.378, -0.378, +2.646]

That single successful response receives a relatively strong positive learning signal.

## 5. What does Mixed mean?

With your batch size of two, there are three possible values for a full batch.

| Question A | Question B | Mixed | Optimizer updates |
|---|---|---:|---:|
| All wrong | All wrong | 0% | 0 |
| All correct | All wrong | 0% | 0 |
| All correct | All correct | 0% | 0 |
| Mixed | All wrong | 50% | 2 |
| Mixed | All correct | 50% | 2 |
| Mixed | Mixed | 100% | 2 |

Notice that even this situation:

Question A: 8/8 correct
Question B: 0/8 correct

Produces:

Reward 0.500 | Mixed 0.0% | skipped update

That's because advantages are computed independently for each question.

## 6. What is entropy?

Entropy measures how spread out the model's predicted token probability distribution is.

At every generation position, your model produces 8,192 logits. These are converted to probabilities through softmax.

Imagine a simplified vocabulary containing four possible tokens.

### Low entropy

The model strongly prefers one token.

Oslo          97%  █████████████████████████████
Stockholm      1%  ▎
Helsinki       1%  ▎
Copenhagen     1%  ▎

H≈0.168

### Medium entropy

Oslo          60%  ██████████████████
Stockholm     25%  ████████
Helsinki      10%  ███
Copenhagen     5%  ██

H≈1.033

### High entropy

Oslo          25%  ████████
Stockholm     25%  ████████
Helsinki      25%  ████████
Copenhagen    25%  ████████

H≈1.386

Every token is equally likely in this simplified example.

### The entropy formula

Your implementation uses Shannon entropy with natural logarithms.

┌───────────────────┐
│     8192          │
│  H=- ∑  pᵢln(pᵢ)  │
│     i=1           │
└───────────────────┘

The actual code is:

lp = logits.log_softmax(-1)

entropies.append(
    -(lp.exp() * lp).sum()
)

This is calculated for every generated token, including sampled termination tokens.

The reported entropy is then averaged across all generated tokens in the batch.

Your temperature of 0.8 is applied before calculating entropy.

## 7. How should you interpret entropy values?

With your vocabulary of 8,192 tokens, the theoretical maximum is:

Hₘₐₓ=ln(8192)≈9.01

An intuitive interpretation is the effective number of equally probable token choices:

N_{effective}=e^{H}

| Entropy | Effective token choices |
|---:|---:|
| 0.0 | 1.0 |
| 0.1 | 1.1 |
| 0.3 | 1.35 |
| 0.5 | 1.65 |
| 1.0 | 2.72 |
| 1.5 | 4.48 |
| 2.0 | 7.39 |
| 3.0 | 20.09 |
| 4.0 | 54.60 |
| 5.0 | 148.41 |
| 9.01 | ~8,192 |

An entropy of 0.3 means the model is generally generating quite predictable tokens.

However, entropy measures confidence and diversity of the token distribution, not factual correctness.

A model can be extremely confident that Stockholm is the capital of Norway.

Also, predictable punctuation, common sentence structures and your response end marker can significantly lower average entropy.

## 8. Looking at your actual previous RLVR training

I checked artifacts-2026-12-29/progress.csv.

These were your first three recorded steps:

| Step | Updates | Reward | Mixed | Entropy |
|---:|---:|---:|---:|---:|
| 1 | 2 | 0.0625 | 50% | 0.301 |
| 2 | 2 | 0.0000 | 0% | 0.496 |
| 3 | 2 | 0.0000 | 0% | 0.476 |

We can reconstruct what happened.

Step 1

- 16 generated responses.
- One correct response.
- One mixed question.
- Two optimizer updates.

Step 2

- 16 generated responses.
- Zero correct responses.
- No mixed questions.
- Optimizer skipped.

Step 3

- Same situation as step 2.
- Optimizer skipped.

The Updates counter is cumulative, which is why it remained at two.

## 9. How your adaptive question selection works

You're also using:

--adaptive-questions
--exploration-fraction 0.15

This introduces a second type of skipping, at the dataset level.

During the first epoch, every training question is sampled.

The trainer classifies each question into one of four states:

| State | Meaning |
|---|---|
| unseen | Hasn't been attempted yet |
| mixed | Some correct and some incorrect |
| all_right | Every attempt succeeded |
| all_wrong | Every attempt failed |

During subsequent epochs, the trainer prioritizes mixed questions and revisits a rotating 15% of the uniform groups.

Suppose your first epoch produces these hypothetical results:

| Classification | Questions |
|---|---:|
| Mixed | 3,000 |
| All correct | 2,000 |
| All wrong | 8,831 |
| Total | 13,831 |

Your second epoch would select:

3000+⌈10831×0.15⌉ =4625

Approximately 4,625 questions instead of 13,831, reducing generation workload by around 67%.

Previously unsuccessful questions can return to the mixed pool as the model improves.

## 10. What I would monitor during your training

| Metric | Desired behaviour |
|---|---|
| Reward | Improving on comparable questions |
| Mixed fraction | Enough mixed groups to sustain learning |
| Optimizer updates | Consistently increasing |
| Entropy | Avoid a rapid collapse toward zero |
| Gradient norm | Finite and reasonably stable |
| Validation accuracy | Increasing |
| Tokens/s | Stable |

There are a few particularly interesting combinations.

| Reward | Entropy | Possible interpretation |
|---|---|---|
| Increasing | Decreasing | Becoming more confident in successful answers |
| Increasing | Stable | Learning while retaining diversity |
| Low | High | Exploring without much success |
| Low | Very low | Confidently generating incorrect answers |
| High | Very low | Possible mastery or reward exploitation |
| Falling | Falling | Possible policy collapse |

One caveat is that adaptive selection deliberately changes the difficulty of the training distribution. Training reward could decrease even as the model improves.

The most important metric for your experiment is therefore held-out validation accuracy. The second most useful is the fraction of mixed groups, because that tells us how much of your expensive generation workload is actually contributing to learning.

mixed groups meaning?

A mixed group means the model answered the same question both correctly and incorrectly across multiple attempts.

You're using --group-size 8, so each question generates eight answers.

For example, What is the capital of Norway?

| Attempt | Answer | Reward |
|---|---|---:|
| 1 | Oslo | 1 |
| 2 | Stockholm | 0 |
| 3 | Oslo | 1 |
| 4 | Copenhagen | 0 |
| 5 | Oslo | 1 |
| 6 | Oslo | 1 |
| 7 | Helsinki | 0 |
| 8 | Oslo | 1 |

This is a mixed group. The model knows the answer but struggles to produce it consistently.

| Correct attempts | Classification | Learning occurs |
|---:|---|---|
| 0/8 | All wrong | ❌ |
| 1/8 | Mixed | ✅ |
| 2/8 | Mixed | ✅ |
| 3/8 | Mixed | ✅ |
| 4/8 | Mixed | ✅ |
| 5/8 | Mixed | ✅ |
| 6/8 | Mixed | ✅ |
| 7/8 | Mixed | ✅ |
| 8/8 | All correct | ❌ |

With your --batch-size 2, the console reports:

- Mixed 0% — neither question contributes to learning.
- Mixed 50% — one question contributes.
- Mixed 100% — both questions contribute.

Mixed groups are valuable because GRPO can directly reinforce the successful answers and discourage the unsuccessful ones.
  Worked for 9s • 3:41 PM


