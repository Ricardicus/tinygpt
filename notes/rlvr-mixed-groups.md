# Understanding mixed groups in TinyGPT

A **group** is a set of responses the model generates for one question. A
**mixed group** contains at least one response the verifier accepts and at
least one it rejects.

## One question, eight attempts

With `--group-size 8`, the model answers *What is the capital of Norway?*
eight times. Suppose the verifier accepts Oslo and awards one point for a
correct answer.

| Attempt | Answer | Reward |
|---:|---|---:|
| 1 | Oslo | 1 |
| 2 | Stockholm | 0 |
| 3 | Oslo | 1 |
| 4 | Copenhagen | 0 |
| 5 | Oslo | 1 |
| 6 | Oslo | 1 |
| 7 | Helsinki | 0 |
| 8 | Oslo | 1 |

Five answers passed, so the group's average reward is **5/8 = 0.625**.
The group counts as **one mixed group** because it contains both scores.

## Why GRPO skips some groups

GRPO compares each response with the other attempts at the same question.
It subtracts the group's mean reward from each score and divides by the
group's standard deviation. This gives each response an *advantage*.
In the example, accepted answers get a positive advantage and rejected
answers get a negative one.

When all eight scores match, the standard deviation is zero. TinyGPT sets
every advantage to zero and skips that group. Even eight different wrong
answers produce the same reward, so the verifier gives GRPO no basis for
preferring one over another.

| Accepted answers | Group classification | Contributes to the update? |
|---:|---|---|
| 0 of 8 | All wrong | No |
| 1 to 7 of 8 | Mixed | Yes |
| 8 of 8 | All correct | No |

## Reading the training log

`Reward` measures the fraction of **responses** accepted in the batch.
`Mixed` measures the fraction of **questions** with both accepted and
rejected responses. With `--batch-size 2 --group-size 8`, a full batch
contains two questions and 16 responses.

| Question A | Question B | Reward | Mixed | What happens |
|---|---|---:|---:|---|
| 8 of 8 | 0 of 8 | 0.500 | 0% | Skip the optimizer step |
| 5 of 8 | 0 of 8 | 0.312 | 50% | Train on A only |
| 5 of 8 | 3 of 8 | 0.500 | 100% | Train on both |

The first and last batches have the same reward. Only the last one gives
GRPO a way to compare successful and unsuccessful attempts within each
question.

With `--policy-epochs 2`, a batch containing any mixed groups advances
`Updates` by two. A skipped batch advances `Step` while `Updates` stays
unchanged. To see which responses passed, inspect the `responses`,
`rewards` and `advantages` fields in the file supplied to `--log-rollouts`.

See [the training guide](../details.md#train-with-grpo) for the full command
and [grpo.py](../grpo.py) for the implementation.
