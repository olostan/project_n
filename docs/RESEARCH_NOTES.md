# Research notes: first local experiments

These are exploratory results from one participant and a small number of recording days, fewer than the [evaluation contract](EVALUATION_V2.md) requires. They do not answer H1, are not clinical findings, and may not hold for anyone else. They are recorded so that later work can reuse what worked and avoid what did not.

The experiments ran on a trusted local computer, outside this repository. This page holds only synthetic results and aggregate measures of how well the methods performed. It leaves out recordings, features, labels, descriptions, dates, and anything the experiments suggested about the participant's behaviour. The scripts are not in the repository, so these numbers cannot be reproduced from it.

## Summary

| Question | Answer so far |
| --- | --- |
| Can a general vision-language model see brief movements? | Only with enough frames; eight frames per clip are not enough |
| Are its descriptions reliable? | Repeatable for body and situation, not for mood. Accuracy is barely tested, and a reviewer found repeated movements missing |
| Can a small model tell the participant's sounds from other sounds? | Moderately, and better for sounds longer than one second |
| Do its hidden layers group similar sounds? | Better than chance and better than hand-made features, with an important caveat |
| Do similar sounds occur in similar scenes? | Inconclusive |
| Can slow whole-body rhythm be measured without a language model? | Yes on synthetic video; not yet checked on real video |

## Seeing movement

A local Qwen vision model was tested on synthetic video of a moving figure.

| Input | Result |
| --- | --- |
| Movement throughout the clip, 8 or 24 frames | Noticed in 12 of 12 |
| 3 s movement inside an 88 s clip, 8 frames | Noticed in 0 of 3 |
| The same clip at 4 frames per second | Noticed in 3 of 3, described vaguely |
| The same clip in 8 s windows at 8 frames per second | Noticed in 2 of 2, with correct times |

**Lesson:** sample densely in short windows, crop to the person, and include a frozen picture as a control. The model reported an event in one frozen picture.

A self-supervised video encoder (V-JEPA 2) could match movements across synthetic rooms, but the room often dominated unless the video was cropped and room averages were removed. It estimated movement speed with an error of about 0.3 Hz, against about 0.01 Hz for direct measurement. **Measure speed and rhythm directly; use embeddings for similarity.**

### Descriptions

The model described short windows at the full frame rate, cropped to the person plus 20%, and was not told about sound. Twenty windows were described again after a shift of 0.25 s, and each new description was matched against the originals.

| Part of the description | Matched to its own original |
| --- | --- |
| Situation | 80% |
| Body movement | 70% |
| Guessed mood | 15% |

- Repeatable does not mean correct. A person must check a sample against the video.
- **Mood guesses are not usable** and must not become labels.
- A description that omits a movement cannot be used to test whether that movement relates to sound.

### Measuring slow rhythm directly

Dense optical flow inside a fixed crop gives a movement signal for each part of the body. A window counts as slow whole-body rhythm when one frequency between 0.3 and 1.8 Hz dominates, it repeats from cycle to cycle, and most of the upper body shares it.

| Synthetic movement | Marked as whole-body rhythm |
| --- | --- |
| Side to side, or toward and away from the camera | 100% |
| One hand only, walking, or still | 0% |
| Irregular fidgeting | 3-10% |

On real video the marked share was no higher than the synthetic false-positive rate, so no conclusion is drawn. A blinded review of marked, near-miss and random windows comes first.

## Recognising whose sound it is

Sounds were cut automatically and labelled by listening. Two reviewers agreed on 109 of 120 shared sounds (Cohen's kappa 0.82). Scores below are for days left out of training.

- A linear classifier on frozen audio features (AST, trained on AudioSet) reached an ROC AUC of about 0.80 with 200 labels, and 0.81-0.84 with 400, depending on the features. Fine-tuning gave 0.83, no clear gain.
- Another 200 deliberately difficult labels raised the score on difficult sounds from 0.58 to 0.73, but lowered it on the representative set from 0.84 to 0.81.
- For sounds longer than one second, about 80% were found and about 80% of detections were right. This rests on only 26 examples.

**Lesson:** more labels of the same distant audio bring diminishing returns. Close recordings are the more promising next source. Keep a representative test set apart from the difficult examples.

## Grouping sounds without naming features

The idea was to train a network on a simple question, whose sound it is, and then use an earlier layer as the description of the sound.

The sibling test asks whether two sounds from the same clip are closer than sounds from different clips. Chance is 50%.

| Representation | Sibling score |
| --- | --- |
| Self-supervised features trained on the participant's sounds | 54% |
| Rules for the shape of pitch and loudness | 57% |
| Averages of pitch, length and loudness | 59% |
| Speech and vocalisation encoders (HuBERT and voc2vec) | 61% |
| Last layer of the classifier network | 67% |
| **Layer 9 of the classifier network** | **69% (95% interval 64-74%)** |

- Layer 9 scored the same before and after training on the participant's sounds, so the benefit came from general audio pretraining.
- Sounds from one clip share background noise. Part of the score may be the room rather than the voice.
- Three or four groups were stable under resampling (0.81 and 0.75), but have no known meaning. They must not be named.
- Self-supervised training recognised altered copies of unseen sounds 97-99% of the time and still had the weakest sibling score. **A good training score did not mean a useful representation.**

## Do similar sounds occur in similar scenes?

For 111 sounds, similarity between sounds was compared with similarity between scene descriptions. Only pairs from different clips were used, and whole clips were shuffled within each camera to estimate chance.

| Check | Body movement | Situation |
| --- | --- | --- |
| Main comparison | +0.086, p < 0.001 | +0.051, p = 0.002 |
| Allowing for position, size, loudness, pitch and time of day | +0.072, p < 0.001 | +0.042, p = 0.002 |
| Pairs from different days only | +0.061, p < 0.001 | +0.040, p = 0.015 |
| **Sounds confirmed by a person only** | **+0.032, p = 0.24** | **+0.008, p = 0.78** |

Values are partial rank correlations; p-values are corrected across the outcomes tested together.

**Conclusion: inconclusive.** The link survived the simple alternative explanations but was not shown for confirmed sounds. That check had fewer pairs, and its estimates were also smaller. The other sounds were chosen by the classifier and may include other people or room noise.

A separate comparison of whole-body rhythm during sound and during silence had only nine usable clips and is also inconclusive. Silent periods were too rare to serve as the only comparison.

## Rules for the next round

1. Confirm the source of a sound before using it to test a hypothesis. A confident classifier is not confirmation.
2. Write down the comparison and the decision rule before looking at results.
3. Treat clips and days, not windows, as independent. Shuffle whole clips.
4. Validate each measurement on synthetic signals, then by blinded review, before relating it to anything else.
5. Include controls that should show nothing: a frozen picture, other people's sounds, shuffled clips.
6. Repeat a promising result unchanged on new days before giving it meaning.
7. Let models propose groups, and let people judge concrete clips. Do not ask caregivers to invent categories.

## Open questions

- Does the scene link hold when every sound is confirmed, and on new days?
- Does the rhythm measurement agree with blinded review of real video?
- Do close recordings improve source recognition in distant audio?
- How much of the sibling score remains when background noise is matched?
