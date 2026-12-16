# Part 5: Shortcuts and rare groups

In training, 95% of cows are on grass and 95% of camels are on sand. In the test data it is 50%.

## A. Why can worst-group accuracy be very low?
ERM minimises the average training loss. The background is an easy clue that is right 95% of the time,
so the model can lean on it. The rare groups (cow on sand, camel on grass) are too few to push back.
When test data looks like training data, overall accuracy stays high and hides these failures.
When the correlation drops to 50%, the failures show in the overall accuracy too.

## B. Group reweighting
A group is a (label, background) pair. Each sample is weighted by 1 / (size of its group), so all four
groups count equally in the loss. It needs group labels because the weight depends on the group:
without knowing the background we cannot tell which group a sample belongs to.

## C. Without background labels
Note: the assignment suggests Group DRO as an option, but standard Group DRO needs group labels.

**JTT (Just Train Twice).** Train an ERM model and note which training samples it gets wrong.
Train again with those samples upweighted, since they are likely to be from the rare groups.

**LfF (Learning from Failure).** Train one model that is encouraged to rely on easy clues.
Train a second model alongside it that puts more weight on the samples the first one struggles with.

## D. A real example
A pneumonia classifier for chest X-rays performed worse at outside hospitals in 3 of 5 comparisons.
It could identify which hospital an image came from, and pneumonia rates differed between hospitals.
Source: Zech et al. (2018), PLOS Medicine 15(11): e1002683, https://doi.org/10.1371/journal.pmed.1002683
(checked through a web search, not quoted from memory).

## Extra: simulation
This is a two-feature toy model, not real images. JTT's upweight factor (20) was fixed by hand.

| Method | Overall | Worst group |
|---|---|---|
| ERM (test with 95% match) | 0.954 | 0.332 |
| ERM (test with 50% match) | 0.671 | 0.341 |
| Group reweighting | 0.843 | 0.834 |
| JTT | 0.812 | 0.687 |

The last three rows use the 50% test set.

![Shortcut simulation](figures/05_shortcuts.png)