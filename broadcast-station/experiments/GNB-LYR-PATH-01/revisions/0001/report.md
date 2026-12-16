# Which omissions survive changes in word matching?

This exploratory scoring follow-up to [GNB-LYR-RETRO-01](https://github.com/kaotickj/applied-computational-audio-research/tree/247a2c2f345b027d8fc5fbed51cec51a070c6f11/broadcast-station/experiments/GNB-LYR-RETRO-01/revisions/0001) concerns the audio-only recognition component of ACAR issue 46 and the metric edge cases in issue 31. Its baseline reported very different counts for the deleted suffix of one exposed song using two spacing conventions. Could a different optimal traceback alone explain the difference?

## Method

Use the prior full-length prediction and cleaned author sheet, verified against local hashes. Retain the original scorer and normalization from the cited report. Following [ACAR methodology](https://github.com/kaotickj/applied-computational-audio-research/blob/fea21268e438b4530d08bd67bce14293d6d26b1e/methodology/README.md), preserve all errors and distinguish recognition from acoustic timing. No new inference, reference correction or training occurred. The Handy revision identifies the project baseline only.

At each word-edit grid cell keep all minimum-cost predecessors. Sum path counts, intersect deleted-position sets to find certain deletions, and take their union for possible deletions. Track extremes of deletion totals and trailing deleted reference words. A diagonal resets the suffix, a deletion extends it and an insertion does not consume reference words. With fixed edit cost and sequence lengths, insertions and substitutions follow from total deletions. Report extrema independently. An index in the whole-line list means every token of that one-based nonempty reference line is deleted on every optimal path under that tokenization.

The supplied validate.py directly enumerates every operation sequence for the Cartesian product of binary-token references of length 1 through 4 and candidates of length 0 through 4. It checks count, cost, deletion positions and component ranges against the compact algorithm. Execute with Python 3.11 or newer, assertions enabled. Run path_bounds.py with the same arguments as score.py. See results.json for test counts and both analyses.

## Interpretation limits

An unambiguous deletion in this metric is a property of the two texts. It cannot establish whether the performance departed from the sheet or whether a particular vocal was present at any timestamp. Repeated lines and spacing can shift apparent error locations. The optional mapping is specific to one exposed spelling convention. Neither diagnostic validates a recognition threshold, automated patch, acoustic detector, timing model or a new population. Restricted material remains private. Public code supports synthetic reproduction. AI assistance from ChatGPT and Codex covered design, code and reporting.
