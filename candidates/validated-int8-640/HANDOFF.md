# Validated SuperShip candidate

This directory contains the single selected candidate: the 640-pixel selective INT8, batch-8, ten-decode-thread worker. It preserves the model architecture and original baseline weights, and includes source, engine, runtime libraries, build helpers, predictions, and raw evaluation logs. Public datasets are not included. Existing repository-root files are the earlier implementation.

The candidate was independently extracted and rebuilt on the tested RTX 4090 server. On the 200-image public reference set, the official three end-to-end times were 0.216797577, 0.216898017, and 0.236014281 seconds (median 0.216898017); AP50 was 0.7883334511, versus 0.7934734480 for the same-set official baseline. On the 1,030-image validation set, AP50 was 0.9155649397, versus 0.9170396598 for the same-set baseline. The baseline reference median was 3.910356650 seconds under the recorded conditions. These public results do not establish hidden-set accuracy or rank.

For exact requirements, reproduction commands, offline checks, engine rebuild details, and limitations, read [README_REPRODUCE.md](README_REPRODUCE.md). Run `sha256sum -c SHA256SUMS` from this directory to check the preserved package. Raw candidate and baseline logs are under `evidence/`, including all three reference scores and validation scoring. The predictions required by the evidence checks are in `output/`.

The user has authorized storing this candidate in the specified private team repository. The historical no-external-sharing sentence in README_REPRODUCE.md predates that authorization. No competition submission, dry-run, or REPORT submission has been authorized.
