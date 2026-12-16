---
description: Fetch the latest Label Studio dataset and run the full training pipeline on the AGX
argument-hint: "[champion] [extra instructions]"
---

Use the `agx-trainer` subagent to refresh the dataset from Label Studio and run the full
training pipeline on the AGX, following its procedure end to end. Extra instructions from
the user: $ARGUMENTS

If those instructions start with `champion`, put `mode=champion` in the subagent prompt
(retrain only the current champion model); otherwise put `mode=full`.

Relay its final report (scores, gate verdict, what needs committing) back to me.
