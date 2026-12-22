---
name: agx-train
description: "Fetch the latest Label Studio dataset and run the full training pipeline on the Jetson AGX Orin via the agx-trainer subagent. Usage: /agx-train [champion]"
user-invocable: true
---

Spawn the `agx-trainer` subagent (agents.spawn with config_name "agx-trainer") to refresh the
dataset from Label Studio and run the full training pipeline on the AGX, following its
procedure end to end.

The user's message is the literal invocation (for example `/agx-train champion`): treat any
words after `/agx-train` as extra instructions and pass them along to the subagent.

- If those instructions start with `champion`, put `mode=champion` in the subagent prompt
  (retrain only the current champion model).
- Otherwise put `mode=full`.

Wait for the subagent's result, then relay its final report (per-variant timings, fold
scores, int8 gate verdict, what needs committing) back to the user.
