<!--
Thanks for the pull request. Please read CONTRIBUTING.md first: maintainers pick up changes that arrive with the
evidence below and land them through the weekly release. Empty sections get the `needs-evidence` label.
Every commit needs a DCO sign-off (`git commit -s`).
-->

## What changed

<!-- What the change does and why. Link a discussion or upstream llama.cpp PR if there is one. -->

## Hardware and OS

<!-- Every machine you measured on: GPU or SoC, driver or OS version, CUDA or Xcode version, build flags. -->

## Commands

<!-- The exact commands you ran (build, tests, benchmarks), so someone else can rerun them. -->

## Correctness

<!--
- test-backend-ops output for every op you touched (name the backend), before and after.
- For numerics changes: perplexity or KL divergence against the unchanged build on the same model and text.
- For changes you describe as bitwise identical: sha256 of the full logits, before and after.
-->

## Performance

<!--
llama-bench (or the server benchmark you used) on one machine, alternating the base and patched builds, with the
model, quantization, prompt sizes and batch sizes. Say what got slower too.
Write "not a performance change" if it is not one.
-->

## Checklist

- [ ] Every commit is signed off (DCO).
- [ ] I have the right to contribute this under the MIT license.
- [ ] I described any AI assistance I used.
