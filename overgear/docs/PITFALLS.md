# overgear pitfalls

Every mistake so far that cost a measurement, an arm or a session. Read this list before the first arm, and open the entry whose words meet yours: it
has the symptom, the date, and the guard that prevents it now (the function that refuses, waits or labels) or what you must check yourself.

## The machine, its memory and the card

- [A recursive grep over the lab wrecked two arms](pitfalls/machine.md#a-recursive-grep-over-the-lab-wrecked-two-arms)
- [`pkill -f` killed the agent's own shell](pitfalls/machine.md#pkill--f-killed-the-agents-own-shell)
- [KFD pauses mistaken for noise or for the setting](pitfalls/machine.md#kfd-pauses-mistaken-for-noise-or-for-the-setting)
- [Swap bursts at resident starts](pitfalls/machine.md#swap-bursts-at-resident-starts)
- [The local model did not load again after a series](pitfalls/machine.md#the-local-model-did-not-load-again-after-a-series)
- [`hipHostRegister` did not pin the memory](pitfalls/machine.md#hiphostregister-did-not-pin-the-memory)
- [A launcher restart changes the tunnel address](pitfalls/machine.md#a-launcher-restart-changes-the-tunnel-address)
- [An overgear that was killed with SIGKILL leaves its engine](pitfalls/machine.md#an-overgear-that-was-killed-with-sigkill-leaves-its-engine)
- [The local model's own engine makes the memory look short](pitfalls/machine.md#the-local-models-own-engine-makes-the-memory-look-short)
- [A CPU reference beside the launcher's model sends it into swap](pitfalls/machine.md#a-cpu-reference-beside-the-launchers-model-sends-it-into-swap)
- [The swap guard stopped arms that had memory to spare](pitfalls/machine.md#the-swap-guard-stopped-arms-that-had-memory-to-spare)
- [The same step was started again after a power-off, and the cause was written down as known](pitfalls/machine.md#the-same-step-was-started-again-after-a-power-off-and-the-cause-was-written-down-as-known)
- [A faster read of the prompt made every token of the answer slower, through memory that nobody used any more](pitfalls/machine.md#a-faster-read-of-the-prompt-made-every-token-of-the-answer-slower-through-memory-that-nobody-used-any-more)
- [The first long prompt was slow, because memory of the card had gone to the RAM](pitfalls/machine.md#the-first-long-prompt-was-slow-because-memory-of-the-card-had-gone-to-the-ram)
- [A model was refused for what an idle desktop holds](pitfalls/machine.md#a-model-was-refused-for-what-an-idle-desktop-holds)
- [A series ran on half of the processor, because its terminal had been left there](pitfalls/machine.md#a-series-ran-on-half-of-the-processor-because-its-terminal-had-been-left-there)

## How a speed is measured

- [Frozen prompts flatter code by about 25 %](pitfalls/measuring.md#frozen-prompts-flatter-code-by-about-25-)
- [The timing counters cost nothing, and one bad arm looked like their cost](pitfalls/measuring.md#the-timing-counters-cost-nothing-and-one-bad-arm-looked-like-their-cost)
- [Warm-up runs are not timed](pitfalls/measuring.md#warm-up-runs-are-not-timed)
- [A repeated prompt hits the engine's prompt cache](pitfalls/measuring.md#a-repeated-prompt-hits-the-engines-prompt-cache)
- [The old arm that runs last drifts below the one that runs first](pitfalls/measuring.md#the-old-arm-that-runs-last-drifts-below-the-one-that-runs-first)
- [The first arm of a series reads the model file from the disk](pitfalls/measuring.md#the-first-arm-of-a-series-reads-the-model-file-from-the-disk)
- [The first arm of a series ran 10 to 13 % slower](pitfalls/measuring.md#the-first-arm-of-a-series-ran-10-to-13--slower)
- [An arm was DISTURBED by the tail of its own warm-up read](pitfalls/measuring.md#an-arm-was-disturbed-by-the-tail-of-its-own-warm-up-read)
- [The loggers slow decode by a fifth](pitfalls/measuring.md#the-loggers-slow-decode-by-a-fifth)
- [A prompt's time counted in a decode step](pitfalls/measuring.md#a-prompts-time-counted-in-a-decode-step)
- [An arm that the hold refused stopped the whole series](pitfalls/measuring.md#an-arm-that-the-hold-refused-stopped-the-whole-series)
- [A burst of other programs was blamed for requests that had ended before it](pitfalls/measuring.md#a-burst-of-other-programs-was-blamed-for-requests-that-had-ended-before-it)
- [Three rounds of single runs were read while another job ran its tests](pitfalls/measuring.md#three-rounds-of-single-runs-were-read-while-another-job-ran-its-tests)
- [Every version of a patch read at one speed: the script had lost a variable](pitfalls/measuring.md#every-version-of-a-patch-read-at-one-speed-the-script-had-lost-a-variable)
- [One run of each build, in order, read five shapes 12 to 14 % slower that were not](pitfalls/measuring.md#one-run-of-each-build-in-order-read-five-shapes-12-to-14--slower-that-were-not)
- [Both builds ran the same libraries, and the bench said that they were equal](pitfalls/measuring.md#both-builds-ran-the-same-libraries-and-the-bench-said-that-they-were-equal)
- [The replay of a trace promised a gain, and the engine did not give it](pitfalls/measuring.md#the-replay-of-a-trace-promised-a-gain-and-the-engine-did-not-give-it)
- [A cache that lost on the old disk was left alone on a disk eleven times faster](pitfalls/measuring.md#a-cache-that-lost-on-the-old-disk-was-left-alone-on-a-disk-eleven-times-faster)

## The options of an engine

- [Arms run with `--ple-io direct` instead of the launcher's `--ple-io mmap`](pitfalls/settings.md#arms-run-with---ple-io-direct-instead-of-the-launchers---ple-io-mmap)
- [The server dropped `--draft`](pitfalls/settings.md#the-server-dropped---draft)
- [The launcher's K/V q4_0 costs decode speed on a small model](pitfalls/settings.md#the-launchers-kv-q4_0-costs-decode-speed-on-a-small-model)
- [A Strata arm's extra_argv reaches the server, not the engine](pitfalls/settings.md#a-strata-arms-extra_argv-reaches-the-server-not-the-engine)
- [An env key the Strata adapter sets is applied after the arm's](pitfalls/settings.md#an-env-key-the-strata-adapter-sets-is-applied-after-the-arms)
- [llama.cpp reads an underscore as a hyphen: `--ctx_size` passed a table of exact spellings](pitfalls/settings.md#llamacpp-reads-an-underscore-as-a-hyphen---ctx_size-passed-a-table-of-exact-spellings)
- [Strata engine flags in `config_patch` could change the context or the model](pitfalls/settings.md#strata-engine-flags-in-config_patch-could-change-the-context-or-the-model)
- [A `config_patch` outside the engine's section moved the device](pitfalls/settings.md#a-config_patch-outside-the-engines-section-moved-the-device)
- [`GGML_VK_PERF_LOGGER=0` still turns the logger on](pitfalls/settings.md#ggml_vk_perf_logger0-still-turns-the-logger-on)
- [`strata-inkling` prints no window lines](pitfalls/settings.md#strata-inkling-prints-no-window-lines)
- [An arm could run on another GPU through a route no list named](pitfalls/settings.md#an-arm-could-run-on-another-gpu-through-a-route-no-list-named)
- ["Thinking off" was not off for a model whose template has no switch](pitfalls/settings.md#thinking-off-was-not-off-for-a-model-whose-template-has-no-switch)
- [An effort that the chat template does not know ended every request with an error](pitfalls/settings.md#an-effort-that-the-chat-template-does-not-know-ended-every-request-with-an-error)
- [A rule for one model switched off what the others had](pitfalls/settings.md#a-rule-for-one-model-switched-off-what-the-others-had)

## Answers, numerics and profiles

- [llama.cpp has no reproducible mode](pitfalls/answers.md#llamacpp-has-no-reproducible-mode)
- [A duel identified its files by size alone](pitfalls/answers.md#a-duel-identified-its-files-by-size-alone)
- [The refusal judge counted a caution as a refusal, and lost 133 minutes to an interruption](pitfalls/answers.md#the-refusal-judge-counted-a-caution-as-a-refusal-and-lost-133-minutes-to-an-interruption)
- [A wrong file passed `quality`, was offered as a reference, or was refused for its name](pitfalls/answers.md#a-wrong-file-passed-quality-was-offered-as-a-reference-or-was-refused-for-its-name)
- [A faster engine variant read +24 % and did not compute the model](pitfalls/answers.md#a-faster-engine-variant-read-24--and-did-not-compute-the-model)
- [A limit on agreement taken from other texts failed a sound engine](pitfalls/answers.md#a-limit-on-agreement-taken-from-other-texts-failed-a-sound-engine)
- [A share of a step was made of two instruments that count the step in two ways](pitfalls/answers.md#a-share-of-a-step-was-made-of-two-instruments-that-count-the-step-in-two-ways)
- [The shares of one graph were put over the time of another](pitfalls/answers.md#the-shares-of-one-graph-were-put-over-the-time-of-another)
- [The same build with another batch size was taken for the noise of a correct engine](pitfalls/answers.md#the-same-build-with-another-batch-size-was-taken-for-the-noise-of-a-correct-engine)
- [The card's bandwidth was the program's and not the card's, and every floor was too high](pitfalls/answers.md#the-cards-bandwidth-was-the-programs-and-not-the-cards-and-every-floor-was-too-high)
- [One small product was rounded, and the numerics refused a change that was 12 % faster](pitfalls/answers.md#one-small-product-was-rounded-and-the-numerics-refused-a-change-that-was-12--faster)
- [The profile read a step where the text is short, and nobody saw the attention grow](pitfalls/answers.md#the-profile-read-a-step-where-the-text-is-short-and-nobody-saw-the-attention-grow)

## Engines, builds and code jobs

- [`exec` with no driver model started Claude Code on an arbitrary model](pitfalls/code-jobs.md#exec-with-no-driver-model-started-claude-code-on-an-arbitrary-model)
- [The executor's allow-list restricted nothing](pitfalls/code-jobs.md#the-executors-allow-list-restricted-nothing)
- [The pinned checkouts are shallow, hold the patches uncommitted, and a build names its own directory](pitfalls/code-jobs.md#the-pinned-checkouts-are-shallow-hold-the-patches-uncommitted-and-a-build-names-its-own-directory)
- [A pin edited by hand while a batch runs stops the batch's jobs](pitfalls/code-jobs.md#a-pin-edited-by-hand-while-a-batch-runs-stops-the-batchs-jobs)
- [`llama-server` alone does not identify a llama.cpp build](pitfalls/code-jobs.md#llama-server-alone-does-not-identify-a-llamacpp-build)
- [The escape check cannot tell a driver from the user editing the firemine repository during a batch](pitfalls/code-jobs.md#the-escape-check-cannot-tell-a-driver-from-the-user-editing-the-firemine-repository-during-a-batch)
- [Parallel test suites collide on fake-engine ports](pitfalls/code-jobs.md#parallel-test-suites-collide-on-fake-engine-ports)
- [The `claude` driver inherited the user's session and worked on the local engine](pitfalls/code-jobs.md#the-claude-driver-inherited-the-users-session-and-worked-on-the-local-engine)
- [A driver that could read the repository could read the answer of an exam](pitfalls/code-jobs.md#a-driver-that-could-read-the-repository-could-read-the-answer-of-an-exam)
- [A check that no variant can pass burned three attempts, and a ktrace build that needed `ROCM_PATH`](pitfalls/code-jobs.md#a-check-that-no-variant-can-pass-burned-three-attempts-and-a-ktrace-build-that-needed-rocm_path)
- [The one job of a night that passed had been checked on other kernels](pitfalls/code-jobs.md#the-one-job-of-a-night-that-passed-had-been-checked-on-other-kernels)
- [Seven exams of seven passed, and both tables of the next models did not](pitfalls/code-jobs.md#seven-exams-of-seven-passed-and-both-tables-of-the-next-models-did-not)
- [The brain was asked twelve times for a part that it had written right the first time](pitfalls/code-jobs.md#the-brain-was-asked-twelve-times-for-a-part-that-it-had-written-right-the-first-time)
- [The first real model stopped a right engine three times, and the fault that a reader sees was in no number](pitfalls/code-jobs.md#the-first-real-model-stopped-a-right-engine-three-times-and-the-fault-that-a-reader-sees-was-in-no-number)
- [An expression in a constant made a shader that crashed the driver](pitfalls/code-jobs.md#an-expression-in-a-constant-made-a-shader-that-crashed-the-driver)
