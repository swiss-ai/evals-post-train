# Thinking and reasoning effort

Every launcher takes the same two settings for the model under test, resolved and validated by
`scripts/common/thinking.py`:

| Flag | Meaning |
|---|---|
| `--enable-thinking` / `--no-enable-thinking` | The chat template's `enable_thinking` switch |
| `--reasoning-effort L` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` |

Nothing set means nothing sent: the model keeps its server-side default (a Qwen3 template thinks,
an opt-in template does not). The settings apply to the model under test only, not to judges,
graders or user simulators.

## By framework

| Framework | How the settings reach the model |
|---|---|
| lm-eval | Its own `--enable-thinking`, `--no-enable-thinking`, `--reasoning-effort` and `--thinking` ([lm-eval-harness.md](lm-eval-harness.md)) |
| Inspect | `--reasoning-effort L` for Inspect, plus `chat_template_kwargs` in `--extra-body` (merged with the sampling keys; a literal `-- --extra-body` replaces them) |
| EvalScope | `reasoning_effort` and `chat_template_kwargs` in `extra_body` of the generation config; they win over `--generation-config`. Not with `--completions` |
| Harbor | terminus-2 only: its `reasoning_effort` kwarg and `chat_template_kwargs` in `llm_kwargs.extra_body`; they win over your `--agent-kwarg` |
| tau2 | The agent model's litellm args (`reasoning_effort`, `extra_body`), merged over `--agent-llm-args`; the user simulator never gets them |
| AutomationBench | `--reasoning-effort` natively to `auto-bench`, plus `chat_template_kwargs` in `--extra-body` when `--api-base-url` is set |
| GDPval | The client's `reasoning_effort` and `extra_body` for the model under test; the judges never get them |

The effort is sent twice, as the request's `reasoning_effort` and as the template kwarg, because
servers differ in which one they read. The on/off switch is a template kwarg only.

## Apertus 2 on `/v1/chat/completions` (temporary)

Every framework sends chat requests (lm-eval for its generative tasks, under `--chat-format apertus2`
with the default `--api-endpoint auto`; [its other tasks](lm-eval-harness.md#apertus-2-native-format) it
renders itself), so the **server** has to render the Apertus 2 format and split the reasoning from
the reply. That is the vLLM plugin of `apertus-common` (PRs #5, #7, #9 and #11, merged), the same commit
`requirements/apertus2.txt` pins for lm-eval. Drop this section if the server image ships the plugin.

1. **Serve the model with the plugin.** The `vllm-apertus2-cuda` image does not contain it, so every
   node installs the pinned commit (`requirements/apertus2.txt`) from GitHub before `vllm serve`
   (compute nodes reach it), and the server gets the four `apertus2` options.
   A suite setup (`--suite`/`--setup` of `scripts/direct_serving/job.py`) does this itself through its launch block's `install`.
   With model-launch's `sml advanced`, for a launch like `examples/clariden/cli/swiss-ai/apertus2/chonk/`:

   ```bash
   sml advanced ... \
     --pre-launch-cmds "pip install -q --no-deps --force-reinstall --ignore-requires-python 'git+https://github.com/swiss-ai/apertus-common.git@c09824256f59ddd73fbad44a4a05395530c09eea'" \
     --framework-args "--model <checkpoint> ... --tokenizer-mode apertus2 --reasoning-parser apertus2 \
       --enable-auto-tool-choice --tool-call-parser apertus2"
   ```

   Without the install the server exits at startup with `invalid tool call parser: apertus2`.
   `sml advanced` does not set a QoS: for `highprio`, render the job with `--output-script`, add
   the `#SBATCH --qos` line, and `sbatch` it.
2. **Point the framework at it** like any served model: `--model <served name> --api-base-url ...`.

The server answers with the reasoning in a separate `reasoning` field. Notes:

- Apertus 2 always reasons: `--no-enable-thinking` did not change the output length, so for this
  model the thinking flags only pick the sampling profile ([sampling](sampling.md)).
- It thinks a lot even on trivial prompts, so give a large token budget. The Chonk launch has a
  context of 16384; an empty `content` with `finish_reason: length` means the budget ran out
  mid-thought.
- Harbor's terminus-2 agent assumes a very large context window. On a server with a smaller one it
  hits "Context length exceeded" and keeps falling back to summaries. Tell it the real limit:
  `--agent-kwarg 'model_info={"max_input_tokens": 16384}'` (the Chonk launch's context).
- A launch over two or more nodes can crash OpenTela (`file exists` on `~/.ocfcore`, then a
  nil-pointer panic) because the nodes share one peer ID and database through `$HOME`. The fix is
  model-launch PR #263 (OpenTela's `--ephemeral-identity` and `--datadir`, needs OpenTela v0.2.7).
  Until it lands, relaunch if it happens, or render the job with that branch.

Tested against Chonk: Inspect `gsm8k --limit 5` (5 of 5); EvalScope `live_code_bench --limit 3`
(2 of 3, no evaluation errors); Harbor `terminal_bench_2 --limit 1` with terminus-2 (the agent loop
ran for the full 15 minutes with the setting above and no endpoint errors; reward 0.0, an agent
timeout on a hard task). Not tested: tau2, tool calls (none of these use them), and whether the
scores match lm-eval's `--chat-format apertus2` path.

## What this does not do

It does not strip or measure the reasoning in the answer. Without a server-side reasoning parser
(`reasoning_content`), `<think>...</think>` stays in the text the framework scores; lm-eval's
`--thinking` is the only launcher option that strips it. `--chat-format apertus2` (lm-eval only, [overview](../README.md#chat-template))
renders thinking itself and refuses these flags.
