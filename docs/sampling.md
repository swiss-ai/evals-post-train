# Sampling

One policy sets how the model under test is sampled, in every framework launcher:
`configs/sampling_defaults.json`, read by `scripts/common/sampling.py`. Flags override it.

```json
{
  "profiles": {"thinking": {"temperature": 0.6, "top_p": 0.95}, "non_thinking": {"temperature": 0.0},
               "greedy": {"temperature": 0.0}},
  "modes": {"thinking": "thinking", "non_thinking": "non_thinking"},
  "frameworks": {"lm_eval": "thinking", "inspect": "thinking", "evalscope": "thinking",
                 "harbor": "thinking", "tau2": null, "bfcl": null, "lmms_eval": "greedy",
                 "automation_bench": null}
}
```

`modes` names the profile of each thinking mode (below); `frameworks` names the profile a launcher
uses when the run asks for no mode (`null`: none).

## Thinking mode

The thinking flags every launcher already takes choose the profile, so a thinking and a non-thinking
run are sampled differently without a second flag:

| Flags | Mode | Profile |
|---|---|---|
| `--enable-thinking`, or `--reasoning-effort` other than `none` | thinking | `modes.thinking` |
| `--no-enable-thinking`, or `--reasoning-effort none` | non-thinking | `modes.non_thinking` |
| neither | none | the framework's default from `frameworks` |

The on/off switch wins over an effort given with it. `non_thinking` is greedy for now. tau2 has no
default, but a thinking flag gives it the mode's profile. Base models have no thinking tokens and are
not covered: lm-eval's base-model and pretrain suites keep the task yaml's own setting.

A sampler that is not set stays out of the request, so the server's own default applies: vLLM takes
it from the model's `generation_config.json` (for example top-k 20 for Qwen3.8-27B) and otherwise
leaves top-k, min-p and the repetition penalty off. The sampling applies to the model under test
only, not to judges, graders or user simulators.

## Flags

Every launcher takes the same flags:

| Flag | Meaning |
|---|---|
| `--temperature V` | Sampling temperature (`0` is greedy) |
| `--top-p V` | Nucleus sampling, in (0, 1] |
| `--top-k V` | Keep the k most likely tokens, an integer >= 1 |
| `--min-p V` | Drop tokens below `V` times the best token's probability |
| `--repetition-penalty V` | Divide (positive) or multiply (negative) the logit of tokens already seen, `V` > 1 penalises |
| `--sampling-profile P` | A profile of the config (`thinking`, `greedy`) instead of the framework's default |
| `--sampling-config F` | Another config file instead of `configs/sampling_defaults.json` |

`none` leaves one out (`--top-p none`). Precedence, strongest first: the flags, `--sampling-profile`,
the profile of the thinking mode, the framework's default profile. The run's log prints the resolved values. Temperature 0
on a thinking run prints a warning: reasoning models loop and truncate under greedy decoding.

## By framework

| Framework | Default | How the values reach the model |
|---|---|---|
| lm-eval | Thinking runs (`--thinking`, `--enable-thinking`, `--chat-format apertus2`): `thinking`. Other runs stay greedy (task yaml), so the base-model and pretrain suites do not change. `--temperature` turns sampling on for them. | `--gen_kwargs`; flags are exported as `THINK_*` (`NOTHINK_*`) and recorded in the run configuration |
| Inspect | `thinking` | `--temperature`, `--top-p`, `--top-k`; top-k again, min-p and repetition penalty in `--extra-body`, since Inspect's `openai-api` provider does not send top-k (a literal `-- --temperature ...` still wins) |
| EvalScope | `thinking` (EvalScope's own default is greedy) | `generation_config`: `--generation-config` over the defaults, the flags over both; min-p in `extra_body` |
| Harbor | `thinking`, terminus-2 only | `--ak temperature=...` and `--ak llm_kwargs=...` (`extra_body`); your own `--agent-kwarg` wins over the defaults, the flags win over both. Other agents get no defaults and refuse the flags |
| BFCL | none: bfcl-eval's own temperature of 0.001 and no other setting unless you pass one | `temperature` goes to the handler; `top_p` and the thinking settings are request arguments, the rest in `extra_body` (`scripts/custom/run_bfcl.sh`) |
| tau2 | none: no setting is sent unless you pass one (tau2-bench's own default is temperature 0, but the script's `--agent-llm-args` replaces it) | merged over `--agent-llm-args`: `temperature`, `top_p`, the rest in `extra_body` |
| lmms-eval | `greedy` (multimodal benchmarks, non-thinking) | `--gen_kwargs`: temperature and top-p only; the runner refuses a profile with other samplers ([details](lmms-eval.md)) |
| AutomationBench | none: upstream/paper default sends no temperature or top-p override unless you pass one | merged into `--extra-body` (`scripts/custom/run_automation_bench.sh`); explicit `--extra-body` overrides on top |

Not covered: the GDPval runner (`scripts/custom/run_gdpval.sh`) fixes its own `max_tokens`.

## Other settings

`MAX_NEW_TOKENS` (32768 for thinking and reasoning-effort runs; the window, where each request is clamped to the window minus its prompt), `API_NUM_CONCURRENT` and
`API_MAX_RETRIES` of lm-eval stay environment variables
([details](lm-eval-harness.md)). Repeated sampling (mean@k, pass@k) is a separate policy.
