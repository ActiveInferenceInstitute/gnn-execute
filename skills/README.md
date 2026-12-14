# Active Inference Skills for gnn-execute

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Compare inference results](aii-compare-inference/SKILL.md) | Comparison table with input identity and tolerances | Task skill |
| [Qualify GNN native execution](aii-qualify-gnn-native-execution/SKILL.md) | Plan bound to input identities and backend | Task skill |
| [Validate a GNN model](aii-validate-gnn/SKILL.md) | Strict parser and type-check diagnostics | Prerequisite |
| [Validate a GNN model record](aii-validate-gnn-model-record/SKILL.md) | JSON record or structured read error with the exact CLI exit status | Task skill |

## Choose a workflow

- [gnn-execute-two-state-admission](https://github.com/ActiveInferenceInstitute/gnn-execute/blob/3b26a3f93fe602fbca75062df69f22ed5569d2cc/README.md) uses `local`. Catalogue status `pass`. Recorded run IDs `gnn-two-state-admission-controls`.
- [repo-1493329985](https://github.com/ActiveInferenceInstitute/gnn-execute/blob/3b26a3f93fe602fbca75062df69f22ed5569d2cc/docs/contract.md) uses `unspecified runtime`. Catalogue status `reference`. Documentary route.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/5e8317002b02f17a1f5b97f458027e85953b4a7d) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "5e8317002b02f17a1f5b97f458027e85953b4a7d" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target codex --out "$project" --repository ActiveInferenceInstitute/gnn-execute --dry-run
```

For Claude Code use `--target claude`. For Markdown that can be read without agent discovery use `--target portable`. An existing managed installation can be upgraded after inspecting conflicts. A fresh export to an empty staging directory gives an independent copy for comparison.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license and notices.
