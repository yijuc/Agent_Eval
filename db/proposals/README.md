# Proposals

Pending database changes written by tools (`db ingest-trial`, `record` for a finished job, and
the upstream scanner). Review one with `python3 scripts/quant_cli.py db apply --proposal <file>`
and apply it with `--confirm --by "<name>"`. Applied and rejected proposals stay here as the
change log. A proposal whose records bring files, such as the per-item results of an accuracy
run, keeps them in a folder named after it, `<proposal id>.files/`; applying copies each file next
to its record. See [docs/database.md](../../docs/database.md#changing-the-database).
