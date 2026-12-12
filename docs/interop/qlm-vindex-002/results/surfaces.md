# What each command does with an index 5 container (FR)

Made by `interop/tools/surfaces.py`, 2026-12-12. 0.5.0 is the installed `larql`, `vindex` 0.8.0 and `larql-server`; base is `74cd7e49c`; branch is this work on it.
Base and branch gave the same text for every command. "(ordinary)" = the command, as called here, also fails on an ordinary GPT-2 container, so it proves nothing about version 5.

| command | 0.5.0 / vindex 0.8.0 | base and branch |
|---|---|---|
| vindex3 inspect | refused, names the version | refused, names the version |
| vindex3 inspect --verify | refused, names the version | refused, names the version |
| vindex3 references | refused, names the version | refused, names the version |
| vindex3 ops | refused, names the version | refused, names the version |
| vindex3 exec | refused, names the version | refused, names the version |
| vindex3 observe | refused, names the version | refused, names the version |
| vindex3 sensitivity | refused, names the version | refused, names the version |
| vindex3 token-bank export | refused, another reason (ordinary) | refused, another reason (ordinary) |
| run | refused, names the version | refused, names the version |
| show | refused, names the version | refused, names the version |
| verify | refused, names the version | refused, names the version |
| diag | refused, names the version (ordinary) | refused, names the version (ordinary) |
| bench | refused, names the version (ordinary) | refused, names the version (ordinary) |
| accuracy | refused, another reason (ordinary) | refused, another reason (ordinary) |
| shannon score | refused, another reason (ordinary) | refused, another reason (ordinary) |
| shannon layer-dump | refused, another reason (ordinary) | refused, another reason (ordinary) |
| publish --dry-run | refused, names the version | refused, names the version |
| lql USE | refused, names the version | refused, names the version |
| lql STATS | refused, another reason (ordinary) | refused, names the version |
| lql SHOW COMPONENTS | refused, names the version | refused, names the version |
| lql SHOW TENSORS | refused, names the version | refused, names the version |
| lql INFER | refused, names the version | refused, names the version |
| lql DIFF | refused, names the version | refused, names the version |
| vindex inspect | refused, another reason (ordinary) | refused, names the version |
| vindex representations | refused, another reason (ordinary) | refused, names the version |
| vindex layers | refused, another reason (ordinary) | refused, names the version |
| vindex precision | refused, another reason | refused, another reason |
| vindex verify | refused, another reason | refused, another reason |
| vindex describe | refused, another reason (ordinary) | refused, names the version (ordinary) |
| vindex diff | refused, another reason (ordinary) | refused, names the version (ordinary) |
| server | refused, another reason | not built |
| link | SUCCEEDED | SUCCEEDED |
| link, then list | SUCCEEDED | SUCCEEDED |
| vindex3 represent | refused, another reason | refused, another reason |
| vindex3 references --declare | refused, another reason | refused, another reason |
| compile | refused, another reason (ordinary) | refused, another reason (ordinary) |
| slice | refused, names the version (ordinary) | refused, names the version (ordinary) |
| convert vindex-to-gguf | refused, another reason (ordinary) | refused, names the version (ordinary) |
| convert quantize fp4 | refused, another reason (ordinary); wrote ['w.tmp'] | refused, another reason (ordinary); wrote ['w.tmp'] |
| lql COMPACT | refused, names the version | refused, names the version |
| lql COMPILE | refused, names the version | refused, names the version |
| vindex represent | refused, another reason (ordinary) | refused, another reason |
| vindex export | refused, another reason (ordinary) | refused, names the version (ordinary) |
