# Baking from scripts

An open editor answers commands from scripts and AI agents (`unity/Editor/GlimCommands.cs`). Write them to `Library/Glim/request.txt` in the Unity project, one per line. The answer is in `response.txt` next to it, once all of them are done, including the bake.

| Command | What it does |
|---|---|
| `open <path>` | Opens a scene. Refused if the open one has unsaved changes |
| `settings` | Lists the settings of the lightmapper and its default group, with the options of enums |
| `set <name> <value>` | Changes one, such as `set lightmapMode MonoSH` or `set group.resolution _1024` |
| `bake` | Saves the open scene, bakes it and waits for it. Use `save` after it to keep the result in the scene |
| `save` | Saves the scene |

- `settings`, `set` and `bake` add a `GlimLightmapper` to the scene if it has none. The scene needs to be saved once before that.
- The answer ends with `ok`. The first command that fails stops the request, and its line starts with `failed:`.
- Only one request at a time. There is no command to cancel a bake, use the button in the inspector.
- Without an open editor, start one with `-batchmode` and without `-quit`. It also answers commands.
- From C#, `Bake.Start(lightmapper)` bakes the active scene. It's done when `Bake.IsBaking` is false, and it succeeded if `Bake.ReportVersion` changed.

```bash
D=<project>/Library/Glim
mkdir -p $D; rm -f $D/response.txt
printf '%s\n' "open Assets/Room.unity" "set lightmapMode MonoSH" "bake" "save" > $D/request.tmp; mv $D/request.tmp $D/request.txt
while [ ! -f $D/response.txt ]; do sleep 0.5; done; cat $D/response.txt
```
