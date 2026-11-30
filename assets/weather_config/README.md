# Weather configuration per scene

## Drainage points: `<scene file stem>_drains.txt`

The hydrology simulation routes surface water downhill over the scene's top surfaces and removes
it at authored drainage points. **No drains are shipped for the bundled scenes**: none of the models
contain drain or gutter geometry, and drains are not invented. Without a drains file, water still
flows, collects in depressions, leaves the grid at holes and edges of the modelled surface, and
evaporates after the rain.

Format: one drain per line, `#` starts a comment.

```
<kind> x y z radius_m capacity_l_per_s
```

| Field | Meaning |
|---|---|
| kind | `street_drain`, `gutter`, `downspout`, `channel` or `sewer_inlet` |
| x y z | Position in **scene units**, as shown by the developer UI's camera readout |
| radius_m | Catchment radius in metres: cells within it drain into the inlet |
| capacity_l_per_s | How much water it can swallow, in litres per second. A street gully takes about 4–10 l/s; a roof downspout about 1–3 l/s |

Example, which is **not** a real scene file:

```
# BistroExterior_drains.txt (illustration only: positions must be measured in the scene)
street_drain  12.0  0.05  -3.5   0.6   8
gutter        -4.2  0.05   7.0   0.4   3
```

Gutters and downspouts play the gutter / downspout flow recording. Street drains and sewer inlets
play the storm-drain recording, or the gutter recording when none is supplied, plus a low-passed
underground layer. All of these sounds are positional and play only while water flows in.
