# Schemas

Every machine-readable output carries a `schema` field `ctamap.<kind>/<major>`. A reader must check it; fields are
only added within a major version, never renamed or removed. Times are µs unless a name ends in `_ns`.

## `ctamap.map/1` - the map document (`ctamap build`, `Session.build`, `build_maps`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | str | `"ctamap.map/1"` |
| `unit` | str | `"us"` |
| `meta` | object | free-form: `key` (step shape), `rank`, `version`, model, GPU... |
| `span_us` | number | the walked path: first CTA start to last CTA end of the step on this GPU |
| `timer_resolution_ns` | int | smallest step between distinct `%globaltimer` values seen (32 ns on H100) |
| `clock_ghz` | number | SM clock fitted from the records (`%clock64` -> ns) |
| `missing_records` | int | CTAs that wrote no record (a sign of a missing `CTAMAP_END`) |
| `columns` | list | `["cta", "sm", "start", "waited", "main", "end"]` |
| `nodes` | list | one per launch, issue order (below) |
| `edges` | list | `[src, dst, "completion" | "programmatic"]` the walk used |
| `path` | list | the critical path, time order (below) |
| `totals_us` | object | µs per segment kind on the path: `work`, `handoff`, `slot`, `launch`; `wait_producer` is overlapped (not part of the span) |
| `by_kind_us` | object | kernel kind -> the same split |
| `note` | str | the perturbation rule |
| `perturbation` | object | optional, below |
| `counters` | object | optional: `labels`, `metrics`, `interval_ns`, `offset_ns`, `samples: [[t0, t1, v...], ...]` (% of peak); from `align.strips_on_map` also `pass: "separate"`; the caller may add `alignment` (example 1 stores the two alignment errors there) |
| `clock` | object | multi-GPU: `latency_ns`, `offset_ns: {rank: ns added to that rank's raw times}`, `residual_mad_ns`, `pairs`, `directed`, `recv_before_send`, `pairwise` (check), `max_diff_vs_pairwise_ns` |
| `axis` | object | multi-GPU: `ref`, `shift_us` (add to this map's times to get the shared axis) |
| `ranks` | object | multi-GPU: rank -> `span_us`, `no_compute_us`, `no_compute_pct`, `opaque_hints`, `counters`, `unstamped` |
| `rank_counters` | object | rank -> counter strips already on this map's axis |
| `skew` | list | per communication launch: `last_rank`, `first_rank`, `spread_us`, `arrive_us` |
| `cupti` | object | CUPTI placement of unstamped launches: `offset_ns`, `mad_ns`, `matched`, `filled`, `rebased_ns` |

Node:

| Field | Meaning |
|---|---|
| `name`, `kind`, `grid` | launch name (unique), kernel kind (colors, per-kind tables, opaque hints), grid |
| `source` | `"stamp"` (records), `"cupti"` (Level 0: one row, cta and sm -1), `"none"` |
| `ctas` | rows `[cta, sm, start, waited, main or null, end]` |
| `comm` | optional bool: a communication kernel (not compute for the no-compute bands) |
| `phases`, `roles` | phase names (`start`, `waited`, `main`, `end`, then the named ones) and role names |
| `jobs` | role signature -> CTA ranges (`"0-7,9"`) for every CTA (Figure 13's rows) |
| `warps` | `{cta: [[warp, role, t per phase or null...], ...]}` for the CTAs on the path and the last to end |
| `acc` | `{cta: [[warp, phase, total_us, count], ...]}`: accumulated phases (loop mode ACC) |
| `warp_summary` | role -> `warps` and the median µs after the warp's start of each phase (`<phase>.acc_us`, `<phase>.count`) |

Path segment: `kind` (`work`, `handoff`, `slot`, `launch`), `node`, `cta`, `start`, `end`, optional `producer`
`[node, cta]`, optional `wait_producer` (µs the CTA was resident while its producer still worked). A `work` segment can
end before it starts when a CTA ended before its binding producer's last CTA (the edge is not a full dependency there);
`summary` counts them (`inverted_segments`).

Perturbation:

| Field | Meaning |
|---|---|
| `threshold_pct` | flag threshold (5) |
| `step` | `unstamped_us` (the decision number), `stamped_us`, `delta_us`, `delta_pct`, `n` |
| `kernels` | name -> `stamped`, `unstamped_us`, `stamped_us`, `delta_pct`, `own_unstamped_us`, `own_stamped_us`, `own_delta_pct`, `flag`, `codegen` (`regs`, `local_bytes`, `static_smem`, `occupancy` as [normal, stamped], `occupancy_changed`, ...) |
| `flagged` | kernels over the threshold or with changed occupancy |
| `unstamped_noise_pct` | median |delta| of the kernels that ran their normal build in both passes |

Maps written before the schema field existed (the engine ctamap came from) are read as `ctamap.map/1`
(`mapjson.upgrade`).

## `ctamap.summary/1` - `ctamap summary --json`

`schema`, `map` (`meta`, `nodes`, `stamped_nodes`, `cupti_nodes`, `unseen_nodes`, `missing_records`,
`inverted_segments`, `timer_resolution_ns`), `path` (`span_us`, `work_us`, `handoff_us`, `slot_us`, `launch_us`,
`producer_working_us`, `segments`), `top_segments` (`segment`, `kind`, `us`, `pct_of_path`, `fix`), `overlapped_waits`,
`by_kind`, `no_compute` (`us`, `pct`, `gaps`, `longest_us`), `opaque`, `opaque_below`, `clock`, `perturbation`
(`step`, `threshold_pct`, `flagged_kernels`, `flagged_nodes`, `top_segments_on_flagged_us`), `counters`
(`labels`, `step_mean_pct`, `interval_ns`, `pass`), `decision_rule`, `overlay` (added; `null` without counters).
Key order is fixed.

`overlay`: the counter strips over the summary's items. `labels`, `short` (label -> column name), `interval_ns`,
`gpus` (strips on this map: 1, or every GPU's from `rank_counters`), `rank`; `top_segments` (`segment`, `us`,
`counters`, `ranks`), `by_kind` (`kind`, `work_us`, `segments`, `counters`, `ranks`: during the kind's work segments on
the path), `phases` (per kernel kind with warp records on the path: `kind`, `launches`, `ctas`, `lanes` (`compute` /
`loader`: `warps`, `roles`), `rows` (`lane`, `phase`, `ctas`, `us` = mean over the path CTAs of the lane's median warp,
`at_us` after the lane's first mark, `counters`, `ranks`)), `hbm_idle` (`threshold_pct`, `us`, `pct_of_path`,
`no_compute_us`, `path_wait_us`, `intervals`, `largest`: `start`, `end`, `us`, `during`, `before`, `after` (path
work), `ranks`). `counters`: label -> `mean` (time-weighted, % of peak) and `min` (one interval: the lowest sample inside
it; several: the lowest per-interval mean; never above the mean); `ranks`: label -> `lo`, `hi`, `lo_rank`, `hi_rank`,
`n` over the GPUs' means on the same interval. A phase runs from the previous mark the warp passed to its own mark
(`waited`: resident, not yet released).

## `ctamap.launch/1` - `ctamap summary MAP --launch KERNEL[:N] --json`

One launch (the longest of a kernel on the path, or the N-th in path order; a node name also works): `node`, `kind`,
`grid`, `ctas`, `start`, `end`, `us`, `launch_index`, `launches_on_path`, `phases`, `roles`, `before` / `after` (the
path segments around it), `segments` (its path segments, the handoff out of it included, each with `counters`,
`ranks`), `overlay` (`labels`..., `launch`: counters over first start .. last end), `jobs` (row groups: `job`, `ctas`,
`n`, `first_start`, `first_waited`, `last_end`, `path_ctas`, `cta_spans` (`wait` start..waited, `work` waited..main or
end, `tail` main..end: `ctas`, `us_median`, `us_max`, counters over all of them), `warp_ctas`, `lanes` (up to 3 CTAs
with warp records: `cta`, `on_path`, `lane`, `warps`, `roles`, `rows`: `phase`, `start`, `us`, counters))).

Segment names (`top_segments.segment`, `ctamap diff`, `ctamap propose --segment`): `work <node>`, `handoff <producer> ->
<node>`, `producer-working <producer> -> <node>`, `slot <node>`, `launch <node>`; proposals also accept
`kind <kind> <work|handoff|slot|launch|wait_producer>`, `total <category>` and `span`.

## `ctamap.diff/1` - `ctamap diff --json`

`span_us` (`prev`, `cur`, `delta`), `totals_delta_us`, `by_kind_delta_us`, `segments` (`segment`, `prev_us`, `cur_us`,
`delta_us`, `status`: `both` | `new` | `gone`), `n_segments`, `meta`, `opaque` (current map), `perturbation`
(`prev`, `cur` step blocks), `proposals` (with `--root`: each with `prev_us`, `cur_us`, `target_us`, `reached`).

## `ctamap.check/1` - `ctamap check-kernel --json`

A list, one per source: `path`, `ok`, `kernels`, `levels` (kernel -> 0..3), `findings` (`code`, `line`, `kernel`,
`message`; `E...` errors, `W...` warnings), `build` (with `--build` / `--sass`: per kernel `regs`, `static_smem`,
`local_bytes`, `occupancy` as [normal, stamped], `occupancy_changed`, `smem_changed`, `spill_stores`; `off_identity`).

## `ctamap.raw/1` - `Session.save_raw`

`layout` (`slots`: `name`, `kind`, `grid`, `warps`, `phases`, `roles`, `stamped`, `fmt`; `align_words`; optional
`offsets`), `words` (int64), optional `cupti` (node -> [start, end] ns of the same replay), `perturbation`, `meta`,
`comm`, `counters`.

## The stamp record (`ctamap1`, written by the kernel)

Per CTA at `slice + cta * (16 + WARPS * 32)` int64 words (cta = linear block id):

| Words | Content |
|---|---|
| 0..3 | `%globaltimer` at start / waited / main (0) / end of the header warp |
| 4..7 | `%clock64` at start / waited / main / end of the header warp |
| 8, 9 | `%smid`, cta id (a record whose cta id is wrong was never written) |
| 10, 11, 12 | WARPS, 32, magic `0x43544D4150310000` |
| 13..15 | 0 (reserved) |
| 16 + 32 w + 0 | warp w's role + 1 (0: none) |
| 16 + 32 w + 1 + k | `%clock64` when warp w passed phase k (0 start, 1 waited, 2 main, 3 end, 4.. named); bit 63 set: accumulated, bits 0..47 cycles, 48..62 count |
| 16 + 32 w + 29, 30, 31 | `%globaltimer` at warp w's start / waited / end |

Also read: `cta1` (the 16-word header only; Triton) and `stamp2` (the legacy per-warp layout).
