# Schemas

Every machine-readable output carries a `schema` field `ctamap.<kind>/<major>`. A reader must check it; fields are
only added within a major version, never renamed or removed. Times are µs unless a name ends in `_ns`.

## `ctamap.map/1` - the map document (`ctamap build`, `Session.build`, `build_maps`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | str | `"ctamap.map/1"` |
| `unit` | str | `"us"` |
| `meta` | object | free-form: `key` (step shape), `rank`, `version`, model, GPU...; maps of `ctamap profile` also say how the step was cut out of the window: `split`, `steps_in_window`, `cut_by_window` (pieces at its edges), `step_period_us` (from one step to the next), `step_in_doubt` (text, only when something is open) |
| `span_us` | number | the walked path: first CTA start to last CTA end of the step on this GPU |
| `timer_resolution_ns` | int | smallest step between distinct `%globaltimer` values seen (32 ns on H100) |
| `clock_ghz` | number | SM clock fitted from anchors; used only for legacy `%clock64` phase conversion |
| `missing_records` | int | CTAs that wrote no record (a sign of a missing `CTAMAP_END`) |
| `columns` | list | `["cta", "sm", "start", "waited", "main", "end"]` |
| `nodes` | list | one per launch, issue order (below) |
| `edges` | list | `[src, dst, "completion" | "programmatic"]` the walk used |
| `path` | list | the critical path, time order (below) |
| `totals_us` | object | µs per segment kind on the path: `work`, `handoff`, `slot`, `launch`, `skew` (comm waits for a late GPU), `wait` (marked waits inside a kernel that no producer launch explains, those summed over a loop included); `wait_producer` is overlapped (not part of the span) |
| `by_kind_us` | object | kernel kind -> the same split |
| `note` | str | the perturbation rule |
| `perturbation` | object | optional, below |
| `counters` | object | optional: `labels`, `metrics`, `interval_ns`, `offset_ns`, `samples: [[t0, t1, v...], ...]` (% of peak), `overflow`, `meta`. Metadata preserves device-wide scope, same/separate execution provenance, unavailable metric reasons and alignment uncertainty. Missing provenance is unknown, never assumed simultaneous. |
| `capture_axis` | object | optional: integer `origin_ns` on the capture CUPTI axis, `device`, `pid`, and verified matching `correlations` when known. Stamped maps include `stamp_clock` offset bounds; these exclude CUPTI systematic error and PM latency. Relative map µs are added to this origin. |
| `clock` | object | multi-GPU: `latency_ns`, `offset_ns: {rank: ns added to that rank's raw times}`, `residual_mad_ns`, `pairs`, `directed`, `recv_before_send`, `pairwise` (check), `max_diff_vs_pairwise_ns` |
| `axis` | object | multi-GPU: `ref`, `shift_us` (add to this map's times to get the shared axis) |
| `ranks` | object | multi-GPU: rank -> `span_us`, `no_compute_us`, `no_compute_pct`, `opaque_hints`, `counters`, `unstamped` |
| `rank_counters` | object | rank -> counter strips already on this map's axis |
| `skew` | list | per communication launch. Maps from comm marks (`sent` / `received`): `late_rank` (= `last_rank`), `late_us` (how much later than the median GPU it sent), `spread_us` (last - first send), this GPU's median `skew_us` / `handoff_us` / `wait_us` / `lateness_us`, `floor` (`transit_poll_us`, `clockfree_min_wait_us`), `last_sender_counts`. Older maps (per-peer pairs): `last_rank`, `first_rank`, `spread_us`, `arrive_us` |
| `comm` | object | maps from comm marks: `model`, `clock` (fit: `latency_ns`, `residual_mad_ns`, `pairs`, `last_rank_agree`, `clockfree_min_wait_ns`), `split_segments` |
| `cupti` | object | CUPTI placement of unstamped launches: `offset_ns`, `mad_ns`, `matched`, `filled`, `rebased_ns` |

Node:

| Field | Meaning |
|---|---|
| `worker` | optional engine label for a launch (Slot.worker); the viewer falls back to the launch name |
| `name`, `kind`, `grid` | launch name (unique), kernel kind (colors, per-kind tables, opaque hints), grid |
| `source` | `"stamp"` (records), `"cupti"` (Level 0: one row, cta and sm -1), `"none"` |
| `ctas` | rows `[cta, sm, start, waited, main or null, end]` |
| `comm` | optional bool: a communication kernel (not compute for the no-compute bands) |
| `phases`, `roles` | phase names (`start`, `waited`, `main`, `end`, then the named ones) and role names |
| `jobs` | role signature -> CTA ranges (`"0-7,9"`) for every CTA (Figure 13's rows) |
| `warps` | `{cta: [[warp, role, t per phase or null...], ...]}` for the CTAs on the path and the last to end |
| `writers` | the warps that recorded |
| `last_sent_us` | nodes with a `sent` phase: when the last recorded block had sent |
| `needs` | `bytes` and / or `flops` that the launch cannot avoid, as its slot says: the base of its floor |
| `cta_wait_us` | `{cta: µs}`: marked waits of the CTA's last-ending writer after its release, for every CTA that has some |
| `acc` | `{cta: [[warp, phase, total_us, count], ...]}`: accumulated phases (loop mode ACC) |
| `plain_timer_acc` | the accumulated phases whose sums came from the plain timer (`CTAMAP_LOOPS=2`, waits that poll). Absent: all ordered |
| `warp_summary` | role -> `warps` and the median µs after the warp's start of each phase (`<phase>.acc_us`, `<phase>.count`) |

Path segment: `kind` (`work`, `handoff`, `slot`, `launch`, `skew`, `wait`), `node`, `cta`, `start`, `end`, optional `producer`
(a comm launch's `skew` / transit `handoff` also `producer_rank`, the late GPU; the transit handoff `transit: true`; its
two work parts `part`: `send` / `after_receive`)
`[node, cta]`, optional `wait_producer` (µs the CTA was resident while its producer still worked). A `work` segment can
end before it starts when a CTA ended before its binding producer's last CTA (the edge is not a full dependency there);
`summary` counts them (`inverted_segments`).
A `wait` segment has `phase` and `on` (`@self:<role>`, `@peers`, a launch, or null: not known), and for `@self` `doing`, the
phase that role was in for most of it. A `handoff` with `phase` ended a wait inside the consumer. A `work` segment can have
`warp` (the path went through this warp, which is not the one that ended last), `inner` (`[[phase, µs, passes, on], ...]`: waits summed over a loop, counted as `wait` in every total), `maybe` (the same: waits that
are in this part of the CTA's work or in a part that is not on the path; counted as work) and `early` (producers
that still worked when the launch was released and that no marked wait names). A node has `waits` as declared on its slot.

Perturbation:

| Field | Meaning |
|---|---|
| `threshold_pct` | flag threshold (5) |
| `step` | `unstamped_us` (the decision number), `stamped_us`, `delta_us`, `delta_pct`, `n` (valid counts before/after). As for kernels, `sample_issue` explains omitted deltas for incomplete or unequal samples. Deltas compare medians, not individual launch pairs. |
| `step_comparisons` | Optional label → `perturb.paired_steps(control_ns, measured_ns)`. Supply matching repeat IDs (nonempty strings or integers within ±(2⁵³−1)) → equal-length lists of positive integer step durations (ns). `control_name` and `measured_name` label the reference and comparison conditions. Optional `measured_first` maps those IDs to booleans for per-order counts and medians. Reports median change of within-pair medians, change of summed durations, and the latter’s range omitting one pair at a time (sensitivity, not a confidence interval). |
| `kernel_comparisons` | Exact map node name → label → same paired statistics as `step_comparisons`, using matched launch durations in ns. Use `profile_build.replay_durations(selected_rows, full_id_to_node_name, repeats)` per trial to match by graph ID and replay correlation; never pool nodes just because they share a kernel kind. |
| `kernels` | name -> `stamped`, `unstamped_us`, `stamped_us`, `delta_pct`, `own_unstamped_us`, `own_stamped_us`, `own_delta_pct`, `flag`, `codegen` (`regs`, `local_bytes`, `static_smem`, `occupancy` as [normal, stamped], `occupancy_changed`, ...) |
| `flagged` | kernels over the threshold or with changed occupancy |
| `unstamped_noise_pct` | median |delta| of the kernels that ran their normal build in both passes |

Maps written before the schema field existed (the engine ctamap came from) are read as `ctamap.map/1`
(`mapjson.upgrade`).

## `ctamap.summary/1` - `ctamap summary --json`

`schema`, `map` (`meta`, `nodes`, `stamped_nodes`, `cupti_nodes`, `unseen_nodes`, `missing_records`,
`inverted_segments`, `timer_resolution_ns`), `path` (`span_us`, `work_us`, `wait_us`, `handoff_us`, `slot_us`, `launch_us`,
`producer_working_us`, `segments`), `top_segments` (`segment`, `kind`, `us`, `pct_of_path`, `fix`, `source`: `stamp` |
`cupti` (the launch has no stamps: its work bar is the whole kernel interval), `opaque`: true for a work segment the
map cannot see inside, CUPTI-only or without named phases and listed in `opaque`), `overlapped_waits`,
`by_kind`, `no_compute` (`us`, `pct`, `gaps`, `longest_us`), `opaque` / `opaque_below` (`kernel`, `opaque_us`, `frac`
of the path, `nodes`, `cupti`; `opaque` = at least 5 % of the path), `clock`, `perturbation`
(`step`, `threshold_pct`, `flagged_kernels`, `flagged_nodes`, `top_segments_on_flagged_us`), `counters`
(`labels`, `step_mean_pct`, `interval_ns`, `pass`), `decision_rule`, `overlay` (added; `null` without counters).
Key order is fixed. `by_kind[].slot_detail` splits slot time into `before_start_us`, `resident_us`
and `unresolved_us`; `same_launch` and `unknown_holder` count segments by inferred predecessor.

`overlay`: the counter strips over the summary's items. For segments and kinds, `dram_full_bins` reports
`low_us` / `covered_us` inside complete samples after the clock margin. Both reads and writes must be low
in the same sample unless `basis` is `read_only_proxy`. Missing support yields null, not zero. The older
`dram_read_low_pct` includes boundary samples and measures reads alone.

`labels`, `short` (label -> column name), `interval_ns`,
`gpus` (strips on this map: 1, or every GPU's from `rank_counters`), `rank`, `low_threshold_pct` (`--hbm-low`);
`top_segments` (`segment`, `us`, `counters`, `ranks`, `dram_read_low_pct`: % of the segment's time with DRAM read below
the threshold), `by_kind` (`kind`, `work_us`, `segments`, `counters`, `ranks`, `dram_read_low_pct`: during the kind's
work segments on the path), `phases` (per kernel kind with warp records on the path: `kind`, `launches`, `ctas`, `lanes` (`compute` /
`loader`: `warps`, `roles`), `rows` (`lane`, `phase`, `ctas`, `us` = mean over the path CTAs of the lane's median span,
`warp_intervals` = retained individual warp spans, `positive_intervals` = those with nonzero duration.
Text `full/n` counts positive spans containing a full device sample for any metric; each metric's
`intervals_with_full_bin` counts only spans with valid data for that metric,
`path_work_overlap_us` = summed intersection with each CTA's own path work (lanes can overlap),
`at_us` after the lane's first mark, `counters`, `ranks`)), `hbm_idle` (text `hbm_idle_on_waits`; only the times when
no compute span is recorded or the path waits. `us` counts low reads and writes in complete samples inside a
single gap or wait after any stamp margin; `basis=read_only_proxy` means writes are unknown. `full_bin_us` is the
time supported by such samples, `has_full_sample=false` means unknown, and `overlap_low_us` includes partial bins.
Other fields: `threshold_pct`, `scope`,
`pct_of_path`, `no_compute_us`, `path_wait_us`, `intervals`, `largest`: `start`, `end`, `us`, `during`, `before`,
`after` (path work), `ranks`), `dram_low` (the whole step, whatever ran: `threshold_pct`, `step_us`, `covered_us` (the
part of the step the samples cover), `read` / `write` / `read_and_write`: `us`, `pct_of_step`; a key is absent when
the map has no such strip). `counters`: label -> `mean` (time-weighted, % of peak) and `min` (one interval: the lowest sample inside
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
`kind <kind> <work|handoff|slot|launch|wait|wait_producer>`, `total <category>` and `span`.

`summary --kernel RE` keeps only the matching rows in `top_segments`, `overlapped_waits`, `by_kind`, `opaque` and the
overlay tables, and adds `filter` (`kernel`, `segments`, `kinds`, `work_us`, `on_path_us` of the matching kinds) after
`overlay`; without `--kernel` the document is unchanged.

## Question commands (`launches`, `path`, `ctas`, `phases` with `--json`)

Common fields: `schema`, `map` (`file`: the map's path as given on the command line, `key`, `version` (from the
map's meta; `ctamap store` sets them), `rank`, `span_us`, `nodes`, `path_segments`), `filter` (`kernel`,
`name`, `layers`, `window`, `on_path`), `units` (`"us"`), `note` (stamped vs unstamped). Times are µs on the map's
axis unless said otherwise. `op` = node name with the layer index replaced by `*`; `layer` = that index: an int for a
main model layer, `"mtp<k>"` for a draft (MTP) stage, null when the name has none (`--by layer` groups: `"-"`).

`ctamap.launches/1`: `during` (`name`, `start`, `end` or null), `counters` (overlay meta or null), `by`, `n_rows`,
`totals` (`launches`, `us_sum`, `on_path_us`, `on_path_pct`), `rows` (without `--by`; issue order unless `--sort`):
`i` (node index), `name`, `kind`, `layer`, `op`, `n` (launch index of its kind, issue order), `grid`, `ctas` (CTA
records; for a CUPTI-only launch the grid's CTA count), `source` (`stamp` | `cupti`), `start` (first CTA start), `waited_first`, `waited_last`, `end` (last CTA end), `us` (end - start),
`released_us` (end - waited_first), `cta_work_med_us`, `tail_us` (end - median CTA end), `after_prev_us` (waited_first
- the previous launch's end in issue order), `prev`, `on_path_us`, `path` (`work`, `handoff`, `slot`, `launch`,
`producer_working`, or null), `perturbed`, optional `skew` (`spread_us`, `last_rank`, `first_rank`), optional
`counters` (label -> `mean`, `min` over [start, end]), optional `overlap` (`--during`: `overlap_us`, `live_at_start`,
`shared_sms`, `sms`). Launch spans can overlap without shared residency. Missing CTA or SM evidence gives
`null` for the affected counts; only measured absence is zero. With `--by`: `n_groups`, `groups`: `key`, `launches`, `ctas_med`, `us_sum`, `us_med`, `us_p90`,
`us_max`, `released_med`, `on_path_us`, `on_path_launches`, `path_wait_us`, `producer_working_us`, `after_prev_med`,
optional `skew` (`n`, `spread_med`, `spread_max`, `last_rank_counts`), optional `counters`.

`ctamap.path/1`: `segment_kinds`, `around`, `by`, `totals` (`work`, `handoff`, `slot`, `launch`, `on_span_us`,
`pct_of_span`, `producer_working_us`, `segments`), `rows` (`i` = index in the map's path, `kind`, `node`,
`node_kind`, `cta`, `start`, `end`, `us`, `producer`, `producer_cta`, `producer_kind`, `producer_working_us`), `n_rows`;
with `--by` (`kind`, `op`, `node`, `layer`, `pair` = `"<segment kind> <producer op> -> <op>"` or `"work <op>"`,
`segment`): `n_groups`, `groups` (`key`, `segments`, `launches`, `work`, `handoff`, `slot`, `launch`,
`producer_working`, `on_span_us`, `pct_of_span`, `per_launch_us`).

`ctamap.comm/1` (`ctamap comm`): `model`, `clock` (`latency_ns` = the transit + poll floor, `residual_mad_ns`, `pairs`,
`last_rank_agree`, `clockfree_min_wait_ns`), `has_comm_marks`, `totals` (`send`, `skew`, `transit`, `after`,
`handoff_in`, `prodw`, `launches_on_path`, `pct_of_span`, `late_rank_counts_on_path`), `medians_us`, `rows` (per comm
launch on the path: `name`, `kind`, `op`, `layer`, `send`, `skew`, `late`, `transit`, `after`, `handoff_in`, `prodw`,
`producer`, and over all its events `late_rank`, `late_us`, `skew_med_us`, `transit_med_us`, `wait_med_us`,
`spread_us`, `floor_transit_poll_us`, `floor_clockfree_us`), `n_rows`; with `--by` (`op`, `kind`, `layer`, `late`):
`groups` (`key`, `n`, `send`, `skew`, `transit`, `after`, `handoff_in`, `prodw`, `late_rank_counts`,
`per_launch_us`).

`ctamap.ctas/1`: `launch`, `launches` (names, first 50), `n_launches`, `cupti_only`, `ctas`, `group_by`, `n_groups`,
`ctas_per_sm` (CTAs of one launch on one SM -> number of (launch, SM) pairs), `median` (`start`, `wait`, `work`,
`end`), `groups` (`group`, `ctas`, `sms`, and `start`, `wait`, `work`, `end` each `p10`, `p50`, `p90`, `max`), `late_by`,
`late` (`node`, `cta`, `sm`, `x`, `y`, `z` grid coordinates, `job`, `start`, `waited`, `main`, `end`, `wait`, `work`,
`dur`, `on_path`, `start_excess_us`, `wait_excess_us`, `work_excess_us` (vs the median CTA), `slot_holder` (`node`,
`cta`, `ended_before_us`: the CTA that left the SM within 2 µs before this one started, or null), `reason`). Times are
relative to each launch's first CTA start. Missing SM IDs make group `sms` null and exclude the affected
launch from `ctas_per_sm`, not from timing statistics.

Per metric, `full_bin_count` and `full_bin_mean` count each valid device sample once per row and weight it by duration.
A sample must fit inside an individual interval after the stamp-clock margin. `full_bin_pct` measures coverage of
summed interval time; overlapping warps can share a sample. The device mean is not per-warp utilization.

`ctamap.phases/1`: `launch`, `by`, `launches`, `ctas_with_warps`, `ctas_all`, `source` (`warps` / `warp_summary`
launch counts), `counters`, `rows` (`group`, `role`, `lane` (`compute` / `loader`), `phase` (`<name> (acc)` for
accumulated loop phases), `samples` (warps), `ctas`, `launches`, `us_med`, `us_p90`, `us_max`, `at_med` (mark time after
the warp's start), optional `count_med`, optional `counters`); with `--vs`: `vs` (`map`, `launches`,
`ctas_with_warps`) and per row `prev_us_med`, `prev_samples`, `delta_us_med`. With `--vs --counters`, `vs.counters`
and each row's `prev_pm` retain baseline evidence. `vs.different_metrics` and `vs.unknown_metrics` identify shared
labels whose underlying hardware metrics differ or cannot be compared. `vs.counter_differences` records differing
scope, execution pass, interval and clock alignment fields as `current` / `previous` pairs; null means unreported.

## `ctamap.diff/1` - `ctamap diff --json`

`span_us` (`prev`, `cur`, `delta`), `totals_delta_us`, `by_kind_delta_us`, `segments` (`segment`, `prev_us`, `cur_us`,
`delta_us`, `status`: `both` | `new` | `gone`), `n_segments`, `meta`, `opaque` (current map), `perturbation`
(`prev`, `cur` step blocks), `proposals` (with `--root`: each with `prev_us`, `cur_us`, `target_us`, `reached`),
`groups` (with `--by`: `by`, `kernel`, `n`, `rows`: `key`, `prev_us`, `cur_us`, `delta_us` (on-span µs), `prev_work`,
`cur_work`, `prev_producer_working`, `cur_producer_working`, `prev_launches`, `cur_launches`). `--kernel RE` keeps
only the segments and `by_kind_delta_us` entries whose node name or kind matches. With more maps of one version (`--same`,
`--same-prev`, or repeats in the store) `noise` (`span_us`, `maps`) is set, and each segment has `noise_us` and `moved`. The noise is
2.8 standard deviations over the maps of one version: with nothing changed, about 1 of 20 segments moves by more.
The deviation itself is badly known from two maps: the span then moves by more in about 1 of 5 comparisons (two maps of one version, one of
the other), 1 of 10 (two and two), 1 of 25 (three and three).

## `ctamap.diagnose/1` - `ctamap diagnose --json`

`step_us` (marked build), `unmarked_step_us` (if the map's perturbation has it), `items` (the largest pieces of the path),
`n_items`, `rest_us` (the pieces that are not shown), `warning` (path time that is on no segment), and with `--vs` or `--root` `against`.

| Item field | Meaning |
|---|---|
| `where` | `launch` (layer index as `*`), `phase` (the longest one in this piece), `phases_us` |
| `us`, `pct`, `launches` | length on the path, share of the step, number of launches |
| `what` | `work`, `waiting`, or `unknown: work or waiting` (a launch without marks) |
| `on_whom` | for a wait: the launch, role, GPU or SM it waits for; `unknown` if nothing says it |
| `cause_id`, `cause`, `also` | the cause by rule, in words, and further ones that were seen. null: unknown. Ids: `hardware_limit`, `stacked_blocks`, `shared_sms`, `uneven_blocks`, `work_behind_a_wait`, `started_late`, `wgmma_serialized`, `registers_spilled`, `slow_producer`, `exposed_by_the_last_change`, `slow_handoff`, `slow_transfer`, `slow_peer`, `slow_role`, `no_free_slot`, `cannot_tell` |
| `sure` | `shown` (by times in the map), `likely` (seen, its cost not measured), `possible` (the source has to decide); null without a cause |
| `floor` | `us`, `why`, optional `limit`, `times_floor`; null: unknown |
| `evidence`, `fits`, `unknown` | sentences: what shows it, which changes fit, what the map cannot tell |

`against`: `prev_us`, `cur_us`, `delta_us`, `saved_us`, `lost_us`, `noise` (`measured` or `not measured`), `step_noise_us`, `moved` (segments that
moved by more than the noise; grown work with `phase`), and `verdict` if at least half of what was saved came back elsewhere.

## `ctamap.check/1` - `ctamap check-kernel --json`

A list, one per source: `path`, `ok`, `kernels`, `levels` (kernel -> 0..3), `findings` (`code`, `line`, `kernel`,
`message`; `E...` errors, `W...` warnings), `build` (with `--build` / `--sass`: per kernel `regs`, `static_smem`,
`local_bytes`, `occupancy` as [normal, stamped], `occupancy_changed`, `smem_changed`, `spill_stores`; `off_identity`).

## `ctamap.pair/1` - `ctamap pair --json`

`rounds`, `captures` (folder names), `threshold_pct`, `warnings`, and per GPU in `devices`: `steps` (matched steps per
capture), `step`, `kernels` (launches of one kernel with one grid and block added up; `label` is unique, `names` are the slots), `launches` (one by one, in issue
order), `unstamped_change_pct` (median change of launches without marks: the noise), `warnings`.

- Times in µs per step: `time_us` = `light_us` from the light capture, `normal_us` from the normal build; `*_own_us`
  counts from the end of the launches it waits for. Every value is a median over steps, then over rounds.
- `light_overhead_pct`, `ordered_overhead_pct`: change of the own time against `overhead_basis`; `*_rounds` per round.
  The ordered capture's times are not in the document.
- `phases`: `role`, `phase`, `share_pct` of the time of the recorded `warps` in the ordered capture, `share_pct_rounds`;
  `accumulated` phases overlap the others. Per role, the others add up to 100. `issue_phases` ended at submission.

## `ctamap.raw/1` - `Session.save_raw`

`layout` (`slots`: `name`, `kind`, `grid`, `warps`, `phases`, `roles`, `stamped`, `fmt`; `align_words`; optional
`offsets`), `words` (int64), optional `cupti` (node -> [start, end] ns of the same replay), `perturbation`, `meta`,
`comm`, `counters`.

## The stamp record (`ctamap1`, written by the kernel)

Per CTA at `slice + cta * (16 + WARPS * 32)` int64 words (cta = linear block id). Since v0.2 the kernel writes only
the warp records; the 16-word CTA header slot stays as it was (zero after `Session.zero()`) and the host takes the
CTA's times and SM from its warps. Records with the v0.1 header are still read.

| Words | Content |
|---|---|
| 0..15 | v0.2: not written. v0.1: `%globaltimer` at start / waited / main (0) / end of the header warp (0..3), `%clock64` at the same points (4..7), `%smid`, cta id (8, 9), WARPS, 32, magic `0x43544D4150310000` (10..12) |
| 16 + 32 w + 0 | bits 0..7: role + 1 (0: none), 8..15: number of the warp that wrote it + 1 (before one writer was the default: role + 1 in bits 0..15); v0.2 also bits 16..31 `%smid`, 32..47 cta id mod 2^16, 48..63 magic `0xC7A4` (legacy direct globaltimer: `0xC7A3`; cycles: `0xC7A2`) (a warp whose magic or cta id does not match is skipped) |
| 16 + 32 w + 1 + k | Start/waited/end (k=0,1,3): `%clock64` frequency anchors; main/named (k=2,4..): `%globaltimer` ns. Bit 63 set: accumulated, bits 0..47 summed ns, 48..62 count. Legacy `0xC7A2` stores cycles for all these fields. |
| 16 + 32 w + 29, 30, 31 | `%globaltimer` at warp w's start / waited / end |

Packed records (magic `0xC7A5`, counted loops `0xC7A6`) hold two named phases per word, one in each half: 0 = not
passed, else bit 31 set and bits 0..30 = the timer's low bits.

A build with `CTAMAP_ISSUE=1` at Level 3 writes magic `0xC7A7`, `0xC7A8` or `0xC7A9` instead of `0xC7A4`, `0xC7A5` or
`0xC7A6`. The layout is the same, and named phases may also hold `CTAMAP_*_ISSUE` stamps: high half `0x40000000` and the
timer's low 32 bits in the low half; in a packed half, bit 31 clear and the timer's low 31 bits. An ISSUE stamp whose
low 31 bits are all zero reads as not passed in a packed half (a counted loop then refuses the record). The timer
steps by 32 ns on H100, so that is one value in 2^26, about 1.5e-8 per stamp.

A reader that does not know these magics skips every such warp record: the CTAs are counted in `missing_records` and the
node has no CTAs (`source: none`). It shows no times for that kernel, not wrong ones.

Also read: `cta1` (the 16-word header only; Triton) and `stamp2` (the legacy per-warp layout).

### Communication evidence in summaries

`ctamap.summary/1.communication` is an additive block. With sent/received marks it contains `path_us`,
`handoff_out_us`, and `boundary_cost_us` (send + after + handoff_in + handoff_out). This is the observed stamped
boundary cost, not a removable-time promise. `boundaries_us` groups it by recorded producer, collective and consumer kinds; missing endpoints denote missing handoffs. Skew and transit remain separate. Without marks the
block states that the split is unknown. `aggregation` distinguishes the selected critical CTA/warp population
from all-event medians, and identifies rank lateness and latency as inferences from the stamped run.
`ctamap.comm/1.aggregation` exposes those same qualifications. `path_coverage` counts complete launches and lists excluded
splits. Boundary `no_compute` is overlap with recorded compute gaps, not hardware idleness;
`consumer_resident_before_completion` counts launches, and `producer_cta_tail_median` measures the
typical gap between median and last producer CTA completion, not a guarantee of data readiness.
Existing `floor_*` numeric keys are retained for
readers, but their meaning is an estimate or observed minimum, not a proven physical floor.

## Command capture output

`profile.json` reports command/collector status and errors. `capture.json` (`ctamap.capture/1`) is the
shared overview data used by `index.html`: integer `origin_ns`, GPU/process/stream `lanes`, `symbols`,
relative microsecond `span`, per-device `counters`, and evidence warnings. `counters-device-N.json`
retains original integer-nanosecond samples, acquisition bounds and excluded samples with reasons.
Selected step maps retain their own origin; a viewer must not link a different replay as the selected
invocation's phase detail. `ctamap.comm` uses null phase totals when sent/received marks are absent.

Warp-bearing nodes include `phase_clock`: `globaltimer_ordered`, `globaltimer_issue`, `globaltimer`, `clock64_average_frequency`, `mixed`, or `unknown`. Human and machine summaries expose the same `warp_clock` evidence and warnings: legacy cycle conversion assumes constant SM frequency; direct globaltimer reads may precede deferred-barrier completion; unknown provenance does not certify sub-kernel alignment. `globaltimer_issue` means that some named phases hold submission times (`CTAMAP_*_ISSUE`). `issue_phases` maps each of them to `all`, or `some` if the phase also has ordered stamps; a counted loop's repeats are one entry. The other phases and start / waited / main / end are ordered. The field is absent when there are none. `ctamap.phases/1` rows, `ctamap.launch/1` lane rows and the summary's overlay phase rows carry `issue` (`all`, `some` or null) for the mark that ends the phase; with `--vs`, `prev_issue` and `vs.issue_differences` (rows whose two sides differ).
