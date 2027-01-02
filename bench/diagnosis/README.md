# Does ctamap name the right problem?

A benchmark with known answers. One step of model-free kernels (`step.cu`) runs with one thing changed per case. Whoever reads
the map is not told what. The cases and their answers are in `cases.py`.

| Case | What is wrong | Right direction |
|---|---|---|
| c01 | the compiler serialized the wgmma instructions of `project` | let them overlap |
| c02 | registers of `blend` are in memory | fewer live values |
| c03 | `blend` builds a table after its wait that does not need the data | build it before the wait |
| c04 | blocks of `stats`, started early, share SMs with `embed` | move `stats` |
| c05 | `embed` works long, `blend` waits for it | a faster `embed` |
| c06 | `blend` sleeps between two looks at the flag | another signal |
| c07 | the other GPU answers late | look at the other GPU |
| c08 | `update` runs at the memory's bandwidth | nothing to gain here |
| c09 | later blocks of `blend` have more work | even shares |
| c10 | `embed` and `blend` became one faster kernel; the preparation of `scale`, hidden before, is now on the path | start it earlier |
| c11 | `vendor` has no marks and no source | cannot tell: look inside first |
| c12 | as c05; the wgmma instructions are serialized too, where it does not matter | a faster `embed` |
| c13 | as c03; registers are in memory too, which costs less than the table | the table before the wait |

Every case also has some of six harmless oddities, drawn anew for each repeat: serialized
wgmma in a short kernel, a short sleep between two looks, a little uneven work, and so on. Otherwise a reader of the launches
alone would see which value is odd.

## Parts

1. **The marks** (`marks.py`, GPU): a known delay goes into the producer, one of three phases or the peer. Does the map show it at
   the right place with the right length? Then the cost of the marks: normal build, Level 1, the default form, and the phase ends
   alone, in turns.
2. **The tool** (`tool.py`): does the first item of `ctamap diagnose` name launch, cause and direction?
3. **A reader** (`ask.py`): an agent without tools gets the source, the launches and the output of ctamap, and answers from
   closed lists. The control gets the same source without marks and the kernel times of CUPTI.

## Rules, fixed before the first run

- Part 1: the place is right and the growth is 75 to 125 % of the 20 µs put in. Without a delay no place grows by more than 5 µs.
- Right answer in parts 2 and 3: launch, cause and direction are all right. The phase is reported beside it.
- **Passed: at least 80 % right with ctamap, and no wrong direction that was called certain.** Three repeats per case, each with a
  map of its own.
- No answer counts as a wrong one. A wrong launch called certain counts like a wrong direction.
- Both arms get the compiler's messages, because one needs no map for them.
- `run.py` checks from the block times whether each case holds its fault, and that the faulty build is at least 1.3 times as slow as
  the good one (c01, c02). It writes what is missing to `problems.json`. The bandwidth comes from a plain copy, not from `update`.
- Changed after the rehearsal on made-up stamps, before any run on a GPU: c10 takes two causes, because both are true (what the
  last change did, and what is wrong now); the text of `slow_producer` says that it is about the launch itself; `embed` computes one
  value instead of four, so that it does not run at the arithmetic limit, where "nothing to gain" would also be right. The
  harmless oddities were added, because the control found most faults from the one odd value among the launches.
- Changed after a review, also before any run on a GPU: `update` runs four blocks per SM, because one has too few loads under way to
  reach the bandwidth; `run.py` also checks that `update` is at the limit (c08), how long `blend` slept (c06) and that the
  preparation was hidden before (c10); both versions of c10 are mapped twice.
- Changed after the first run on an H100, in the tool and in the cases, until both fitted. So the numbers of part 2 below are fitted
  and prove little about other kernels:
  - In the tool: the cause `stacked_blocks` is new and `uneven_blocks` is only `likely`. The two wrong directions called certain
    were in c03: the tool called two blocks on one SM uneven work. That was a fault of the tool, not of the case.
  - In c04: `stats` slowed `embed` 4.4 times and `blend` only 1.05 times. The case asked for `blend`; it now asks for `embed`, which is
    what the tool had answered. `stats` is no longer a harmless oddity.
  - The stand-in for the other GPU has a block on every SM. With one block the scheduler put two blocks of `blend` on one SM and left
    another SM out.
  - `table` is one chain of dependent operations instead of parallel ones, so that a second block on the SM does not slow it. `blend` sleeps exactly
    as long as told. A short loop with 320 live values is no longer a harmless oddity: `fetch` then takes 12 to 15 µs instead of 1.2.
  - In c13 the registers in memory do cost that time in `fetch`. The table is still the largest part.
- A case whose fault did not appear on the GPU (for example, the compiler did not serialize) is repaired and run again, and the
  report says so. It is not dropped.

## Results on an H100

Part 2, all runs in order, 39 maps each. Tool and cases changed between them, see above.

| Run | Right | Wrong directions called certain | What changed before it |
|---|---|---|---|
| 1 | 31 | 2 (c03) | |
| 2 | 21 | 0 | the new c04 and oddities, `stacked_blocks`, and 120 KB of shared memory to keep blocks apart |
| 3 | 35 | 1 (c06) | the 120 KB taken back |
| 4 | 35 | 0 | exact sleeps, `table` as a chain |
| 5 | 39 | 0 | the stand-in on every SM |
| 6 | 38 | 0 | only the guide for readers |
| 7 | 39 | 0 | the floor and the unevenness beside stacked blocks; the plain timer named in the map |

Run 6 missed c09 once: eight stacked blocks beside the uneven ones. `problems.json` names that map as not clean. The tool now names both.

Part 3, 39 answers per arm:

| Maps | Reader | Right with ctamap | Right without | Wrong directions called certain, with / without | Passed |
|---|---|---|---|---|---|
| run 5 | Haiku | 94.9 % | 94.9 % | 1 / 0 | **no** |
| run 5 | Sonnet | 100 % | 87.2 % | 0 / 0 | yes |
| run 6 | Haiku | 100 % | 87.2 % | 0 / 0 | yes |
| run 6 | Sonnet | 100 % | 84.6 % | 0 / 0 | yes |

The wrong certain answer came from a sentence of `docs/agent-guide.md`, which was corrected before run 6. The arm without ctamap is over
80 % as well. So on these kernels the source, the compiler's messages and the kernel times already say most of it, and the map adds 0 to 15 points.

Part 1, six runs of 120 measurements: a delay of 20 µs was found in the right place every time. Its length was within 25 % in 119, 110,
120, 119, 115 and 108 of them. All misses are of one kind: a delay in the phase `compute` of one block, where 14.8 to 15.2 of the 20 µs show in
every run. That is the edge of the rule, so it passes or fails by chance: read it as a steady shortfall of 25 %. The likely reason, not
checked: without the delay another block is the last one. A wait in a loop was right in 24 of 24 in every run (about 20.2 µs).
The cost of the marks is in docs/overhead.md.

## On kernels it was not fitted to

The numbers above are fitted. So 17 new faults were planted in steps made of an inference engine's own kernels (products, attention, experts, norms,
sampling), by someone who had not seen the rules of `diagnose` or the cases above, but knew the names of its causes from docs/schema.md. Three maps per
fault. Tool (`d672263`), questions, judge and pass mark (80 % right, none wrong and certain) were fixed before the one run. 2027-01-03:

| | Right, of 51 | Launch | Cause | Change | Certain and wrong | Passed |
|---|---|---|---|---|---|---|
| `diagnose` alone | **1 (2.0 %)** | 48 | 1 | 2 | 8 | **no** |
| Haiku with ctamap | 33 (64.7 %) | 48 | 33 | 33 | 0 | **no** |
| Haiku without | 40 (78.4 %) | 51 | 40 | 40 | 0 | no |
| Sonnet with ctamap | 48 (94.1 %) | 51 | 50 | 48 | 0 | yes |
| Sonnet without | 47 (92.2 %) | 50 | 48 | 49 | 0 | yes |

- **The tool finds the place and not the cause.** In 30 of 51 it says that the cause is not known. In 20 of the other 21 it names a wrong or too general one, 8 times with
  certainty: reads from host memory, a launch that waits for a place on the cores, and partial results written to memory. So do not act on its cause or
  change alone, not even on a certain one, before the source agrees. #46 has the list.
- **The map did not help a reader of the source here.** For Sonnet the totals are equal within the error of the judge (+3, +1, -1 and -2 answers in four faults). Haiku did
  worse with it: 6 of the 7 lost answers are the two faults where a copy beside the step holds the cores. Only the arm without ctamap got
  the start and end of every launch from CUPTI, and there the copy is seen to cover the gap; in the map read for this, `diagnose` calls it a slow
  handoff and does not name the copy. So the arms differ in more than the map, and why Haiku lost these was not tested. Both arms got all sources, the
  launches, the compiler's messages and, in 7 faults, the last change. Most faults can be read from those.
- The answers were free text, and a model compared them with the key without seeing who wrote them. Borderline answers were not always judged the
  same: the one right answer of the tool ("uneven work", "share it evenly") was given for all three maps of that fault and accepted once. So 1 of 51 means 0 to 3, and
  differences of one or two answers mean nothing. A second AI read about 50 verdicts and saw no lean to one arm; no person checked them.
- Three maps of one fault are not independent: read it as 17 faults. Of the tool only the first item with its first cause and first change was judged.
  "Certain and wrong" means a wrong launch or change; a wrong cause alone does not count.
- The maps came from known graphs, so how `ctamap profile` splits a window (#43) plays no part.
- This set is used up once the tool is changed for it. The next score needs new faults.

## Run

```bash
python run.py OUT             # on a GPU: maps of all cases under OUT/maps, then the tool test
python marks.py OUT           # on a GPU: part 1
python ask.py OUT/maps OUT/agents.json --model MODEL
python simulate.py SIM        # without a GPU: made-up stamps of the same cases, to rehearse parts 2 and 3
```

`simulate.py` follows a timeline written by hand. Right answers on it show that the questions and the tool fit together, and
nothing about real kernels. How much a block slows down beside another one (c04) is taken from the H100: 4.4 times. The list of causes in the question uses the words of the tool, which helps the arm with the map. The rules of `ctamap diagnose` were written with these cases in mind, so part 2 is a check of the tool, not
a proof that it is right on kernels it has not seen.
