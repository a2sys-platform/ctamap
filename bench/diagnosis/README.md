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
| c13 | as c03; registers are in memory too, where it does not matter | the table before the wait |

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
- Changed after the first run on an H100 (31 of 39 right, 2 wrong directions called certain), because the faults were not what the
  cases said: `stats` slowed `embed` 4.4 times and `blend` only 1.05 times, so c04 is about `embed`, and `stats` is no longer a
  harmless oddity; neither is a short loop with 320 live values. The stand-in for the other GPU has a block on every SM: with one
  block the scheduler put two blocks of `blend` on one SM and left another SM out. `blend` sleeps exactly as long as told.
- A case whose fault did not appear on the GPU (for example, the compiler did not serialize) is repaired and run again, and the
  report says so. It is not dropped.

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
