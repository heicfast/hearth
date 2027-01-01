# Pass C on the T4: where the time goes

Reviewed 2027-01-01. The question: `hearth-bench pp-expand` on the SQLite amalgamation
(688,156 output tokens, the host walk as the reference) took 1.08 s on a T4 against the
reference compiler's 80.75 ms for its whole preprocessing in the same session. Every
number below is from a committed `results/<run-id>` directory; the device's expansion
matched the host walk token for token in each run named, at the task ranges 64, 256 and
1024 unless said otherwise.

## What was measured

The bench reports, per wave of tasks, the kernel's time and the parts of the time from
the kernel's end to the outputs' arrival: the reports' download, the retries, the
host's decisions, the buffers for the packed outputs, the packing kernel and their
download. It reports what the kernel needs of a thread (registers, local memory) and
how many blocks of it a multiprocessor keeps. Each worker counts the clock ticks of
every context operation by kind.

| Run | Change | First call | Steady call | Main wave | Retries |
| --- | --- | ---: | ---: | ---: | ---: |
| `20270101T051701Z-a2-bench` | waves of 4096 tasks, in-place substitution | 1,081 ms | | 138 ms | 415 ms |
| `20270101T061137Z-a2-bench` | batched retries, linear settling, waves of 10,240 | 407 ms | | 75 ms | 114 ms |
| `20270101T065347Z-a2-bench` | scan and substitution state in registers, one hash per name | 326 ms | 319 ms | 66 ms | 87 ms |
| `20270101T070724Z-a2-bench` | a finished nested run's scratch dropped, not copied around | 281 ms | 275 ms | 93 ms | 34 ms |
| `20270101T074148Z-a2-bench` | sorted hide sets, every operation counted | 307 ms | 254 ms | 88 ms | 33 ms |
| `20270101T082336Z-a2-bench` | the file found last kept; the table's probe a mask | 251 ms | 243 ms | 85 ms | 31 ms |

Steady call: the second expansion with the device's arrays already allocated.

## Findings

- **The time after each wave was not transfers.** Of 717 ms in the first run's
  "download" phase, about 8 ms moved bytes. 603 ms ran 53 overflowing tasks again, one
  thread at a time on the whole GPU; 123 ms was the settling pass looking at every task
  once per segment, 27 million times over; 57 ms was the device allocating buffers that
  grew by one wave.
- **A wave lasts as long as its heaviest task.** The tasks run concurrently, so the
  wave's time is the slowest thread's. In the first run one task ran 150 ms alone. The
  heaviest tasks lie in `math.h`: each `__MATHCALL` declaration expands through four
  nested macros and costs about 27 memory operations per output token.
- **Everything is memory latency.** With 256 threads per multiprocessor, each access
  that misses the cache costs about 2,500 clock ticks, and nothing hides the latency but
  the other seven warps. The timed context operations were 7% of the expanding ticks;
  the engine's own traffic is the rest. The clock was 1590 MHz in every run; the power
  drawn was under 45 W of 70.
- **Registers beat occupancy here.** The kernel takes 255 registers and 22.7 KB of local
  memory, so a multiprocessor holds one block of 256 threads. Assembled for 128, 96, 64,
  48 and 32 registers, it kept two to four blocks and ran 10% to 40% slower
  (`20270101T061137Z-a2-bench`): the spills cost more than the extra warps hid. The
  driver's own compilation ignored the limit on registers it was given, so the bench
  assembles the device code with `ptxas` for each limit.
- **Waves must cover every multiprocessor.** 4096 tasks put 16 of the T4's 40
  multiprocessors to work; 10,240 tasks cut the main wave from 210 to 134 ms.
- **Interleaving the workers' storage did nothing.** Element `i` of a worker's array was
  made the `i * strides + slot`-th element so that a warp's threads would reach their
  elements together. They do not: the tasks of a warp are independent and sit at
  different positions. The run that introduced it was faster for other reasons.

## What changed

- The settling pass walks the tasks once; the tasks of a segment lie together.
- A wave's overflowing tasks run again together over storage eight times the default's,
  and only those overflowing again run alone over the largest. A retried task's output
  leaves the device through the packing kernel.
- A scan holds the top frame's list and position while it reads the frame's tokens; a
  substitution holds its state while it steps through the replacement list. In place,
  both were read from and written to memory at every token.
- A step hands the token after the one it handled on to the next step; a name is hashed
  once and compared with the hashes of the macro's parameter names, which the host
  computed once per definition, and a match is confirmed by spelling.
- A nested run's scratch after the output is dropped when the run ends. The output so
  far was copied around it, once per use of a parameter: a replacement list with ten
  uses copied its output ten times. With the copy gone, 53 tasks overflow their storage
  where 53 of 6,665 did, and two do now.
- A token carries the invocation's line and the substitution's hide set as it enters
  the output; the walk over the completed result that gave them is gone.

## What a run caught

The first run of the batched retries differed from the host walk in 160,380 tokens: the
strided download takes an offset in elements, and the retry passed a worker's slot, so
every retried task but the first received the first one's output
(`20270101T055610Z-a2-bench`, committed). The host tests run the workers one at a time
and could not see it; the comparison on the GPU did.

## What remains

At 275 ms steady against 80.75 ms: the main wave (93 ms) and the tail rounds of
passed-over tasks (78 ms over six waves) are each one heavy task's time, and the two
retries 34 ms.

## What the operations cost, and what lies between them

Every context operation of a worker is timed by kind (`WorkerResult::op_ticks`). Over
the amalgamation the timed operations are a tenth of the expanding ticks; the rest is
the engine's own work between them. The runs below separate what that rest is not.

| Run | Question | Answer |
| --- | --- | --- |
| `20270101T074148Z-a2-bench` | Do the clock readings themselves cost? | Two readings back to back differ by 6 ticks, 12 with a product between |
| `20270101T083659Z-a2-bench` | Do the readings change what they measure? | Four dependent global loads take 5,466 ticks, 5,447 with a reading between every two; local loads 7,117 and 6,379 |
| `20270101T080132Z-a2-bench` | Do threads on a multiprocessor slow each other? | Blocks of 32 threads beat blocks of 256 at every wave size (kernels 163 against 135 ms): 6,665 tasks make 26 blocks of 256, leaving 14 of 40 multiprocessors idle. Cutting the threads on a multiprocessor from 256 to 32 shortened the heaviest task by about a third |
| `20270101T082336Z-a2-bench` | Does the workers' storage layout matter? | Worker by worker against interleaved: 228 against 234 ms steady, the heaviest task 103 against 102 M ticks |

So a dependent load costs about 1,400 ticks from global memory and 1,800 from local,
and a worker nearly alone spends thousands of ticks an operation: the engine's stack
frame. `ptxas -v` reports the expanding kernel's frame as 22,960 bytes with no spill
stores or loads of its own: the frame is LLVM's, for an engine inlined whole, and
`ptxas` inlines every function into the entry kernel, so the cold paths marked out of
line in Rust are not out of line on the device.

The heaviest task of the main wave (`20270101T091047Z-a2-bench`, the slowest worker
each wave now reports) is one invocation of `math.h`'s `__MATHDECL_VEC`: 14 source
tokens, 38 output tokens, 1,560 operations, 124 M ticks, of which the operations'
timed parts are 7 M. A wave lasts as long as that task.

## Tasks cut where expansions begin

A task cut every `range` tokens holds whatever falls in it, so heavy invocations
shared tasks with their neighbours and their neighbours' runs were passed over. The
kernel `hearth_pp_cuts` now marks every token naming a macro in force, and tasks are
cut there too. On the host the amalgamation's heaviest task then holds 2,219
operations instead of about 10,000, with the same expansion.

The first device run of it (`20270101T084710Z-a2-bench`, 0 differences) planned
30,045 tasks against the host model's 37,355 and settled in 68 rounds. Two defects,
both found from the run's records and fixed:

- After a segment's first unsettled task the settling rule stopped judging the
  segment, so every invocation with a macro name in its arguments took a round. The
  rule now judges the rest of the segment as if the re-run stopped at its limit: two
  rounds on the host.
- The kernel searched the segments by their starts for a token's segment, but the
  walk lists them in the order it reaches them. Many tokens took another segment's
  table position and lost their marks. The kernel now searches the segments' indices
  in token order, and the test's header holds a use, which puts its segment first.

With 37,000 tasks the engine's zeroing of its frames and runs at every start was a
third of the kernel's ticks (99 G of 163 G); they are written when pushed instead
(`20270101T091047Z-a2-bench`: 0.9 G).

What remains: the heaviest invocation's time, which is the engine's own traffic per
operation; the upload (25–57 ms) and the download (43–120 ms) of a call; and the
skeleton walk of pass B, which would replace the host walk that produces the segments
and the macro table.

## The clock the kernels ran at

The clock monitor beside every GPU step records the SM clock every 200 ms. Its rows
for the expansion steps show the same shape in every run: the GPU idles at 300 MHz
while the host walks the unit, and the clock rises from 585 MHz while the expansions
run, reaching 825 to 945 MHz by the end of the step. A whole step's GPU work lasts
under two seconds, and the T4 takes several seconds of sustained work to reach its
1590 MHz. So the steady times above were measured on a GPU whose clock was rising,
and the earlier, slower runs were measured partly at 1590 MHz: the table's
progression mixes clock states.

The bench now brings the GPU to a named state before it times an expansion
(`--clock`): loaded until its clock stops rising, idle until it stops falling, or
neither; and it reads the clock before and after every timed expansion, by the
device's PCI name, which is the name `nvidia-smi` knows it by. The notebook measures
the reference compiler in the cold and the warm state as well.

| Run | Measurement | Result |
| --- | --- | --- |
| `20270101T110326Z-a2-bench` | Reference compiler, amalgamation, from an idle GPU | PP 142.44 ms; its clock rose from 300 to 1230 MHz while it ran |
| `20270101T110326Z-a2-bench` | Reference compiler, amalgamation, at 1590 MHz | PP 49.15 ms |
| `20270101T110326Z-a2-bench` | Hearth, 10,240 tasks in blocks of 32, from an idle GPU (585 MHz) | 133.0 ms, 0 differences |
| `20270101T111529Z-a2-bench` | Reference compiler, cold and warm | 120.58 and 48.93 ms |
| `20270101T111529Z-a2-bench` | Hearth loaded with expansions until the clock stopped | 585 MHz: an expansion leaves the GPU idle for most of its time, and the GPU raises its clock only under sustained work |
| `20270101T111529Z-a2-bench` | Hearth, the kernel at 255 registers, storage interleaved against contiguous | 73.7 G against 73.1 G ticks: the layout makes no difference to the kernel |
| `20270101T111529Z-a2-bench` | Hearth, the kernel held to 128 registers | Two blocks resident instead of one, and 9% more ticks (79.9 G): the spills cost more than the second block hides, as before |
| `20270101T111529Z-a2-bench` | Hearth, a wave of 32,768 tasks against 10,240 | Kernels 23.8 against 40.6 ms: nearly every task runs in one wave, so the heavy tasks share one wave instead of spreading over two |

The host a session runs on differs too: the same host walk took 13 s in one session
and 21 s in the next, and the phases of transfers and launches moved with it (the
decoding of the directives, 7 ms and 18 ms). Times compare within a run; across runs
the clock readings and the walk's time go with them.

## At a sustained clock

The bench's load is the lexing kernels alone, run over the slab uploaded once: the
first attempt loaded the GPU with expansions and stopped at 585 MHz, the second lexed
the slab anew at every step, uploading the source each time, and stopped at 585 MHz too.
From `20270101T112723Z-a2-bench` on, the clock reads 1590 MHz before and after every
timed expansion.

| Run | Change | Steady, 10,240 tasks | Kernels | The rest |
| --- | --- | ---: | ---: | --- |
| `20270101T112723Z-a2-bench` | before | 61.4 ms | 18.3 ms | lexing 7.0, the directive pass's downloads 7.0, the outputs' download 13.2, transfers and host 16 |
| `20270101T113949Z-a2-bench` | the expansion lexes; the directive pass stands apart | 69.7 ms | 18.4 ms | 15 ms between the lexing and the kernels: the slab laid out anew and cloned for every expansion |
| `20270101T115239Z-a2-bench` | the substitution's state by value; the slab and the output buffers kept from one expansion to the next; their room taken once | 51.5 ms | 16.6 ms | lexing 6.9, the outputs' download 14.7, transfers and host 13 |

With 32,768 tasks in a wave, nearly every task of the amalgamation runs in the first
wave: 14.0 ms of kernels and 50.5 ms in all (`20270101T115239Z-a2-bench`), against
50.5 to 61.4 for the earlier settings.

The reference compiler in the same session (`20270101T115239Z-a2-bench`), on the
amalgamation:

| Clock state | Reference: upload, PP, lexing the result, download | Hearth, the whole expansion |
| --- | --- | ---: |
| Idle GPU, 375 MHz rising | 3.36 + 143.75 + 1.50 + 3.41 = 152 ms | 82.5 ms at 585 MHz |
| Sustained, 1590 MHz | 2.80 + 49.25 + 1.10 + 2.43 = 55.6 ms | 50.5 ms |

The reference's preprocessing kernel alone is 49.25 ms at 1590 MHz: a little faster than
Hearth's whole expansion. Its preprocessed output is 2.58 MB against Hearth's 688,156
tokens; the two are not compared token for token, and the reference's lexing of its own
output is not Hearth's lexing of the raw file.

Three findings of these runs:

- **Faulting pages in is a cost on the session's host.** Laying the unit's 8.7 MB slab
  out into fresh pages took 10 to 16 ms, and an output buffer growing into fresh pages
  took up to 14 ms in one wave. The slab and the output buffers are kept from one
  expansion to the next now, and the buffers take their room once, after the first wave.
- **The per-operation readings are not barriers.** The lookup of a macro read 40 K ticks
  a call in one build and 2 K in the next with the lookup unchanged: the compiler moves
  a load across the clock readings, and the reading takes in whatever it moved. The
  counts are sound, the totals are sound, and a single operation's ticks are an
  impression.
- **The build script of `hearth-gpu` watched only the device crate.** The ABI crate is
  compiled into the kernel, and an edit to it left the kernel as it was while every gate
  passed; the Kaggle runs build from a clean checkout and were not affected. The script
  watches both now.
