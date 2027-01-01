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
retries 34 ms. The skeleton walk of pass B would cut tasks where no invocation is in
progress, and the tail with it. The engine's remaining traffic per token is being
counted by kind before more is changed.
