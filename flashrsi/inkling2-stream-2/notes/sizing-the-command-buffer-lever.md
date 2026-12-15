# Sizing the command-buffer lever from the source, not from the wait table

Written 2026-12-15 while round 65 held the device. No measurement here - every
claim is either a figure already recorded by this campaign or a line of source,
AST-queried.

## What the lever is worth

The decode step issues **979 command buffers a token** (round 63's table, 2,340
kernels). Of those, 482 - **49%** - belong to kernels whose entire cost is the
round trip:

| kernel | buffers a token | ms a buffer, round 63 run 3 |
|---|---|---|
| conv_taps | 176 | 0.351 |
| rms | 98 | 0.375 |
| mix_apply | 96 | 0.323 |
| sigmoid_mul | 48 | 0.314 |
| vnorm_heads | 48 | 0.336 |
| conv_taps_dynamic | 16 | 0.348 |

Round 63 measured `sigmoid_mul` at **0.193 ms** in its fastest run against
round 53's offline empty command buffer at **0.1881 ms** - agreement to 2.6%.
These kernels do almost no work. The 482 buffers cost **91 ms a token** at that
floor and **166 ms** at run 3's rates.

**Dependency is not the obstacle.** Round 53 measured `t(n) = 0.2250 + 0.00339n`
for n dispatches in one command buffer: an extra dispatch costs 0.00339 ms where
an extra buffer costs 0.1881. Serial, dependent kernels can share one buffer at
1/55 of the price, because order inside a buffer is already guaranteed. Round 62
batched three groups because they were *independent*, but independence was never
the requirement.

## What the obstacle actually is

`run_groups` (`crates/ds4_metal/src/inkling2_session.rs:919`) is the whole
story. Per call it does:

```
let cmd = self.queue.new_command_buffer();   // :926
...encode exactly one dispatch...
enc.end_encoding();                           // :935
cmd.commit();                                 // :937
cmd.wait_until_completed();                   // :938
```

One buffer, one dispatch, one host wait. And every helper above it round-trips
through host memory. `norm` (`:1344`) is the pattern:

```
fn norm(&self, w: &[f32], x: &[f32]) -> Vec<f32> {
    let wb = self.wbuf(w);      // upload
    let xb = self.act_buf(x);   // upload
    let ob = self.new_f32(d);   // allocate
    self.run_groups(...);       // buffer, dispatch, commit, WAIT
    self.read(&ob, d)           // download
}
```

`mix` (`:1365`) and `conv_step` (`:1411`) have the same shape. So the decode
loop is host-resident Rust holding a `Vec<f32>` between every single kernel,
which is what the stat line's `activations 261.041 s over 6,870,711 calls` and
`readback 24.836 s over 5,567,208 calls` are counting.

**So the lever is not "batch the command buffers". It is "stop materialising
every intermediate on the host."** That is a dataflow change through the decode
path - helpers returning GPU buffers instead of `Vec<f32>` - not a regrouping of
what already exists. Anyone who reads round 62's 0.219 ms a buffer and prices
the remaining 979 at 183 ms a token is right about the prize and wrong about the
cost of collecting it.

## The pattern already exists, once, in the same file

The decode path's expert block is already one command buffer: between lines
2280 and 2700 there is a single `new_command_buffer` at **:2458** and a single
`commit`/`wait_until_completed` pair at **:2673-2674**, carrying the 24
dispatches round 53 timed at 0.3175 ms. Whatever is done to the rest of the path
has a working precedent 200 lines away.

## Where the buffer MUST still be cut

Not everywhere can be merged, and the cut points are host decisions, not
dependencies:

- the router's top-k, which the host reads to choose which experts to bind -
  that is a mandatory readback once a layer;
- anything the sampler or a correctness probe reads.

Per layer that is about two cuts, so the floor for this design is roughly
**2 x 48 = 96 buffers** against today's 979. At round 62's own measured
0.219 ms a removed buffer that is **183 ms a token**, 18% of a 1,038 ms step -
the largest un-refuted lever this campaign has, and the one that does not depend
on the memory tier at all.

## What this note does not claim

It does not claim the change is safe. Round 62 shipped a batching change with a
construction-time self-test that runs three norms as three encoders and again
inside one, panicking above 1e-6, precisely because sharing an encoder is the
one new thing being done to the GPU. Any round that takes this lever should
carry the same net, and should be predicted against the per-kernel table rather
than the KPI, which round 63 showed cannot resolve a change this size against a
1.3-1.5x machine-state factor.
