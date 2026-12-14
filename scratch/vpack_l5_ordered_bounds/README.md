# M5 ordered half and branch-bound encoder screen

**Decision for fs-iy1g: KILL.** The spill-free vpack candidate encoded 20,000 seeded, 384-dimensional Gaussian vectors in a median 67.0 ms. The production encoder took 20.4 ms. Both returned identical packed codes and FP16 scales and biases. Across ABBA, BAAB, and ABBA rounds, candidate throughput was 0.304–0.313 times baseline (median 0.305). Promotion required at least 1.40 times baseline.

The scratch port visits the half with the smaller relaxed error first, then uses warp-wide exact min-sum bounds to skip losing lists. Register demand limits the direct weight-encoder port. The M5 compiler reported stack spill bytes per thread for the following generated, constant-buffer-compatible kernels.

| Kernel | Original | Direct bound | Compact variant |
| --- | ---: | ---: | ---: |
| B2 six-alpha weights, R4 | 208 | 272 | 48 with repeated coefficient evaluation |
| A2 exact weights, R4 and R5 | 1,440 | 608 with streamed candidate masks | — |
| B2 six-alpha selector with two finalists, R4 and R5 | — | 304 | — |

For the vpack R4 encoder, packing the coefficient rankings reduced the measured spill to 48 bytes. Reloading features reduced it to 32 bytes. Recomputing coefficients as needed eliminated it at the measured runtime cost. The two-finalist selector hit its explicit Apple10 spill rejection gate. The weight variants stopped at the compiler gate, so weight parity, held-out model quality and wall-clock speed remain unmeasured. These findings apply to the tested kernel constructions.

The worker reserved four cores with headroom. It recorded nominal thermal state at both ends and zero swap growth. The benchmark timed complete unwarped `encode_l5_r4` calls on the same data and warmed kernels. The scratch compiler audit used the repository's Mach-O Field 14 parser for the Metal device and constant buffer address spaces. [Measured rounds and compiler results](receipt.json)

To reproduce on the recorded production revision, run `probe_encoder.py` from a writable scratch directory under the M5 fast-worker benchmark profile with four cores and headroom. The runner writes `result.json` there. The receipt identifies the exact submitted command and bundle by SHA-256.
