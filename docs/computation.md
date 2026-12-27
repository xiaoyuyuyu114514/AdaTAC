# Computation as the number of dates changes

For the fixed spatial footprints in Table 2, let $N$ be the number of available observations and $L$ the number of temporal positions seen by the network. For variable-length inference the two are equal. The measurements cover network inference for one sample. A multiply and an addition count as two FLOPs.

$$
F(N) = aN + b,\qquad
\frac{F(2N)-F(N)}{F(N)} = \frac{aN}{aN+b}.
$$

Here $a$ is the added computation for another observation and $b$ is the work independent of $N$. The fractional increase for a doubling is exactly the share of the original computation that grows with sequence length. The coefficients depend on the architecture, map size, band count and input policy.

| Model | PASTIS, 128 × 128 equivalent | MTLCC, 24 × 24 |
| --- | ---: | ---: |
| AdaTAC | 0.073534 N + 12.680917 | 0.00267046 N + 0.445594 |
| VistaFormer | 59.896398 | 1.412638 |
| U-TAE | 2.995667 N + 2.689270 | 0.10730707 N + 0.093549 |
| TSViT | 710.420269 | 17.235901 |
| Exchanger + U-Net | 15.961424 N + 115.433554 | 0.56114381 N + 4.058063 |
| Exchanger + Mask2Former | 15.961424 N + 172.880014 | 0.56114381 N + 6.158835 |

All entries are in GFLOPs. The [coefficient file](../results/flops.csv) retains more digits. Fixed costs for VistaFormer and TSViT apply to the input policies below.

## What grows with the observation count?

**AdaTAC.** Let $P$ be the number of pixels, $B$ the number of bands, $C$ the number of shallow features and $K$ the number of ordered windows. For one observation the pointwise projection, the depthwise spatial convolution and the content scores require $2PBC$, $18PC$ and $2PCK$ FLOPs. Both the feature mean and the local change contract the time axis once. Together these contractions use $4NPKC$ FLOPs over the season. The total for these five operations is

$$
2NPC(B+9+K) + 4NPKC = 2NPC(B+9+3K).
$$

For $P=128^2$, $B=10$ and $K=C=24$ this gives 71,565,312 FLOPs per date. The measured per-date total including patch statistics and counted elementwise operations is 73,533,816. The temporal convolution receives 24 windows and the residual U-Net receives one projected map regardless of $N$. The 23-date and 46-date totals are 14.3722 and 16.0635 GFLOPs.

**U-TAE.** The spatial encoder processes each date separately. With a fixed number of queries, attention and weighted skip aggregation also scale linearly with $N$. The multiscale decoder runs once. Each additional PASTIS date costs 2.9696 GFLOPs in the spatial convolutions alone.

**Exchanger.** Each of the two stages exchanges information between $N$ dated feature vectors and a fixed number $G$ of groups. The two directions use attention matrices of sizes $G$ by $N$ and $N$ by $G$. Linear projections act on each date and the group-wise processing is independent of $N$. Both decoders therefore share the same slope. Their intercepts differ by the costs of the spatial heads.

**VistaFormer.** The input is padded or subsampled to 60 positions on PASTIS and 46 on MTLCC. Temporal strides determine the number of maps that enter spatial attention at each stage. These lengths remain fixed when raw dates are removed.

**TSViT.** Temporal attention operates on $L$ observation positions and $M$ class tokens. Each attention matrix has $(L+M)^2$ entries. Here $L=60$ for PASTIS and $L=16$ for MTLCC. Shorter series are padded and longer series are sampled. Changing $L$ in the architecture would change the cost.

## How to check the coefficients

The [operator counts](../results/operator_counts.csv) come from 84 forward passes with the model definitions and checkpoint sizes used in the comparison. The variable-length models use nine lengths on PASTIS and eight on MTLCC. Each of the two fixed-input models was profiled four times per dataset with its prescribed input length. The raw observation count in those rows lists the corresponding input scenario.

The count covers convolutions, transposed convolutions, dense and batched matrix products, attention products and the profiled additions and multiplications. We count a composite attention call once. Shape-only probes, disk access and data preparation are excluded. PASTIS uses equal-area scaling for tiled networks. A native $h$ by $h$ pass is multiplied by $(128/h)^2$. The actual wall time of padding and stitching can differ. The main AdaTAC estimate uses the 128 × 128 model. The component illustration in Fig. S1 uses the 32 × 32 model, which costs 16.0661 GFLOPs per equivalent map.

```bash
python scripts/check_flops.py
```

The script sums each operator row, converts to a common area, computes the slope and intercept from the two reference lengths, and verifies every other measurement independently. [Per-length totals](../results/flops_by_length.csv) · [Implementation links](baselines.md)

## Profiling a new length

The AdaTAC network can be profiled without downloading imagery or weights. The commands below run the real network on synthetic inputs using the published dimensions. CUDA is used when available. Profiling a full PASTIS map on the CPU can take several minutes and requires more memory than inference alone.

```bash
python -m adatac.compute pastis --dates 23 46
python -m adatac.compute mtlcc --dates 18 36
python -m adatac.compute pastis --variant V7 --dates 12 23 46
```

[Variant and ensemble costs](../results/variant_flops.csv) report the same coefficients for all Table 4 networks and Table 5 combinations. For each dataset, all nine networks were profiled at four input lengths. Disabled summary channels in V1, V4 and V5 retain their layout for compatibility. V6 masks the content scores. These rows describe the executed model. A zeroed feature does not remove its computation.

Each ensemble member runs its own feature extractor. For a set of members $S$, their network costs add to $N\sum_{j\in S}a_j+\sum_{j\in S}b_j$. The CSV reports this sum and excludes the final class-weighted reduction, which is independent of $N$. The eight-member transfer ensemble on PASTIS uses 122.82 GFLOPs in member networks at 46 dates, compared with 16.06 for the single model. On MTLCC, the nine networks use 4.68 GFLOPs at 36 dates, compared with 0.54 for the single model.
