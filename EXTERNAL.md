# Replaying the S14 comparison

Run `python reproduce.py` or `python srcDDIC/external_rates.py`. This retrospective illustration uses the same 500 pairs in the same order as `results/extension/locked/observations.npz`, after the locked receiver evaluation. It is not a second independent validation. No images or weights are included.

`results/paired30/external_rates.csv` stores the selected WebP file size, full-frame RGB PSNR and quality, then left main and hyperlatent byte counts and PSNR at two local Cityscapes LDMIC checkpoints. Missing PSNR outside the 5% window is intentional: only close candidates were decoded. Right strings are generated locally at the receiver. The 4-byte primary header includes a model byte and a 3-byte big-endian length for the main string. Select by **integer** absolute distance from DDIC file bytes, preferring 16 in a tie. Then test tolerance by integer cross multiplication for both comparators. Correcting the floating-point tie at index 496 (972 vs 812 and 1132 bytes) does not affect any reported subset.

Local LDMIC, N=M=192, joint context transfer, CompressAI 1.2.8, legacy entropy parameter names converted before strict loading; not author-released weights. Checkpoint SHA256:

- MS-SSIM 16: `47b7b3d27386e7c1e463322c255403a7595fa0976cefc1eb810f0c952377fb22`
- MSE 1024: `c9a669976c9c414f49b08228a98a5ef76bb0ff19935d949e40ba27f3d4419428`

WebP uses libwebp 1.6.0, method 6, integer Q=0..100, closest full file and lower Q on ties. Only the chosen WebP outcome is archived. WebP has no side view. These comparisons do not reproduce model training, establish population superiority or isolate the effect of the entropy coder. Letters on the scatter plots refer to the selected examples in the illustrated version only. No visual panel can be regenerated from these summary statistics.
