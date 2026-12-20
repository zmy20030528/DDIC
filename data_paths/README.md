# Data and tensor contracts

Obtain images directly from the providers and respect their terms. No absolute paths are required. For Cityscapes pair `leftImg8bit/{train,test}/city/*_leftImg8bit.png` with the corresponding `rightImg8bit` file. Bilinearly resize the entire RGB pair to 256 wide by 128 high. Use the 2,975 training pairs for counts and scorer fitting, never the 1,525 test pairs. For KITTI use the Stereo and Scene Flow pairs, both directions, a 370 x 740 centre crop, then the same resize. Fit on 788 pairs, evaluate 395 pairs. The paired test grouping is in `results/kitti_idx.npy`.

## From external transforms

Use the same frozen primary encoder on each view independently. Round to signed integers, validate the range [-128,127], and map z to 2z if nonnegative, otherwise -2z-1. The unsigned byte arrays `x` and `y` have shape [n,192,8,16], C order. The right side `rgb` is uint8 [n,128,256,3]. Use `np.savez('train.npz', x=x, y=y, rgb=rgb)` on training pairs only. The original transform checkpoints are not shipped. A different transform or sample order will not reproduce the paper's files. The public archive supports numerical replay without these checkpoints.

```python
import numpy as np
from srcDDIC.fit_side import fit
with np.load('train.npz', allow_pickle=False) as a:
    pc, _, pn = fit(a['x'], a['y'])
pc.astype('<f8').tofile('pc.bin')   # 8 x 6144
pn.astype('<f8').tofile('pn.bin')   # 8 x 49152
```

For evaluation export test `x` and `y` with `.tofile('x.bin')` and `.tofile('y.bin')`. Export only the side observations with `np.save('side_rgb.npy', rgb)` or `np.save('side_y.npy', y)`. Profiles 128+11j+i use zero-based checkpoint j and i in 0,3,4,5,6 for 0,.002,.005,.010,.020. Profile 172+j denotes .030. The dataset and checkpoint are pre-agreed. No probability sequence from the primary image may enter the receiver. The synthetic test has no dataset dependency.

## Evidence files

`dataC` and `dataK` are Cityscapes and KITTI summaries. Each compressed array with a configuration key contains sizes, matching counts, and numbers of incorrect symbols per image before and after checking. Quality arrays `q0` through `q3` store PSNR and MS-SSIM. `city24` adds neural outcomes, keyed by the same packet hash. Configurations are repeated decisions on the same images, not independent samples. The raw and verified keys store errors, not latent tensors. Bench records are from a single untraced run and a separate observer run, not multiple timing repetitions.
