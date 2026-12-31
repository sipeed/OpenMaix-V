# Testing MXFP8 weights on stories260K

[Level 2](level2.en.md) · [中文](story-mx8.md) · [Metrics](../data/story/mx8.json) · [Four prefixes](story-long.en.md)

The open OCP MXFP8 format encodes projection weights as E4M3 values sharing one E8M0 scale per 32 input channels. This host experiment applies our own rounding and storage rules to `stories260K` to isolate weight rounding error; native device graphs and board results remain open.

Zero-pad each row to a multiple of 32. For each nonzero group take the floor of the binary logarithm of its peak magnitude minus eight. Raise two to that exponent to get the scale. Zero groups use scale one. E8M0 stores the exponent plus 127, excluding 255. Divide each weight by its scale and round to nearest even E4M3FN with saturation at ±448. Store codes and scales as separate row-major arrays. Of 259,328 original matrix values, 2,384 exceed the local range. The 265,728 padded codes and 8,304 scales take 274,032 bytes excluding gains.

Fixed histories match 487, 476, 481 and 492 times, or 1,936/2,045 in total. Unscaled E4M3FN matched 1,927 times. Both first diverge at the same positions in free runs. Only this dataset was checked for exact expansion to BF16. Arithmetic uses double precision on the host.

From the project root with NumPy installed, choose a new output file.

```sh
python3 -m optional.mx8 /path/to/stories260K.bin mx8.json
```
