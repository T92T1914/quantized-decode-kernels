# Error bounds

Two bounds are used in the tests. The first covers what quantization does to a weight. The second covers how far a kernel may sit from the float32 reference on the same quantized weights. Both follow from the rounding model in which one operation in a format with unit roundoff `u` returns the exact result times `1 + d`, with `|d| <= u` ([Higham](https://doi.org/10.1137/1.9780898718027)). For float32 `u = 2^-24`, and for `bfloat16` `u = 2^-8`. Underflow and overflow are outside the model.

## Quantization of one weight

The 4 bit format stores the scale `s` and the offset `b` of a group in `bfloat16`, so the stored values `s'` and `b'` differ from the float32 numbers that the quantizer rounds. A weight inside the stored range `b'` to `b' + 15 s'` is rounded to the nearest step and lies within `s' / 2` of its value. A weight outside that range is clipped to the nearest end. Without rounding the range has the width of the group, `t - l` for its smallest weight `l` and its largest `t`. It starts at the [offset](choices.md#the-offset) `b`, so the smallest or the largest weight can lie outside it by `|b - l|`. Rounding moves the ends by at most `2^-8 |b|` at the bottom and `2^-8 (|b| + (t - l))` at the top. Writing `m = |b| + (t - l)`, the error of any weight is at most

```
max(s' / 2, |b - l| + 2^-8 m) + 8 * 2^-24 * m
```

The last term covers the float32 arithmetic of the quantizer and of the reconstruction, with room to spare. The 8 bit format has no offset and spans the largest magnitude in the row. The same argument gives its bound with `m` set to that magnitude and without the term `|b - l|`.

## A kernel against the reference

An output is a sum of `n` products `x_j w_j`, where `n` is the input size. A kernel is expected to dequantize in float32, accumulate in float32 in any order and round the result once to `bfloat16`. The inputs and the stored integers convert to float32 exactly. Forming a 4 bit weight takes at most two rounded operations and each term is part of at most `n` rounded operations after that, so a float32 evaluation differs from the exact sum `y` by at most `g M`, where

```
M = sum_j |x_j| |w_j|
g = k 2^-24 / (1 - k 2^-24),   k = n + 2
```

The kernel rounds its float32 sum once more, to `bfloat16`, and the reference does not. So

```
|kernel - reference| <= 2^-8 |y| + 2 g (1 + 2^-8) M
```

At `n = 8192` the factor `g` is about `4.9e-4`. This is a worst case bound and not an estimate of typical error. It assumes that no intermediate sum is held in a format narrower than float32. A kernel that accumulates in 16 bits is outside it.
