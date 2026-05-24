When dropping precision from high-resolution floating-point numbers ($FP32$) down to ultra-low-precision representations like 4-bit, accuracy doesn't decline in a linear fashion. Instead, the behavior splits sharply based on the **data type structure** used to store the numbers.

The progression is best understood by looking at how the bits are allocated and where the precision loss actually occurs.

---

### The Precision Continuum

```
 [Highest Accuracy]  FP32 ---> FP16 ---> FP8 ---> FP4  [Steep Cliff]
                                                  |
                                                  v
                                                INT8 (Requires structural mapping)

```

### 1. The Safe Zone: $FP32 \to FP16$

* **Accuracy Impact:** Virtually imperceptible.
* **Why:** $FP32$ uses 32 bits (1 sign, 8 exponent, 23 mantissa/fraction). $FP16$ reduces this to 16 bits (1 sign, 5 exponent, 10 mantissa). Deep neural networks are inherently resilient to this change because the fractional precision provided by 23 mantissa bits is massive overkill for tracking weights and activations. For an object detector like YOLOX, dropping to $FP16$ yields a massive $2\times$ performance boost with essentially zero change in your bounding box locations or confidence scores.

### 2. The Modern Sweet Spot: $FP16 \to FP8$

* **Accuracy Impact:** Extremely minor (frequently less than $0.1\%$ variance in mAP).
* **Why:** $FP8$ formats (like E4M3, which uses 4 exponent and 3 mantissa bits) preserve the fundamental nature of floating-point math. Because it retains an exponent, it can still represent very small or very large values smoothly. 4th-generation and newer Tensor Cores use automatic per-tensor scaling factors to keep the weights inside this tight native range, ensuring that accuracy degradation is negligible without requiring any model retraining or complex calibration.

### 3. The Structural Shift: $FP8 \to INT8$

* **Accuracy Impact:** Variable. It can range from perfect to catastrophic depending on calibration quality.
* **Why:** Integers ($INT8$) have **no exponent**. They are evenly spaced, linear steps between $[-128, 127]$. Because neural network activations are not distributed linearly (they usually look like a bell curve clustered around zero with long, thin tails), forcing them into integer boxes is brutal.

To prevent clipping the outliers or losing all resolution in the center, you have to run a **calibration dataset** to find an optimal scaling factor. If your calibration images don't perfectly represent your real-world runtime environments, $INT8$ accuracy can fall off a cliff.

### 4. The Edge of the Cliff: $FP8 \to FP4$

* **Accuracy Impact:** Modest to severe if unmanaged; highly dependent on model architecture.
* **Why:** With only 4 bits of total space, you have a massive information bottleneck. Standard native quantization here causes severe precision drops because there aren't enough bits to represent both a functional dynamic range and fractional precision.

To solve this, the RTX 50-series (Blackwell) relies on **NVFP4**, which uses a specialized microscopic block scaling technique. Instead of scaling an entire layer at once, it groups tiny clusters of 16 elements together and applies independent, high-precision scaling factors to them. This architectural trick is what allows 4-bit inference to retain tight accuracy profiles that closely rival $FP8$.

---

### Summary of Loss Characteristics

| Step | Information Loss Mechanism | Typical YOLOX Impact | Deployment Prerequisite |
| --- | --- | --- | --- |
| **$FP32 \to FP16$** | Truncation of redundant fractional decimals. | **None.** Identical inference targets. | None (Universal drop-in). |
| **$FP16 \to FP8$** | Compression of range and fractional depth. | **Negligible.** Rare box shifts ($<1$ pixel). | None (Supported on RTX 40/50 series). |
| **$FP8 \to INT8$** | Quantization noise from forcing curves into linear boxes. | **Low to Moderate.** Bounding boxes can jitter; low-confidence targets may vanish. | **Requires explicit Calibration** using real-world image samples. |
| **$FP8 \to FP4$** | Extreme bit starvation (only 16 total states available per element). | **High** unless using Blackwell's micro-scaling hardware. | **Requires specialized tooling** (TensorRT Model Optimizer). |