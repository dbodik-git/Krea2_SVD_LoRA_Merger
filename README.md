# Krea2 LoRA Workbench

A CPU-based desktop workbench for inspecting and processing Krea2 LoRAs. The GUI combines the original weighted LoRA Merger with a separate **LoRA Tools** tab for SVD rank reduction, rank recommendations, structural analysis, and structural stripping.

The two main tabs run in one Tkinter window. A shared task lock prevents memory-heavy operations from running concurrently. The original command-line interface is still available for **merging**; SVD Resize and Structural Stripper are currently GUI tools.

Typical merger use: combine a style LoRA, a character LoRA, and a detail LoRA into one `.safetensors` file with fixed coefficients, instead of stacking them at generation time.

## Features

- **Weighted LoRA merging:** combine multiple inputs with an individual coefficient for each. Negative coefficients are supported.
- **Uniform output rank:** QR decomposition plus a small-core SVD avoids constructing each full dense update matrix for ordinary LoRA layers.
- **CPU processing:** the workbench's merge, SVD Resize, analysis, and stripping workflows use the CPU. No GPU or VRAM is required.
- **Merger CPU-thread control:** choose 1–20 PyTorch intra-op threads for a merge in the CLI or Merger tab (default: 6). More threads are not always faster; benchmark on the target CPU.
- **Merger diagnostics:** merge runs report elapsed time and process working-set measurements. The sampled peak can miss brief spikes; working set includes shared and private resident pages and is not the same as total system RAM.
- **Header preflight:** files added to the Merger tab are checked for SafeTensors structure, supported keys, A/B shapes, and compatibility with other selected inputs without loading tensor payloads.
- **Rank recommendations:** SVD analysis reports ranks meeting 95%, 98%, and 99% global SVD-energy targets. The suggestion is informational; visual A/B testing is still necessary.
- **Forge Neo sidecar JSON:** the merger can combine activation and negative text, average available preferred weights, and write a compatible JSON file beside the merged LoRA.
- **Output protection:** source files are not modified. LoRA Tools refuses to use the source as its output or overwrite an existing output. It saves through a temporary file and verifies the serialized tensor keys before publishing the result.
- **Serialized work:** the Merger and LoRA Tools share a task lock, so merge, SVD, strip, and analysis jobs do not run simultaneously.
- **Optional themed GUI:** `ttkbootstrap` provides the theme selector and colored controls. Without it, the GUI falls back to standard Tkinter ttk widgets.
  
<img width="912" height="1113" alt="screen1" src="https://github.com/user-attachments/assets/e149a4cd-bb35-4481-89b9-1bbee977ab94" />
<img width="902" height="1108" alt="screen2" src="https://github.com/user-attachments/assets/94a3e237-a34e-428c-afbd-40a13de69fcc" />

**Memory note:** CPU-only does not mean low-memory. The standard merger loads the selected input payloads into RAM. SVD Resize and Structural Stripper also build output tensors in RAM. Matrix-free LoKr mode reduces source-payload and Kronecker-expansion memory, but output factors and runtime workspaces still use RAM. Large files may need several gigabytes of free memory.

## Requirements and installation

- Python version supported by the pinned PyTorch build for your operating system (Python 3.10 or newer is recommended).
- `torch` and `safetensors`.
- For the GUI: Tkinter (usually included with Windows Python installers).
- Optional GUI styling: `ttkbootstrap`.

The repository's `requirements.txt` pins the full dependency set, including PyTorch and ttkbootstrap:

~~~bash
python -m pip install -r requirements.txt
~~~

The CLI merger can run without Tkinter and ttkbootstrap. For a CLI-only environment, install a compatible PyTorch build and `safetensors` instead of the full GUI requirements. A CPU-only PyTorch build is sufficient.

Keep the application files together in the same directory. In particular, the merger imports the helper modules `lokr_to_svd_lora.py` and `matrix_free_lokr.py`, while the GUI's LoRA Tools tab uses `lora_tools_tab.py`, `forge_neo_lora_core.py`, and `svd_rank_advisor.py`. No Forge Neo or Gradio installation is required.

Avoid installing these packages into Forge Neo's Python environment unless you intentionally want to modify that environment. A separate Python environment is recommended.

## Usage

### Launch the GUI

Run the script without command-line arguments:

~~~bash
python Krea2_SVD_LoRA_Merger.py
~~~

The window has two main tabs: **LoRA Merger** and **LoRA Tools**.

### LoRA Merger tab

1. Click **Add files…** and select the input LoRAs. Each file receives a header-only preflight check when added.
2. Set one coefficient per input (default: `1.0`). Negative coefficients are allowed.
3. Choose the output path, target rank, output dtype, and CPU thread count.
4. Review the **Forge Neo activation text** field. It is populated from input sidecar JSON files when available and can be edited.
5. Optionally enable **Dry run** to validate headers and the planned merge without writing an output, or disable **Write Forge Neo sidecar JSON**.
6. Click **Run merger**. The live log shows progress and diagnostics. **Cancel** requests cancellation at a safe point.

Defaults in the Merger tab are target rank 32, output dtype `bf16`, and 6 CPU threads. The thread selector accepts values from 1 to 20.

When ttkbootstrap is installed, use the theme selector at the bottom of the tab. The initial theme is set by `DEFAULT_THEME` in the script.

#### LoKr options

The Merger tab offers two optional LoKr modes. They are mutually exclusive:

- **Preserve full LoKr rank until the final SVD** (`--lokr-full-rank`): convert direct full-matrix LoKr factors to exact full-rank A/B factors, combine them with the other inputs, and perform one final merge SVD. This avoids the default mode's intermediate LoKr rank truncation, but can use substantially more RAM. The default preflight limit for expanded float32 A/B factors is 2 GiB.
- **Matrix-free joint SVD** (`--lokr-matrix-free`): combine direct full-matrix LoKr and ordinary LoRA through an implicit linear operator. It does not materialize the Kronecker matrix or expand LoKr into full-rank A/B factors. It uses randomized SVD, so the result and reported residual are approximate. The default algorithm-workspace preflight limit is 2 GiB.

The GUI can suggest or enable matrix-free mode after detecting a LoKr input; the user can change the option. Workspace and expanded-factor preflight estimates are not guarantees of total process memory. They exclude some or all input payloads, output tensors, temporary allocations, and Python/PyTorch runtime overhead.

### LoRA Tools tab

Choose one `.safetensors` file at the top of the tab. The tools are arranged as two inner tabs, **SVD Resize** and **Structural Stripper**. A shared **Dry run** checkbox validates or estimates the selected operation without writing an output.

#### SVD Resize

SVD Resize reduces the rank of supported Krea2 LoRA A/B pairs using CPU QR + small-core SVD.

Supported Krea2 key layouts include:

- PEFT-style `.lora_A.weight` / `.lora_B.weight`, including `.default` variants.
- Kohya-style `.lora_down.weight` / `.lora_up.weight`.
- Krea2 namespaces under `diffusion_model.blocks`, `diffusion_model.txtfusion`, `transformer.transformer_blocks`, and `transformer.text_fusion`.
- Flattened Kohya Krea2 namespaces beginning with `lora_unet_blocks_` or `lora_unet_txtfusion_`.

The resizer requires recognized Krea2 namespaces, paired 2D A/B tensors, one consistent source rank across the file, and matching floating-point A/B dtypes. Supported floating dtypes are F16, BF16, F32, and F64. Integer/quantized factors, mismatched A/B dtypes, unpaired factors, unrecognized layouts, and mixed source ranks are rejected.

1. Select the target rank. The GUI default is 16; it must be at least 1 and no greater than the source rank.
2. Choose the alpha handling mode (default: `match_rank`).
3. Optionally enter a custom output suffix. The default is `_SVD_r{rank}`.
4. Use **Analyze & recommend rank** to inspect the global SVD-energy profile. The recommended rank is not applied automatically; press **Apply recommended rank** to put it in the target-rank field.
5. Run **SVD Resize**, or enable **Dry run** first to review the estimate without writing a file.

The rank advisor uses the real effective update, `(alpha / rank) * B @ A`, when combining energy across layers. Its recommendations target at least 95% (**Aggressive**), 98% (**Balanced**), or 99% (**Conservative**) global SVD energy. Estimated output sizes are tensor-payload estimates; SafeTensors headers and metadata add a small amount. Retained energy is a mathematical compression metric, not a guarantee of visual similarity or quality.

**Alpha handling** controls how the effective LoRA strength is carried to the new rank:

- `match_rank` (default): folds the source `alpha/rank` scale into the new B factor and sets alpha to the target rank. The effective strength is preserved for any source alpha.
- `keep_ratio`: leaves the factors unscaled and scales alpha by `target_rank/source_rank`, keeping `alpha/rank` and the effective strength unchanged.
- `preserve_alpha`: keeps the alpha number unchanged. Since the rank changes, the effective strength changes by `source_rank/target_rank`. The run log reports this factor.

Per-module `.alpha` / `.lora_alpha` tensors are rewritten consistently. If per-module alpha tensors are absent, the tool uses the `ss_network_alpha` metadata value where applicable, or assumes alpha equals the source rank (scale 1).

#### Structural Stripper

Structural Stripper is a Krea2-specific tensor-removal tool, not a generic LoRA optimizer. It currently requires the expected `diffusion_model.txtfusion.` Krea2 signature. If that signature is absent, the operation is skipped and no output is created.

The original Krea2 LoRA stripping approach was developed by **Winnougan** in [Krea2_LoRA_Stripper](https://github.com/Winnougan/Krea2_LoRA_Stripper).
That project credits [**Puppet_Master**](https://civitai.red/user/Puppet_Master) on Civitai Red as the original source of the technique/code for reducing Krea 2 LoRA file sizes by removing diffusion/DIT weights while retaining the text-fusion layers. Original source: [Puppet_Master on Civitai Red](https://civitai.red/models/2742336/nsfw-krea2-low-vram?modelVersionId=3089248)

Available profiles:

| Profile | What it removes |
| --- | --- |
| **Max (txtfusion only)** | Removes tensors under `diffusion_model.blocks.` and the configured auxiliary prefixes (`first`, `last_linear`, `last.linear`, `tmlp_`, `tproj_1`). In the expected layout this is intended to leave the txtfusion portion; keys outside those removal prefixes are retained. |
| **Balanced (keep 50% diffusion blocks)** | Keeps a sampled 50% of detected `diffusion_model.blocks.*` blocks and removes the other detected blocks, plus the configured auxiliary prefixes. |
| **Compact (keep 25% diffusion blocks)** | Keeps a sampled 25% of detected diffusion blocks and removes the other detected blocks, plus the configured auxiliary prefixes. |
| **Light (aux only)** | Removes only the configured auxiliary prefixes; diffusion blocks are retained. |

The default profile is **Balanced**. The default output suffix is `_stripped`. The **Risk threshold (% kept bytes)** defaults to 10%; the log flags a higher fidelity-loss risk when the remaining tensor-byte ratio falls below the selected threshold. This is only a warning heuristic, not a quality score.

Use **Analyze structure** to inspect the Krea2 signature, metadata rank/alpha, tensor dtypes, groups, and sizes without writing a file. Use **Dry run** with a stripping profile to estimate the number and byte share of tensors that would remain.

#### LoRA Tools processing and closing the app

LoRA Tools runs in worker threads and streams messages into its log. The shared task lock prevents it from running at the same time as the Merger tab. There is no force-stop button for LoRA Tools jobs: let the active analysis, SVD, or stripping operation finish before closing the workbench. If a LoRA Tools job is active, the window prevents closing until it has finished. A running Merger job can be cancelled; the window then closes after the current safe point.

**RAM warning:** CPU-only does not mean low-memory. SVD Resize and Structural Stripper build the output tensor set in RAM. The application serializes jobs but cannot guarantee that every large LoRA will fit in the available memory.

### Command-line merger

The command-line interface performs merging; it does not currently expose the SVD Resize or Structural Stripper tools.

Example:

~~~bash
python Krea2_SVD_LoRA_Merger.py --inputs style.safetensors character.safetensors detail.safetensors --weights 1.0 0.7 0.5 --output merged_r32.safetensors --target-rank 32 --dtype bf16
~~~

On Windows Command Prompt, run the example on one line or replace shell line continuations with `^`.

| Option | Default | Description |
| --- | --- | --- |
| `--inputs` | Three example paths in the script | One or more input `.safetensors` files |
| `--output` | Example path in the script | Output `.safetensors` path |
| `--weights` | `1.0` for every input | One finite coefficient per input; negative values are allowed |
| `--target-rank` | `32` | Rank of the merged LoRA |
| `--cpu-threads` | `6` | PyTorch CPU intra-op threads; valid range 1–20 |
| `--lokr-full-rank` | Off | Preserve exact full LoKr factor rank until the final merge SVD |
| `--lokr-max-factor-gb` | `2.0` | Preflight limit in GiB for expanded full-rank LoKr A/B factors |
| `--lokr-matrix-free` | Off | Use approximate matrix-free randomized joint SVD for LoKr + LoRA |
| `--lokr-svd-oversample` | `8` | Randomized SVD oversampling |
| `--lokr-svd-power-iterations` | `2` | Randomized SVD power iterations |
| `--lokr-workspace-max-gb` | `2.0` | Preflight limit in GiB for matrix-free algorithm workspace |
| `--dtype` | `bf16` | Output dtype: `bf16`, `fp16`, or `fp32` |
| `--dry-run` | Off | Validate input headers and the planned operation; write nothing |
| `--overwrite` | Off | Allow replacing an existing output and sidecar JSON; an existing JSON is backed up as `.json.bak` |
| `--no-pause` | Off | Do not wait for Enter after an error in an interactive terminal |
| `--activation-text` | Collected from input JSON files | Activation text for the output Forge Neo JSON; an explicit empty string writes an empty field |
| `--no-forge-json` | Off | Do not write the Forge Neo sidecar JSON |

The example input and output paths are defined by `D`, `DEFAULT_INPUTS`, and `DEFAULT_OUTPUT` near the top of the script. They are placeholders; edit them for your folders or pass `--inputs` and `--output` explicitly.

A merger dry run is header/preflight validation: it does not load all tensor payloads, write an output, or check every tensor value for NaN/Inf. Full payload and numeric checks occur during an actual merge.

## Forge Neo sidecar JSON

Forge Neo pairs a LoRA file with a same-basename JSON file in the same folder: `my_lora.safetensors` uses `my_lora.json`. By default, the merger reads the sidecar JSON files beside the input LoRAs and writes a new sidecar JSON beside the merged output. Inputs without a JSON file are skipped.

| Field | How it is built |
| --- | --- |
| `description` | `Merged LoRA: ` followed by the input file names |
| `sd version` | The most common value among the input JSON files (`Unknown` is ignored). If none has one, the script's `FORGE_SD_VERSION_FALLBACK` is used (`krea`). |
| `activation text` | Phrases from all inputs, comma-separated and deduplicated case-insensitively, or the user-supplied text |
| `preferred weight` | Average of positive values in the input JSON files. Missing values are ignored; `0` is written if none are available. |
| `negative text` | Merged like activation text |
| `notes` | `Merged from: ` plus the input names and the notes from the inputs |

Notes:

- Merge coefficients are already baked into the merged weights. The averaged `preferred weight` is only a starting point; test and adjust it.
- In the GUI, the activation text is populated from the selected input JSON files. Hand-edited text is preserved when files are added or removed; **Reload from JSON** rebuilds it from the sidecars. Clearing the field intentionally saves an empty activation text.
- Without `--overwrite`, an existing output JSON stops the merge before processing starts. With overwrite enabled, the existing JSON is copied to `<name>.json.bak` first because it may contain hand-written notes.
- If the LoRA was saved but the JSON could not be written, the merger reports a warning rather than treating the LoRA save as failed.
- Use `--no-forge-json` or disable the GUI checkbox to skip the sidecar. A merger dry run prints the JSON that would be written.

## Cancelling

The **Cancel** button is available for a running merge in the GUI. Cancellation is requested and handled at safe points, such as between input files or layers and before saving. Saving and output validation are not interrupted once the final write has started. The GUI closes after a confirmed cancellation request is handled.

In command-line mode, press `Ctrl+C`; temporary files are cleaned up. LoRA Tools jobs do not currently have a cancellation control.

## How the merge works

For each ordinary LoRA layer, an input contributes the update:

~~~text
delta_i = weight_i * (alpha_i / rank_i) * B_i @ A_i
~~~

The weighted updates can be represented by concatenating the factors:

~~~text
A_cat = [A_1; A_2; ...]
B_cat = [weight_1 * scale_1 * B_1, weight_2 * scale_2 * B_2, ...]
sum(delta_i) = B_cat @ A_cat
~~~

where `scale_i = alpha_i / rank_i`. If a source has no alpha value, the implementation uses the documented default scale of 1.

The concatenated factors are re-packed to the requested rank:

1. Compute reduced QR decompositions of `B_cat` and `A_cat.T`.
2. Form the small core matrix from the two QR factors.
3. Apply SVD to the core matrix and keep the top singular components.
4. Split the square root of the retained singular values between the new A and B factors.

The output alpha is set to the target rank, giving an effective output scale of 1. If the concatenated source rank is smaller than the requested target rank, the output factors are zero-padded.

The standard merge reports the mean and maximum per-layer relative Frobenius norm of the discarded singular-value tail. This measures rank-truncation loss for the represented layer sum; it does not include final output-dtype quantization error.

## Supported merger formats

- Ordinary LoRA key styles: `lora_down` / `lora_up` (Kohya-style) and `lora_A` / `lora_B` (PEFT/diffusers-style, including `.default`).
- Direct full-matrix LoKr pairs: `lokr_w1` + `lokr_w2`. These are converted internally to ordinary LoRA factors and follow the merge SVD path.
- Alpha keys: `.alpha` or `.lora_alpha`. Missing alpha is treated as alpha = rank (scale 1).
- Ordinary LoRA processing supports 2D linear layers. Convolutional (4D) LoRA layers are not supported.
- Layer names must match between inputs to be summed. A layer present in only one input is retained and re-packed on its own.
- When inputs contain mixed Kohya and PEFT suffix styles, one output key style is selected globally by the most common style, with deterministic tie-breaking. The output does not mix styles and the choice does not depend on input order. LoKr-only output uses Kohya-style keys.

## LoKr modes and error interpretation

The merger offers three approaches for direct full-matrix LoKr together with ordinary LoRA:

| Mode | Processing | Error information |
| --- | --- | --- |
| Default | Convert each LoKr module to ordinary A/B factors at the target rank, then perform the final joint merge. LoKr may be truncated in both stages. | Conversion-stage diagnostics, final-stage truncation error, and a conservative combined-error upper bound when it can be established. |
| `--lokr-full-rank` | Expand LoKr into exact full-rank A/B factors and perform one final joint merge SVD. | The final QR/SVD discarded-singular-value metric describes the single truncation of the represented weighted sum. |
| `--lokr-matrix-free` | Combine LoKr and LoRA with an implicit operator and randomized joint SVD; no Kronecker matrix or expanded full-rank LoKr factors are materialized. | Random-probe relative residual estimate. Approximate, not a formal bound or exact Frobenius error. |

The two explicit modes are mutually exclusive.

### Reading the error diagnostics

- **Default mode:** the final QR/SVD metric is measured against the intermediate sum after LoKr conversion. It does not alone include the earlier LoKr conversion loss. The merger also reports conversion-stage loss and attempts a triangle-inequality upper bound for total error relative to the exact weighted input sum. The bound can be loose and is omitted when it cannot be established.
- **Full-rank mode:** there is no intermediate LoKr truncation. The final discarded-singular-value metric covers the single rank truncation of the represented weighted sum, but not output-dtype quantization.
- **Matrix-free mode:** the residual is estimated with random probe vectors and includes randomized approximation and rank truncation. It is a diagnostic estimate, not a formal upper bound and not guaranteed to equal the optimal rank-k error.
- A warning threshold such as 0.01 is a diagnostic hint, not a universal pass/fail quality standard.

### LoKr alpha convention

For direct full-matrix LoKr, the implementation forms the Kronecker update from `lokr_w1` and `lokr_w2` with scale 1. Stored alpha is checked and recorded for diagnostics but is not applied as an additional `alpha/rank` multiplier. This follows the LyCORIS full-matrix convention documented in the source.

The trainer that produced an arbitrary LoKr file may be unknown. A SafeTensors file without alpha tensors does not reveal the producer's intended scaling convention. The merger therefore prints an **UNVERIFIED** note about producer semantics. If independent evidence shows that a producer applies `alpha/rank` to full-matrix LoKr, adjust that input's merge coefficient accordingly. Do not assume every trainer uses the same convention.

### LoKr memory and repeatability

- Standard/default mode loads all selected source LoRA payloads into RAM.
- Matrix-free mode reads source tensors one module at a time, but output factors still accumulate in RAM. Its workspace preflight excludes source payloads, output tensors, and Python/PyTorch runtime memory.
- Full-rank mode estimates the float32 storage needed for expanded LoKr A/B factors before loading payloads. The estimate does not include every temporary allocation or runtime overhead.
- Matrix-free randomized SVD uses a deterministic per-module seed derived from the module name. Results are repeatable for a given module and settings, although floating-point and library differences can affect bitwise reproducibility.

## Troubleshooting

| Problem | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: tkinter` | The Python installation has no Tk support. Use the CLI with arguments, or install Python with Tcl/Tk support to use the GUI. |
| GUI looks plain or has no theme selector | `ttkbootstrap` is not installed. Install it with `python -m pip install ttkbootstrap`. |
| `Unrecognized tensors ...` | The merger found unsupported or mixed tensor keys (for example LoHa, decomposed/Tucker LoKr, or extra unsupported data). It stops rather than silently dropping them. |
| SVD Resize says the Krea2 layout is not recognized | Check that the file uses one of the supported Krea2 namespaces and paired 2D A/B factors. SVD Resize does not accept arbitrary non-Krea2 LoRAs. |
| Structural Stripper skips a file | The current stripper requires the `diffusion_model.txtfusion.` Krea2 signature. Transformer-only and other layouts may not match this requirement. |
| `Dimension mismatch ...` | The inputs may use different base models or architectures, or their corresponding layers may have incompatible dimensions. |
| `fp16 overflow at ...` | Try `bf16` or `fp32` as the merger output dtype. |
| `Output exists ...` | Choose a different output name. LoRA Tools never overwrites an existing output; the merger requires `--overwrite` or its GUI checkbox. |

## Building a standalone Windows executable

See [BUILD_EXE.md](BUILD_EXE.md) for the PyInstaller one-file Windows build instructions, environment requirements, output location, and smoke-test checklist.

The executable bundles the application and its dependencies. It does not include LoRA models, checkpoints, or user data. A successful PyInstaller build is not by itself an integration test: launch the EXE and test it with small LoRAs on the target computer.
