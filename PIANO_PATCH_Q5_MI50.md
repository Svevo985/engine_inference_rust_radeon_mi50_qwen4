# MASTER PLAN v6.0 — Piano Ragionato di Patch per `mi50-qwen4-rs` (`Qwen4-35B-A3B-Embedl-Q5` + Multi-Agente su AMD MI50 32GB)

**Ultimo Aggiornamento**: 13 Dicembre 2026  
**Server / Repository**: `vik985@100.116.194.111` — `/home/vik985/Documenti/mi50-qwen4-rs`  
**Hardware Target**: AMD Radeon Instinct MI50 **32 GB HBM2** (`gfx906` / Vega 20, **60 CU**, Wave64, 64 KB LDS/CU, banda HBM2 misurata **`832.49 GB/s`**, istruzione hardware `v_dot4_i32_i8` / `__builtin_amdgcn_sdot4`)  
**Modello Target**: `Qwen4-35B-A3B-Embedl-Q5` (`qwen4-embedl-q5.mi50q` in formato planarizzato `Q5SoA` + Vision `mmproj-BF16.gguf` + `20.5 GiB` PLE N-gram `mmap` CPU, contesto fino a **`262.144` token**)

> [!IMPORTANT]
> **Obiettivo Handoff per Chi Esegue le Patch**  
> Massimizzare su singola MI50 32GB **senza dipendere da MTP** (che resta opzionale solo in coda se dimostra un guadagno netto reale):
> 1. **Decode Single-Stream (`Batch = 1` Q5SoA)**: da **`111.5 – 117.0 tok/s`** attuali a **`145 – 168 tok/s`** (`ctx < 2K`) e **`125 – 145 tok/s`** sostenuti a **`200K – 256K` token**.
> 2. **Multi-Agente Parallelo (`--parallel 4`, Continuous Batching `B = 2..4`)**: da **`92.35 agg tok/s`** seriali (`T05`) / **`204.37 agg tok/s`** del nuovo engine `B=4` già compilato a **`270 – 330+ agg tok/s`** (`~70–82 tok/s` contemporanei per ciascuno dei 4 agenti) con clonazione prefisso in VRAM in **`2.1 ms`**.
> 3. **Prefill Batch Q5SoA**: da **`993.0 tok/s`** (`4096 tok`) a **`1.850 – 2.250+ tok/s`** (TTFT dimezzato).
> 4. **Flessibilità Contesto `256K` in `32 GB` con Vision attiva**: superare la divisione statica `262144 / 4 = 65536 tok/slot` tramite **Paged KV Pool** (così 1 singolo agente può usare `240K+` token oppure 4 agenti condividono dinamicamente l'intero pool).

---

## 1. Fotografia Esatta dello Stato Attuale sul Server (`100.116.194.111`)

### 1.1 Storico Benchmark Certificati su `Qwen4-35B-A3B-Embedl-Q5` (`bench/results/*.q5.json` & `:8085` Live)

| Run ID | Modifica Principale | Prefill `150` (`tok/s`) | Prefill `4096` (`tok/s`) | Decode `B=1` (`tok/s`) | Server `np=1` (`tok/s`) | Server `http_np3/4` (`agg tok/s`) | Note Tecniche Chiave |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T00-BASELINE`** | Baseline Q5 seriale (`np=1`) | `736.4` | `850.3` | `111.83` | `94.18` | `87.62` | `next_tok_4096 = 4368`, `match_150 = true` |
| **`T01-Q5-GEMV-SWIZZLE-MLP`** | `k64_mr2` + `k256_swz` + `hc_silu_q5_64` + `hc_lds_v2` | `738.8` | `851.7` | `116.99` | `99.40` | `90.41` | Best `v1` decode (`med = 8.404 ms`) |
| **`T02` / `T02B` / `T02C`** | MoE `_v2` + split GDN 128-WG | `738.9` | `854.5` | `105.4` $\rightarrow$ `112.1` | `95.42` | `88.24` | MoE `_v2` e split GDN degradano `B=1` |
| **`T03-GPU-SAMPLER-PLE`** | Revert split GDN + GPU Penalty/Filter Sampler | `736.3` | `852.7` | `112.13` | `100.33` | `91.83` | Eliminato D2H sincrono dei logits |
| **`T04-PREFILL-Q5-LDS`** | Prefill GEMM pre-unpack Q5 $\rightarrow$ INT8x4 in LDS | `859.4` | `966.5` | `110.27` | `96.83` | `91.97` | `+13.7%` prefill 4K |
| **`T05-PREFILL-MOE-QSA`** | SharedExp 2D LDS + `qsa_k_pool_complete` parallelo | `880.3` | `993.0` | `111.52` | `99.59` | `92.35` | Server seriale (`parallel = 1`, `mean_ttft_s = 1.275 s`) |
| **`T06A-CONTINUOUS-BATCH-P4`** | Continuous Batching `--parallel 4` + zero-spill `smallb` + `clone_d2d` | `~880` | `991.8` | `112.50` | `99.99` | `142.44` (`mean_ttft=0.333 s`) | `--multi-slot-test`: `186.19 agg tok/s`, `clone = 2.107 ms` |
| **`T06B-P2P3-HC60-DUALQSA-MR4`** | Test `k64_mr4` + split 2-stage `hc_norm` | — | `993.x` | `regredito` | — | `139.x` | `mr4` (+1.06 ms) e `hc_norm` 2-stage (+0.12 ms) scartati |
| **`T06C-P3P4P5-DUALQSA-FUSEDROUTER`** | Dual-Graph QSA + Fused Router + `smallb` XOR-swizzle & 0-LDS | `—` | `352.0` (spill) | `114.18` (`med=8.443`) | **`105.43`** | `132.88` | `--multi-slot-test`: `194.98 agg tok/s` (`0/130`), spill `205` in `_staged` `prefill_tiled` individuato |
| **`T06D-HC-NOTAIL-PREFILL-FIXED-PLEBATCH`** | Prefill `0-spill` + GDN 16-subchunk LDS + `lookup_batch_f32` (`hc_5row` con spill 4) | `895.1` | `984.0` | `111.90` | `102.39` | `142.14` | `gdn_state` 4K `503 -> 470 ms`; `--multi-slot-test`: `196.13 agg tok/s` |
| **`T06E-HC-T06C-MOE-K13-16`** | Revert HC veloce `T06C` (`0 spill`) + QSA split + MoE Prefill `K=13/16` + GDN 16-LDS + PLE batch | `891.8` | **`1004.4`** | `117.05` (`med=8.511`) | `104.04` | `142.73` (`--multi-slot`: `195.36`) | `ZERO_SPILL_OK`, `200K = 104.57 tok/s` (`VmSwap=0 kB`) |
| **`T07E-DECODE-PREFETCH-QSA1STEP`** | QSA 1-step dense + `_nxt` prefetch HC/MoE | `894.5` | `1004.1` | `119.07` | `106.17` | `142.80` (`--multi-slot`: `195.30`) | `ZERO_SPILL_OK` |
| **`T08-TOKVRAM-HC60-GDNFUSED`** | `token_embd` Q8 VRAM + `graph_layer0`//PLE + zero-atomic `p256` HC + fused `gdn_conv_and_state_step_q8` | — | `1005.5` | **`122.75`** (`--profile`)<br>`121.05` (suite) | `107.57` | `143.01` | `200K = 106–109 tok/s`, `VRAM=29.08 GiB`, `VmSwap=0 kB` |
| **`T09-MULTI-B4-HC60-1STEP-CHUNKED`** | `B<=4` QSA `1step_mb`, fused GDN `_mb`, `p256` HC `_mb`, `mr4_smallb` LDS+`_nxt`, chunked prefill `256` | `884.9` | `1004.2` | **`122.25`** | `107.46` | `154.11` (`TTFT=0.415 s`) | `--multi-slot-test`: **`209.33 agg`** (`<2K`), `191.23 agg` (`>=2K`), `clone=2.119 ms` |
| **`T10-PREFILL-GQA8-MOE2D`** | `PREFILL_MAX_CHUNK=1024`, GQA-8 `tile4`, MoE `zero_atomic`, `v3` `int4`, `q5_tiled64x64`, `gdn_v2` | **`1021.0`** | **`1351.4`** | `121.97` | `107.54` | `156.37` (`TTFT=0.344 s`) | `prefill_4096`: `+58.9%` vs `T00` (`next_tok=4368`), `ZERO_SPILL_OK` |
| **`T11-PAGED-KV-256K-COW` (ATTUALE)** | **Paged KV Pool `256K` (`256` tok/pg) + CoW clone + LRU idle eviction + `256`-slice `b_idx_scores` (`64 MiB`)** | **`1024.1`** (`1043.6` standalone) | **`1345.5`** (`1350.2` standalone) | `120.86` (`122.30` standalone) | **`107.98`** | **`156.80`** (`TTFT=0.357 s`, `1.790x` vs `T00`) | `--multi-slot`: **`206.82 agg`** (`0/130` slot 0) / **`198.33 agg`** (`0/32` `>=2K`), `clone=1.734 ms`, `VRAM=27.03 GiB` |
| **Live `:8085` (`T11` + Vision `mmproj-BF16`)** | Produzione `--parallel 4 --max-ctx 262144` (`slot_max_ctx=262144`) + `test_qwen4_rust.sh api/multi` + **>65K test** | — | **`1228.0` @ `168K`** | **`118.20`** (HTTP `api`, `TTFT=119.2 ms`) | `118.20` | **`183.78` (4 stream SSE, `Mean TTFT=593.7 ms`)** | **168,045-token single-slot NIAH PASS (`VEGA906_PAGED_256K`)**, VRAM post-Vision `31.07 / 31.98 GiB` (`0.91 GiB` free), `VmSwap=0 kB` |

> [!NOTE]
> **Stato Completamento Roadmap (`T11` — 13 Dicembre 2026)**:
> - Tutte le patch **T08 (`B=1`) -> T09 (`B=4` + Chunked Prefill) -> T10 (Prefill 4K) -> T11 (Paged KV Pool 256K CoW + Dynamic Slots)** sono implementate, verificate con **`ZERO_SPILL_OK`** e attive in produzione su `:8085`.

### 1.2 Cosa è GIÀ Compilato nel Working Tree Remoto vs Cosa è in `bench/_staged_t06/`

1. **Già attivo e compilato nel working tree remoto (`target_vik/release/qwen4-bench` e `qwen4-server`)**:
   - **`crates/mi50-hal/src/lib.rs`**: `DeviceBuffer::copy_dev_offset_d2d_async` (`hipMemcpyAsync` D2D su stream GPU).
   - **`crates/qwen4-core/src/prefill.rs`**: `clone_slot_prefix_d2d_impl` (clona SSM + PLE ring + QSA KV + QSA Indexer Pool da uno slot sorgente a `N` slot in VRAM: misurato **`2.102 ms`** per clonare 512 token su 3 slot, contro `~540 ms` di `3x` restore da RAM PCIe in `T05`!).
   - **`crates/qwen4-core/src/engine.rs` + `crates/mi50-hal/kernels/multi_decode.hip`**:
     - `Qwen4Engine::load_with_slots(..., n_slots)`, `forward_decode_batch` catturato in `mb_graphs[B]` (`hipGraphExec_t`), 22 kernel `_mb` / `_smallb` inclusi i 7 kernel QSA Sparse Indexer multi-slot Graph-safe.
     - **Attenzione**: nell'ultima build remota `multi_decode.hip:1185` (`moe_gate_up_swiglu_q5_smallb`) ha `__launch_bounds__(256, 4)` che forza `64` VGPR causando **`VGPRs Spill: 1, ScratchSize: 8`** e abbassando `B=4` da **`204.37 agg tok/s`** a `183.64 agg tok/s`. Il fix `__launch_bounds__(256, 3)` è già pronto in `bench/_staged_t06/multi_decode.hip`.
   - **`crates/qwen4-server/src/{main.rs, cache.rs, sampler.rs}`**:
     - Flag `--parallel` / `-np` (default `4`), `PrefixCacheManager::with_slots`, `sample_engine_token_at`, writer thread SSE asincroni per connessione (zero syscall socket sul thread GPU) e scheduler `run_gpu_scheduler` (finestra micro-coalescing `2.0 ms`, LCP shared-prefix `clone_slot_prefix_d2d`, switch automatico `M=1` `forward_token_slot` / `M>=2` `forward_decode_batch`). Compila senza errori (`BUILD_F1_F2_OK`), ma **non è ancora stato lanciato su `run_q5_suite.py --parallel 4` né avviato come demone `:8085`** (attualmente nessun processo `qwen4-server` gira sulla MI50).

2. **File già preparati e parcheggiati in `/home/vik985/Documenti/mi50-qwen4-rs/bench/_staged_t06/`** (pronti da integrare nelle Patch P1, P3 e P5):
   - `bench/_staged_t06/multi_decode.hip`: contiene il fix `__launch_bounds__(256, 3)` zero-spill su `moe_gate_up_swiglu_q5_smallb` + `q5_soa_gemv_k64_mr4_smallb` con `lane_id` lineare (`0/130` diff su `slot 0`).
   - `bench/_staged_t06/moe_hc.hip`: contiene il nuovo kernel `q5_soa_gemv_k64_mr4` (`16` righe/WG, 4 righe/wave, `x` caricato 1 sola volta in 10 VGPR).
   - `bench/_staged_t06/prefill_tiled.hip`: contiene `moe_gate_up_swiglu_q5_batch` e `moe_down_accum_q5_batch` riscritti con **2D GEMM Tile `32x16` Zero-DPP** (`__shared__ union { small; tile; }`, `__launch_bounds__(256, 2)`).
   - `bench/_staged_t06/engine.rs`: cabla `fn_q5_k64_mr4` e `fn_q5_soa_hc_lds_v2` (**Nota**: in questo file staged erano stati abilitati anche `fn_moe_gu_q5_all_v2` e `fn_moe_down_hc_q5_v2` — **NON abilitarli**, mantenere `fn_moe_gu_q5_all` e `fn_moe_down_hc_q5` come spiegato in Patch P3/P4!).

---

## 2. Roofline Fisica `gfx906` e Diagnosi Microsecondo dei Colli di Bottiglia

### 2.1 Roofline HBM2 Reale di `Qwen4-35B-A3B-Embedl-Q5` (`0.75 Byte/peso`)

Ogni blocco `Q5SoA` da 32 pesi occupa `16 B (qs) + 4 B (qh) + 4 B (dm half2) = 24 B` (**`0.75 B/peso`**). Per ogni token generato si leggono:

| Sottosistema (40 Layer) | Traffico HBM2 `B=1` | Tempo Ideale @ `832 GB/s` | Tempo Misurato `T05` (`--profile` / `GraphExec`) | Efficienza Attuale & Causa del Gap |
| :--- | :---: | :---: | :---: | :--- |
| **HyperConnections (`81x`: norm + down + up)** | `256.8 MB` | `0.31 ms` | **`2.401 ms`** (`~1.90 ms` in graph) | **13–16% (CRITICO #1)**: `hc_rms_norm_q8` usa **`grid(4)` su 60 CU** (56 CU ferme x 81 volte!) + 243 lanci/tok + `x_qs` senza LDS in `k256_swz` |
| **MoE Gate+Up Q5 (`40x`, 8 routed + 1 shared)** | `566.2 MB` | `0.68 ms` | **`1.811 ms`** (`~1.45 ms` in graph) | **38–47%**: `grid(16, 9) = 144 WG` su 60 CU $\implies$ 3ª ondata con sole 24 CU attive (60% CU vuote!) + `x_qs` riletto da L2 |
| **QSA Sparse Attention (`10x`)** | `14–52 MB` | `0.06 ms` | **`1.256 ms`** (`~0.95 ms` in graph) | **6% (CRITICO #2)**: lancia **sempre** i 4 kernel Sparse Indexer (`120 WG + 60 WG + 1024 thr`) anche quando `pos < 2048`! |
| **SSM `ssm_qkv` (`30x` `[12288x2048]`)** | `566.2 MB` | `0.68 ms` | **`1.122 ms`** (`~0.92 ms` in graph) | **61–74%**: migliorabile con `k64_mr4` (16 righe/WG, metà WG e metà letture `x_qs`) |
| **SSM `ssm_out` (`30x`) + QSA `out_proj` (`10x`)** | `251.6 MB` | `0.30 ms` | **`1.248 ms`** (`0.930 + 0.318`) | **24%**: in `T05` girava `hc_lds` v1 (`128 WG`); `hc_lds_v2` (`256 WG`, 6 wave/SIMD) era già più veloce in `T01` |
| **MoE Router FP16 + Top-8 (`40x`)** | `42.1 MB` | `0.05 ms` | **`0.905 ms`** (`~0.62 ms` in graph) | **8% (CRITICO #3)**: 80 lanci kernel separati (`router_gemv` + `top8_select`) per appena `1 MB/layer`! |
| **MoE Down Q5 + HC inject (`40x`)** | `283.1 MB` | `0.34 ms` | **`0.885 ms`** (`~0.70 ms` in graph) | **38–48%**: `128 WG` su 60 CU (`2.13` ondate $\implies$ 3ª ondata con sole **8 CU su 60 attive**!) |
| **GDN State Step (`30x`) + Conv1D (`30x`)** | `67.9 MB` | `0.08 ms` | **`0.825 ms`** (`0.518 + 0.307`) | `gdn_step` usa **`grid(32)` su 60 CU** (28 CU vuote!) e non è fuso con `gdn_conv` |
| **LM Head (`[248320 x 2048]` Q5)** | `381.4 MB` | `0.46 ms` | **`0.508 ms`** | **90% (ECCELLENTE)**: `k64_mr4` limerà altri `~0.04 ms` dimezzando i WG da 31.040 a 15.520 |
| **TOTALE `Batch = 1` Q5SoA** | **`~2.61 GB/tok`** | **`3.13 ms` (`319 t/s`)** | **`med = 8.91 ms` (`111.5 t/s`)** | **Con Patch P2–P4 $\implies$ `5.9 – 6.7 ms` (`149 – 169 tok/s` short, `130 – 145 tok/s` @ 200K)** |

**Perché `Batch = 4` Multi-Agente moltiplica il throughput**: a `B = 4`, tutti i pesi densi (`1.74 GB`: HC, SSM QKV/Out, QSA QKV/Out, Router, Shared Expert, LM Head) vengono letti **1 sola volta per 4 token** (`0.435 GB/tok`), e l'unione Top-8 MoE su 4 token attiva ~27 esperti unici anziché 32 (`~0.49 GB/tok`). Il traffico totale per 4 token scende a **`~3.85 GB/step` (`0.96 GB/token`)**, permettendo **`12.0 – 14.5 ms/step` = `275 – 330+ tok/s` aggregati**!

### 2.2 Breakdown Reale Prefill `4096` Token (`T05.prefill.log`: `4051.2 ms` = `993.0 tok/s`)

- `moe_gu`: **`1040.5 ms` (25.7%)** + `moe_down`: **`546.0 ms` (13.5%)** = **`1.586,5 ms` (39.2%)** $\rightarrow$ priorità assoluta 2D GEMM `32x16` Zero-DPP (`PATCH P5.1`).
- `gdn_proj`: **`659.3 ms` (16.3%)** + `hc_attn/ffn`: **`428.7 ms` (10.6%)** + `qsa_proj`: **`182.7 ms` (4.5%)** = **`1.270,7 ms` (31.4%)**.
- `qsa_attn`: **`504.1 ms` (12.4%)** $\rightarrow$ ogni WG legge `K, V` per 1 solo head/token invece di condividere `K, V` sui gruppi GQA 8:1 (`PATCH P5.2`).
- `gdn_state`: **`503.4 ms` (12.4%)** $\rightarrow$ loop sequenziale da 256 step con letture globali `q/k/v` (`PATCH P5.3`).
- `ple`: **`104.3 ms` (2.6%)** · `router`: **`82.3 ms` (2.0%)**.

---

## 3. Sequenza Operativa delle Patch (Ordine di Massimo ROI)

```mermaid
flowchart LR
    P1["PATCH P1: Fix 0-Spill B=4 + Suite Server np=4 (205+ agg t/s)"] --> P2["PATCH P2: HyperConnections 60-CU + LDS (+20 t/s B=1)"]
    P2 --> P3["PATCH P3: Dual-Graph QSA <2K + k64_mr4 + hc_lds_v2 (+15 t/s)"]
    P3 --> P4["PATCH P4: Fused Router + Anti-Tail 60-CU MoE & GDN (+15 t/s B=1, 280+ B=4)"]
    P4 --> P5["PATCH P5: Prefill 2D MoE + GQA Tile (1900-2250+ t/s)"]
    P5 --> P6["PATCH P6: Async PLE Overlap + Chunked Prefill Interleaving"]
    P6 --> P7["PATCH P7: Paged KV Pool 256K Dinamico / KV Q8_0"]
```

---

### PATCH P1 — Consolidamento Zero-Spill `B=4` e Attivazione Continuous Batching Server (`T06A`)
**Obiettivo**: Portare subito in produzione il Continuous Batching `--parallel 4` già scritto, eliminando l'unico spill rimasto in `multi_decode.hip` e validando `run_q5_suite.py --parallel 4`.  
**File**: `crates/mi50-hal/kernels/multi_decode.hip`, `~/Scrivania/Ai/run_qwen4_rust_8085.sh`, `~/Scrivania/Ai/test_qwen4_rust.sh`.

1. **Eliminazione VGPR Spill in `multi_decode.hip:1185`**:
   - Copiare `bench/_staged_t06/multi_decode.hip` in `crates/mi50-hal/kernels/multi_decode.hip` (cambia `moe_gate_up_swiglu_q5_smallb` da `__launch_bounds__(256, 4)` a `__launch_bounds__(256, 3)` $\implies$ `ScratchSize: 0`, `VGPRs Spill: 0`).
2. **Verifica Build & Invarianza Multi-Slot**:
   - Compilare `qwen4-bench` e `qwen4-server` con `--target-dir target_vik` verificando nel build log **zero** occorrenze di `ScratchSize [bytes/lane]: [1-9]` o `VGPRs Spill: [1-9]`.
   - Eseguire `./target_vik/release/qwen4-bench --gguf ... --mi50q qwen4-embedl-q5.mi50q --multi-slot-test`: deve confermare `clone_ms <= 2.5 ms`, `slot 0 diffs = 0/130`, `perm_all_match = true`, `match_ge2048 = true`, `agg_tok_s >= 204 tok/s`.
3. **Validazione Suite `run_q5_suite.py` con `--parallel 4`**:
   - Lanciare `python3 bench/run_q5_suite.py --id T06A-CONTINUOUS-BATCH-P4 --desc "Continuous Batching B=4 GraphExec + D2D Prefix Clone" --parallel 4 --no-telegram`.
   - **Nota diagnostica su `np3_exact_match`**: `run_q5_suite.py` confronta le 3 risposte HTTP concorrenti con `T00-BASELINE.np3_ref.json` (generato in `B=1`). Con `B>=2` (`forward_decode_batch`), differenze di `1e-6` FP32 nell'ordine di somma possono causare un tie-break greedy attorno al token 53–105 pur essendo il calcolo matematicamente sano (`perm_all_match = 0/130`). Se si vuole anche `0/130` bit-exact tra `B=4` e `B=1` su tutti gli slot, verificare che `q5_soa_gemv_sdot4_hc_smallb` e `hc_rms_norm_q8_mb` usino lo stesso identico albero di riduzione DPP di `B=1` (senza XOR swizzle dipendente da `row`).
4. **Aggiornamento Script `~/Scrivania/Ai/`**:
   - In `run_qwen4_rust_8085.sh`: passare `--parallel "${PARALLEL:-4}" --ram-cache-mb "${RAM_CACHE_MB:-8192}"` al binario `target_vik/release/qwen4-server`.
   - In `test_qwen4_rust.sh`: aggiornare i path di default al modello `Embedl-Q5` e aggiungere la modalità `./test_qwen4_rust.sh multi` (4 richieste SSE parallele con system prompt condiviso da ~1500 token che misura TTFT, `clone_slot_prefix_d2d` e `agg_decode_tok_s`).

---

### PATCH P2 — Accelerazione HyperConnections su 60 CU (`hc_mix+comb`: `2.401 ms` $\rightarrow$ `~0.95 ms`)
**Motivazione**: È il singolo componente più costoso dell'intero decode `B=1` (`27%` del tempo totale!), perché `hc_rms_norm_q8` lancia **`grid(4, 1, 1)`** lasciando **56 CU su 60 completamente ferme per 81 volte a ogni token**, seguito da `q5_soa_gemv_k256_swz` senza LDS.  
**File**: `crates/mi50-hal/kernels/moe_hc.hip`, `crates/mi50-hal/kernels/multi_decode.hip`, `crates/qwen4-core/src/engine.rs`.

1. **Sostituire `hc_rms_norm_q8` (`grid(4)`) con Riduzione su Tutte le 60 CU (`-0.65 ms/tok`)**:
   - **Opzione A (Zero kernel extra — Fusione somma quadrati nei produttori di `res_hc`)**:
     - `res_hc [4, 2048]` viene modificato **solo** da 4 punti: `embed_init_hc`, `ssm_out` (`q5_soa_gemv_sdot4_hc_lds_v2`), `qsa_out` (`q5_soa_gemv_sdot4_hc_lds_v2`) e `moe_down_hc` (`moe_down_sdot4_hc_q5`).
     - Nell'epilogo di questi kernel (dove i 4 valori aggiornati `v_c = res_hc[c*2048 + r]` sono **già nei registri!**), ridurre `v_c * v_c` per ciascuno dei 4 stream `c=0..3` in LDS e fare **4 soli `atomicAdd(&d_hc_sumsq[c], wg_sq_c)`** per workgroup!
     - A quel punto `hc_rms_norm_q8` non deve più fare la scansione globale da 2048 elementi su 1 solo WG per stream: diventa **`hc_apply_norm_q8_64` con `grid(64, 1, 1), block(128)`** (16 WG per ciascuno dei 4 stream = **64 WG sulle 60 CU**!), legge `d_hc_sumsq[c]`, azzera `d_hc_sumsq[c]` per lo step successivo, scrive `xn` e quantizza `xn_qs/xn_ds` in 1 solo ciclo!
   - **Opzione B (Drop-in 2-stage o `grid(16, 4)` senza toccare i produttori)**:
     - `grid(16, 4, 1)` accumula `d_hc_sumsq[4]` (64 WG sulle 60 CU in `~3 µs`), e il kernel successivo `q5_soa_gemv_k256` applica `rsqrtf` al volo mentre carica `x` in LDS!
2. **LDS Staging + 2 Righe/Wave in `q5_soa_gemv_k256_lds_mr2` (`-0.45 ms/tok`)**:
   - `down_inject` ha dimensione `[260 x 8192]` (`K = 8192 = 256` blocchi Q8 = `8 KB qs + 1 KB ds = 9 KB`).
   - `9 KB` entrano comodamente in LDS mantenendo **`Occupancy >= 6` wave/SIMD (`36 KB` per 4 WG/CU)**!
   - Con `grid(33, 1, 1), block(256)` (8 righe/WG = 2 righe/wave, 4 iterazioni da 64 blocchi in LDS): ogni WG carica i `9 KB` di `xn_qs/xn_ds` **1 sola volta** in LDS per 8 righe invece di 8 letture L2 separate.
3. **Porting su `multi_decode.hip` (`B=2..4`)**:
   - Portare `hc_rms_norm_q8_mb` da `grid(4, B, 1)` (solo 16 WG a `B=4`) a `grid(16, B, 1)` + normalizzazione/quantizzazione distribuita su tutte le 60 CU.
- **Gate P2**: `hc_mix+comb` in `--profile` scende da `2.401 ms` a **`<= 1.15 ms`**; `B=1` sale da `~117 tok/s` a **`~132+ tok/s`** con `match_150 = true`.

---

### PATCH P3 — Dual-Graph QSA (`< 2048` Fast-Path) + `q5_soa_gemv_k64_mr4` + Ripristino `hc_lds_v2`
**Motivazione**: Risolve l'anomalia di `qsa_attn (10)` che oggi costa **`1.256 ms`** anche su contesti brevi (`< 2048` token) lanciando inutilmente 40 kernel di scoring/filtering Sparse Indexer per token, e attiva le ottimizzazioni GEMV Q5 già pronte in `bench/_staged_t06/`.  
**File**: `crates/mi50-hal/kernels/moe_hc.hip`, `crates/mi50-hal/kernels/seq_hybrid.hip`, `crates/mi50-hal/kernels/multi_decode.hip`, `crates/qwen4-core/src/engine.rs`.

1. **Integrare `q5_soa_gemv_k64_mr4` e `q5_soa_gemv_sdot4_hc_lds_v2`**:
   - Copiare `q5_soa_gemv_k64_mr4` da `bench/_staged_t06/moe_hc.hip` e registrarlo in `engine.rs` (`gemv_tb`: usare `fn_q5_k64_mr4` con `grid((rows+15)/16, 1, 1), block(256)` per `w.dtype == 5 && k == 2048 && rows >= 2048` $\implies$ accelera `lm_head [248320]`, `ssm_qkv [12288]`, `qsa_qkv [9216]`).
   - In `encode_forward_graph_slot`, riattivare **`fn_q5_soa_hc_lds_v2`** con **`grid(256, 1, 1), block(256, 1, 1)`** su `ssm.ssm_out` (`30x`) e `qsa.out_proj` (`10x`).
   - ⚠️ **DIVIETO ESPLICITO**: **NON** attivare `fn_moe_gu_q5_all_v2` né `fn_moe_down_hc_q5_v2` presenti in `moe_hc.hip`! I benchmark `T02B/T02C` hanno dimostrato che `_v2` MoE perde `5–6 tok/s` rispetto a `_v1` perché lo swizzle XOR non allineato su `b` rompe la coalescenza delle letture scalari `uint32 qh` / `half2 dm` e `block(128)` raddoppia i caricamenti LDS di `mid_qs`.
2. **Doppio `GraphExec` (`dense < 2048` vs `sparse >= 2048`) per `B=1` e `mb_graphs`**:
   - Catturare **due** grafi HIP per slot (`graph_dense` e `graph_sparse`; costo memoria trascurabile, zero duplicazione pesi):
     - Quando `rope_pos < 2048` (o `max_pos < 2048` nel batch `B=4`): lanciare **`graph_dense`**, che nei 10 layer QSA esegue **solo** `idx_k_proj` + un kernel leggero `qsa_idx_k_ring_pool_only_g` (`1 WG`, aggiorna `k_ring` e `pool_qs/pool_d` così al superamento del token 2048 la cache dell'indexer è già 100% popolata!) e **salta completamente** `idx_q_proj`, `qsa_idx_score_g (120 WG)`, `qsa_idx_filter_g (60 WG)`, `qsa_idx_top_g (1024 thr)` (**-50 lanci kernel/token**!), invocando `qsa_flash_decode_dense_g` direttamente su `0..=kv_pos`.
     - Quando `rope_pos >= 2048`: lanciare **`graph_sparse`** (Top-2048 attivo). Inoltre in `graph_sparse`, fondere `qsa_idx_filter_g + qsa_idx_top_g` per ridurre la latenza indexer a `200K` contesto da `~0.9 ms` a `~0.35 ms`.
- **Gate P3**: `qsa_attn (10)` scende da `1.256 ms` a **`~0.30 ms`** (`< 2K`) e **`~0.65 ms`** (`@ 200K`); `B=1` raggiunge **`142 – 152 tok/s`** (`< 2K`) e **`125 – 135 tok/s`** (`@ 200K`).

---

### PATCH P4 — Fusione Router MoE, Eliminazione Tail-Effect 60-CU su MoE & GDN (`B=1` $\rightarrow$ `155–168 tok/s`, `B=4` $\rightarrow$ `275–320+ agg tok/s`)
**Motivazione**: Elimina gli ultimi tre sprechi strutturali sulle **60 CU** di Vega 20 (`router` 80 lanci, `moe_gu` 144 WG = tail di 24 CU, `moe_down` 128 WG = tail di 8 CU, `gdn_step` 32 WG = 28 CU vuote).  
**File**: `crates/mi50-hal/kernels/moe_hc.hip`, `crates/mi50-hal/kernels/seq_hybrid.hip`, `crates/mi50-hal/kernels/multi_decode.hip`, `crates/qwen4-core/src/engine.rs`.

1. **Kernel Unico `moe_router_gemv_top8_fused_f16` (`-40` kernel/tok, `-0.55 ms`)**:
   - In `grid(32, 1, 1), block(256, 1, 1)`: ogni WG calcola 8 o 9 righe di `[257 x 2048]` FP16 (con `x_f32` convertito in `half2` in LDS `4 KB`), scrive i propri logit in `d_router_logits`, esegue `__threadfence()` e incrementa `unsigned int done = atomicAdd(&d_router_wg_cnt, 1)`.
   - Solo l'ultimo WG (`done == 31`) azzera `d_router_wg_cnt = 0` ed esegue nella `wave 0` la selezione `top8_select_w64` scrivendo `d_exp_ids[8]` e `d_exp_w[9]`! Sicuro al 100% dentro `hipGraphExec_t` (poiché `d_router_wg_cnt` viene riportato a `0` dallo stesso ultimo WG a ogni layer).
   - In **`multi_decode.hip` (`B=2..4`)**: fondere allo stesso modo `moe_router_top8_select_w64_mb` + `moe_build_unique_smallb` in un singolo lancio `1 WG x 256 thread` (**-40 lanci/step**).
2. **Eliminare il Wave Quantization Tail-Effect su `moe_gate_up` e `moe_down` (`60 CU`)**:
   - Su MI50 ci sono **60 CU**:
     - `moe_gate_up_swiglu_q5_all` oggi usa `grid(16, 9) = 144 WG` (`60 + 60 + 24` $\implies$ ultima ondata al 40%!). Passando a **`grid(32, 9, 1), block(128, 1, 1)`** (2 wave/WG = 16 righe/WG + `x_qs/x_ds` precaricati in `2.25 KB` LDS con `lane_id` lineare **coalescente senza XOR swizzle**): `32 * 9 = 288 WG` = `4.8` ondate su 60 CU (**96% efficienza CU** anziché 80%!).
     - `moe_down_sdot4_hc_q5` oggi usa `grid(128, 1, 1), block(256)` (`60 + 60 + 8` $\implies$ ultima ondata con **52 CU ferme**!). Passando a **`grid(64, 1, 1), block(256)`** con 32 righe/WG (8 righe/wave, 2 iterazioni da 4 sub-righe `row16_sum_dpp` riusando `s_mqs` già in LDS `4.6 KB` **dimezzando i reload LDS da 128x a 64x**; `64` WG con occupancy 4–6 girano in overlap continuo senza coda vuota, oppure **`grid(60, 1, 1)` persistent-stride** su 2048 righe = multiplo esatto di 60 CU!).
3. **Raddoppio CU su `gdn_state_step_q8` senza Split a 2 Kernel (`32 WG` $\rightarrow$ `64 WG`)**:
   - In `T02`, dividere `gdn_step` in 2 kernel aveva aggiunto 30 barriere peggiorando il tempo. La soluzione corretta **in 1 solo kernel** è `grid(32, 2, 1), block(256, 1, 1)`: i 2 WG della stessa head (`half_id = blockIdx.y` sulle righe `0..63` e `64..127` della matrice di stato `M[128][128]`) aggiornano in modo completamente indipendente la propria metà di output `o[0..63]` e `o[64..127]`, scrivono la somma parziale dei quadrati `sq_half` in `d_gdn_sq[32 * 2]`, e l'ultimo dei 2 WG (`atomicXor(&d_gdn_flag[head], 1) == 1` con `__threadfence()`) normalizza e quantizza in Q8 tutte le 128 uscite della head! Usa **64 WG su 60 CU in 1 solo kernel** (`0.518 ms` $\rightarrow$ `~0.26 ms`).
- **Gate P4**: `B=1` `>= 155 tok/s` (`< 2K`), `B=4` `--multi-slot-test` **`>= 275 – 310+ agg tok/s`** con `0` spill.

---

### PATCH P5 — Accelerazione Prefill 2x (`993 tok/s` $\rightarrow$ `1.850 – 2.250+ tok/s`)
**File**: `crates/mi50-hal/kernels/prefill_tiled.hip`, `crates/qwen4-core/src/prefill.rs`.

1. **P5.1 — Integrare MoE 2D GEMM `32x16` Zero-DPP (GIÀ PRONTO in `bench/_staged_t06/prefill_tiled.hip`)**:
   - Copiare `bench/_staged_t06/prefill_tiled.hip` in `crates/mi50-hal/kernels/prefill_tiled.hip`, verificare `ScratchSize: 0` e `VGPRs Spill: 0` su `moe_gate_up_swiglu_q5_batch` e `moe_down_accum_q5_batch`.
   - Quando un esperto riceve `cnt > 4` token (su chunk `B=256`, la media è `256 * 8 / 256 = 8` token/esperto, con picchi di `20–60` sugli esperti frequenti!), spacchetta i pesi Q5 in INT8x4 in LDS **1 sola volta per tile da 16 token** ed esegue `sdot4` diretto senza riduzioni DPP Wave64. Taglia `moe_gu + moe_down` da `1.586 ms` a **`~680 ms`** (`4096` tok).
2. **P5.2 — QSA Prefill GQA-Grouped 2D Flash Tile (`qsa_attn`: `504.1 ms` $\rightarrow$ `~150 ms`)**:
   - Nei 10 layer QSA (`GQA 16:2`, `head_dim = 256`), **8 query head condividono esattamente lo stesso KV head**!
   - Oggi `qsa_flash_prefill_split_batch` lancia WG separati per ogni `(query_tok, query_head)`, rileggendo la stessa KV cache FP16 **8 volte per ogni singolo token**!
   - Nuovo kernel **`qsa_flash_prefill_gqa8_tile_batch`**:
     - `blockIdx.x = kv_head (0..1)`, `blockIdx.y = q_tok_tile (4 token query)` $\implies$ `8 head * 4 token = 32` vettori query caricati in registri/LDS per WG!
     - Scorre i blocchi `K, V` in tile da `16` chiavi in LDS (`16 * 256 * 2B = 8 KB` K + `8 KB` V = `16 KB` LDS): ogni chiave/valore caricata da HBM2 serve contemporaneamente **32 query** (**riduzione 32x del traffico HBM2 sulla KV cache!**).
     - Inoltre, per `start_pos + B <= 2048`, salta interamente lo scoring Sparse Indexer batch usando maschera causale diretta.
3. **P5.3 — GDN State Prefill Temporal Sub-Chunking (`gdn_state`: `503.4 ms` $\rightarrow$ `~210 ms`)**:
   - In `gdn_state_prefill_chunk`, invece di leggere `q, k, v, beta, gate` dalla memoria globale a ogni singolo step `t = 0..255`, precaricare cooperativa in LDS `16` step temporali alla volta (`16 * (128+128+128+2) * 2B ~ 12.3 KB` LDS) e aggiornare `M_reg` in loop strettamente da LDS.
- **Gate P5**: `qwen4-bench --prefill-test` mantiene `B=1_next == batch_next (271)` (`match = true`), `next_tok_4096 == 4368`, e `prefill_4096_tok_s` raggiunge **`1.850 – 2.250+ tok/s`**.

---

### PATCH P6 — Overlap CPU/GPU `PLE mmap` + Chunked Prefill Interleaving nello Scheduler Multi-Agente
**Motivazione**: Chiude il divario tra velocità bare-metal (`qwen4-bench`) e throughput HTTP/SSE reale (`qwen4-server :8085`), eliminando i micro-blocchi quando un nuovo agente invia un prompt lungo mentre altri agenti stanno generando.  
**File**: `crates/qwen4-format/src/ple.rs`, `crates/qwen4-core/src/engine.rs`, `crates/qwen4-server/src/main.rs`.

1. **Prefetch & Lookup Parallelo PLE N-gram (`20.5 GiB mmap`)**:
   - A `B = 4`, ogni step richiede `4 slot * 3 N-gram = 12` letture random su `20.5 GiB`. Se fatte serialmente dopo `stream.synchronize()`, i minor/major fault aggiungono `0.4–1.5 ms` di GPU ferma.
   - Eseguire i 4 `lookup_f32_into` su un piccolo worker pool fisso pre-spawnato (4 thread pinned con `libc::madvise(..., MADV_WILLNEED)` sugli offset calcolati non appena `sample_out` arriva in pinned RAM, in parallelo al filtro/sampling dei candidati e all'invio sul canale SSE).
2. **Chunked Prefill Interleaving (`PREFILL_SLICE = 256` token)**:
   - In `run_gpu_scheduler` (`crates/qwen4-server/src/main.rs`), se `active_decode_jobs.len() > 0` e un nuovo job ha `remaining_prefill_tokens > 256`:
     - Eseguire `engine.prefill_segments_slot(slot_id, &slice_256)` per **soli `256` token** (`~115 ms` dopo Patch P5), poi eseguire subito **`4` step di `forward_decode_batch`** per gli slot già in generazione, ripetendo finché il nuovo slot finisce il prefill ed entra anch'esso nel batch `forward_decode_batch`!
     - Risultato: **zero freeze SSE** sugli agenti attivi (inter-token latency massima `< 130 ms` anche durante l'ingresso di prompt da `32K+` token!).

---

### PATCH P7 — Gestione Dinamica Contesto `256K` Multi-Agente in `32 GB` (`Paged KV Pool` + Opzione `KV Q8_0`)
**Motivazione Architetturale Critica**:
- Con `max_ctx = 262.144` (`256K`), i 10 layer QSA occupano `5.12 GiB` di KV cache FP16 (`VRAM totale = 29.56 / 31.98 GiB`, restano `2.42 GiB` liberi; con Vision `mmproj-BF16.gguf` da `~1.2 GiB` restano `~1.2 GiB` liberi, `VmSwap = 0 kB`).
- Attualmente `load_with_slots` partiziona staticamente i `262.144` token in `slot_max_ctx = 262.144 / 4 = 65.536` token fissi per slot: questo impedirebbe a un singolo agente di usare `200.000` token quando il server è avviato con `--parallel 4`!

**Intervento (`crates/qwen4-core/src/engine.rs`, `prefill.rs`, `seq_hybrid.hip`, `multi_decode.hip`)**:
1. **Paged KV Block Table (Pagine da `256` token condivise fra tutti i 4 slot)**:
   - I 30 layer SSM occupano solo **`30 MiB` fissi per slot** (`120 MiB` totali per 4 slot, indipendenti dal contesto!).
   - Allocare la KV cache e il pool `qsa_idx_pool` dei 10 layer QSA come un **unico pool globale di `1.024` pagine da `256` token (`262.144` token totali)**, aggiungendo una minuscola tabella in VRAM `d_slot_page_table: [n_slots, 1024] int32` (`16 KB`!).
   - Nei kernel QSA (`rope_store`, `idx_prep`, `idx_score`, `flash_decode_split`), tradurre `kv_pos` in `phys_pos = (page_table[slot * 1024 + (kv_pos >> 8)] << 8) | (kv_pos & 255)` (1 sola lettura L1 costante per blocco da 256 token!).
   - **Vantaggio enorme**:
     - **Copy-on-Write (`0.00 ms` Prefix Clone!)**: `clone_slot_prefix_d2d` tra agenti con lo stesso system prompt copia **solo i `30 MiB` SSM (`< 0.15 ms`)** e condivide in sola lettura le stesse pagine KV fisiche con refcount (`zero` copia KV cache e `zero` duplicazione VRAM del prefisso condiviso!).
     - **Elasticità totale**: 1 singolo agente può usare fino a **`245.000+` token**, oppure 4 agenti possono usare `65K` ciascuno (o `190K + 20K + 20K + 20K`) dentro i `32 GB` della MI50!
2. **(Opzionale) KV Cache `Q8_0` sui 10 Layer QSA**:
   - Quantizzare `K_cache` e `V_cache` da FP16 a `Q8_0` (`int8 + half scale per 32 dim`) riduce la KV cache `256K` da `5.12 GiB` a **`2.64 GiB`** (liberando altri **`2.48 GiB` di HBM2** oppure espandendo il pool condiviso a **`524.288` token (`512K`)** in 32 GB con `+25%` velocità su `qsa_flash_decode_split`!).

---

### PATCH P8 (OPZIONALE, SOLO IN CODA) — Valutazione Speculative Decoding `MTP K=1, M=2`
- Da valutare **solo dopo** aver completato e certificato `P1..P7`.
- Regola tassativa: grazie al batching `B=2..4` già presente in `multi_decode.hip`, `VerifyM2` su 1 singolo slot (`B=1` idle degli altri slot) può riusare i kernel `_smallb` con `B=2`! Attivarlo **esclusivamente** per richieste single-agent (`active_jobs == 1`) e **solo se** `t(VerifyM2) + t(MtpDraftGraph) < 1.25 * t(B=1)` con `Acc@1 >= 78%` e `0` drift ULP. Con `active_jobs >= 2` disabilitare automaticamente MTP a favore del Continuous Batching reale.

---

## 4. Regole Anti-Trappola `gfx906` e Comandi di Verifica per Chi Esegue

> [!WARNING]
> **Vincoli Hardware & Compilatore da Rispettare Tassativamente**
> 1. **Zero Scratch / Zero VGPR Spill**: dopo ogni `cargo build --release --target-dir target_vik`, controllare sempre il log di `clang-gfx906` (`-Rpass-analysis=kernel-resource-usage`). Qualsiasi kernel con `ScratchSize [bytes/lane] > 0` o `VGPRs Spill > 0` (es. array in registri indicizzati da variabile runtime `bi` non srotolata o `__launch_bounds__` troppo stretto) fa crollare il throughput del `30–45%`.
> 2. **Quoting SSH da Windows PowerShell**: non annidare mai doppi apici `"..."` o pipe regex complesse dentro `ssh vik985@100.116.194.111 '...'` (OpenSSH Windows rimuove i `"` prima di passarli a `bash`) e non usare mai `sed -i "s/\r\$//"` (corrompe l'ultimo carattere delle righe senza `\r`). Usare sempre `scp -o ServerAliveInterval=15 -o ServerAliveCountMax=4` dopo aver normalizzato LF localmente.
> 3. **6 Invarianti Numeriche Qwen4 / Vega 20**:
>    - `DPP gfx906`: mantenere `s_nop 1` prima e dopo `v_mov_b32_dpp`; `row8_sum_dpp` valido su `(lane & 7) == 7`, `row16_sum_dpp` su `(lane & 15) == 15`, `wave64_sum_dpp` broadcast da lane `63`.
>    - `__shfl_xor(val, mask, 64)`: mai invertire `val` e `mask`.
>    - `PLE Layer 1` (`il == 1`): obbligatorio sia in `B=1` (`fn_quant_lin` dopo `ple_inject_layer1_g`) sia in `B=4` (`mb_q8_qs/ds` riquantizzato dopo `ple_inject_layer1_mb`).
>    - `SSM Head Mapping`: `hk = h & 15` (`h % 16`), mai `h >> 1`; gate uscita `fast_sigmoid(z)`, mai `fast_silu(z)`.
> 4. **Governance Git**: non eseguire `git commit` o `git push` senza revisione ed esplicita richiesta dell'utente.

### Checklist Comandi di Validazione per Ogni Patch (`P1` $\rightarrow$ `P7`)

```bash
# 1. Build release (sul server vik985@100.116.194.111)
source ~/.cargo/env
cd /home/vik985/Documenti/mi50-qwen4-rs
cargo build --release --target-dir target_vik --bin qwen4-bench --bin qwen4-server > /tmp/build_check.log 2>&1
grep -E "Function Name:|ScratchSize|VGPRs Spill|Occupancy" /tmp/build_check.log | grep -B1 -E "ScratchSize.*: [1-9]|VGPRs Spill: [1-9]" || echo "ZERO SPILL OK"

# 2. Gate Multi-Slot B=4 (D2D clone + invarianza permutazione slot + >=2048 sparse)
./target_vik/release/qwen4-bench \
  --gguf /home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf \
  --mi50q qwen4-embedl-q5.mi50q \
  --multi-slot-test

# 3. Gate Prefill (match=true, next_tok_4096=4368 + profilo kernel)
QWEN4_PREFILL_PROFILE=1 ./target_vik/release/qwen4-bench \
  --gguf /home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf \
  --mi50q qwen4-embedl-q5.mi50q \
  --prefill-test

# 4. Suite Ufficiale End-to-End (Prefill + Decode B=1 + Server HTTP np=1 & np=3/4)
python3 bench/run_q5_suite.py --id T06-PATCH-RUN --desc "Descrizione patch" --parallel 4 --skip-build --no-telegram

# 5. Deploy finale su porta :8085 con Vision BF16 + 256K contesto + 4 slot paralleli
~/Scrivania/Ai/run_qwen4_rust_8085.sh
~/Scrivania/Ai/test_qwen4_rust.sh api
~/Scrivania/Ai/test_qwen4_rust.sh multi
```

### Tabella Riepilogativa Target Prestazionali per Step

| Metrica | Stato `T05` | Dopo `P1` (Già Pronta) | Dopo `P2 + P3 + P4` | Dopo `P5 + P6 + P7` (Target Finale) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode `B=1` (`ctx < 2K`)** | `111.5 tok/s` | `112 – 117 tok/s` | **`150 – 168 tok/s`** | **`155 – 170+ tok/s`** |
| **Decode `B=1` (`ctx = 200K–256K`)** | `~98 tok/s` | `~100 tok/s` | **`128 – 145 tok/s`** | **`135 – 150+ tok/s`** |
| **Multi-Agente `B=4` (`agg_tok_s`)** | `92.4 tok/s` (seriale) | **`204 – 215 tok/s`** | **`275 – 320+ tok/s`** | **`285 – 335+ tok/s`** (`0 ms` CoW clone) |
| **Prefill `4096` Token** | `993.0 tok/s` | `993.0 tok/s` | `~1.020 tok/s` | **`1.850 – 2.250+ tok/s`** |
| **Max Contesto Singolo / 4 Agenti (`32 GB` + Vision)** | `262K` (`1` slot) | `4 x 65K` statico | `4 x 65K` statico | **`262K` Paged Dinamico (`512K` con KV `Q8_0`)** |
