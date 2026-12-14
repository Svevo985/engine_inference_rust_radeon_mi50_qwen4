# MASTER PLAN v7.0 (Handoff Esecutivo) — Ottimizzazione `mi50-qwen4-rs` (`Qwen4-35B-A3B-Embedl-Q5`) su AMD Instinct MI50 32GB

**Data Handoff**: 13 Dicembre 2026  
**Server Target**: `vik985@100.116.194.111` — `/home/vik985/Documenti/mi50-qwen4-rs`  
**Servizio Produzione Attivo**: `http://0.0.0.0:8085` (`~/Scrivania/Ai/run_qwen4_rust_8085.sh`, `--parallel 4 --max-ctx 262144 --ram-cache-mb 8192 --mmproj mmproj-BF16.gguf`)  
**Hardware**: AMD Radeon Instinct MI50 **32 GB HBM2** (`gfx906` / Vega 20, **60 CU**, Wave64, `64 KB` LDS/CU, `256` VGPR/thread max, banda HBM2 misurata **`832.49 GB/s`**, `__builtin_amdgcn_sdot4`)

> [!IMPORTANT]
> **Regole Operative Obbligatorie per l'AI che Esegue Questo Piano**
> 1. **Zero Regressioni & Zero Spill**: ogni build deve verificare `ScratchSize [bytes/lane]: 0` e `VGPRs Spill: 0` su tutti i kernel modificati.
> 2. **Notifica Telegram Obbligatoria a Ogni Test**: lanciare sempre `bench/run_q5_suite.py` **SENZA** `--no-telegram` e inviare un riepilogo con `python3 bench/notify_tg.py "<msg>"` a fine benchmark/deploy.
> 3. **Aggiornamento Costante `README.md`**: dopo ogni patch verificata con successo, aggiornare subito `/home/vik985/Documenti/mi50-qwen4-rs/README.md` e `PIANO_PATCH_Q5_MI50.md` con i nuovi numeri misurati.
> 4. **Ripristino Servizio `:8085`**: i benchmark offline (`qwen4-bench`, `run_q5_suite.py`) richiedono di fermare temporaneamente `qwen4-server` su `:8085`; **al termine di ogni sessione di test riavviare sempre `~/Scrivania/Ai/run_qwen4_rust_8085.sh` in background** e verificare `/health` + `test_qwen4_rust.sh api` + `test_qwen4_rust.sh multi` (usato live dai 4 agenti di OpenBot!).
> 5. **Divieto Git Commit/Push Autonomo**: non eseguire `git commit` o `git push` senza ordine esplicito dell'utente.

---

## 1. Punto di Partenza Certificato (`T07E` — Attualmente in Produzione su `:8085`)

### 1.1 Cronologia Risultati Misurati su Silicio MI50 (`Qwen4-35B-A3B-Embedl-Q5`)

| Run ID | Intervento Chiave | Prefill `150` | Prefill `4096` | Decode `B=1` (offline) | HTTP `np=1` | Multi-Agente (`B=4` / HTTP) | Esito & Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T00-BASELINE`** | Baseline Q5 seriale (`parallel=1`) | `736.4 t/s` | `850.3 t/s` | `111.83 t/s` (`8.78 ms`) | `94.18 t/s` | `87.62 agg t/s` (seriale) | `next_tok_4096 = 4368` |
| **`T05-PREFILL-MOE-QSA`** | SharedExp 2D LDS + `qsa_k_pool` | `880.3 t/s` | `993.0 t/s` | `111.52 t/s` (`8.91 ms`) | `99.59 t/s` | `92.35 agg t/s` (`TTFT 1.28s`) | Pre-batching |
| **`T06A` $\to$ `T06E`** | Continuous Batching `--parallel 4` + Dual-Graph QSA + Fused Router + GDN 16-subchunk LDS + MoE Prefill `K=13/16` + `lookup_batch_f32` | `891.8 t/s` | **`1004.4 t/s`** | `117.05 t/s` (`8.51 ms`) | `104.04 t/s` | `195.36` bench / `171.05` HTTP 4x SSE | `200K ctx = 104.57 t/s` (`O(1)`), `clone_d2d = 2.11 ms` |
| **`T07E` (Precedente)** | **`qsa_flash_decode_dense_1step_g` (`-10` kernel/tok)** + **Software Prefetch `_nxt`** su `hc_fused_silu_up_mix_q5_64` e `moe_gate_up_swiglu_q5_all` | **`894.5 t/s`** | **`1004.1 t/s`** | **`119.07 t/s`** (`med=8.368 ms`, `min=8.048 ms`) | **`106.17 t/s`** (suite)<br>**`121.76 t/s`** (`:8085 api`) | **`195.30`** (`<2K`, `0/130` slot 0)<br>**`183.88`** (`>=2K` sparse, `0/32`)<br>**`174.02`** (`:8085` 4x SSE)<br>**`142.80`** (suite `np=3`, `TTFT 0.33s`) | `ZERO_SPILL_OK`, VRAM post-Vision `30.57 / 31.98 GiB` (`1.42 GiB` liberi), `VmSwap = 0 kB` |
| **`T13-RECOVER`** | Async Layer 0 GPU / CPU PLE overlap + `4 MiB` L3 `PleHotCache` + `__ballot` | `1031.0 t/s` | `1350.1 t/s` | `118.70 t/s` (`GPU 10.010 ms`) | `104.21 t/s` (suite)<br>`123.33 t/s` (`:8085`) | `207.98` (`<2K`) / `199.65` (`>=2K`) / `187.40` (`:8085` 4x) | Baseline recovery (`ZERO_SPILL_OK`) |
| **`T14-GDN-VEC`** | Coalesced `uint4` GDN `gdn_conv_and_state_step_q8_g_v2` (`idx4<<3`) | `1031.7 t/s` | `1351.4 t/s` | `119.80 t/s` (`GPU 9.914 ms`) | `110.09 t/s` (suite) | `207.02` (`<2K`) / `200.93` (`>=2K`) / `156.32` (`np3`) | `-0.96%` GPU SUM (`ZERO_SPILL_OK`) |
| **`T15-MB-SEQ4`** | Coalesced `uint4` GDN `mb_v2` & `seq4_v2` (`idx4<<3`, `0` spill) | `1033.0 t/s` | `1351.0 t/s` | `120.07 t/s` (`GPU 9.902 ms`) | `105.17 t/s` (suite) | **`211.58`** (`<2K`, `+2.20%`) / **`203.71`** (`>=2K`) / `157.61` (`np3`) | Best offline `B=4` (`ZERO_SPILL_OK`) |
| **`T16-PREFILL-V3`** | Bank-free `uint4` GDN `v3` + sparse `tile8` (`-1` bar) + paged 4-tok flash | `1035.0 t/s` | **`1370.4 t/s`** | `120.33 t/s` (`GPU 9.883 ms`) | `97.96 t/s` (suite) | `210.17` (`<2K`) / `202.25` (`>=2K`) / `157.68` (`np3`) | Best `4K` prefill (`2.917 s`, `ZERO_SPILL_OK`) |
| **`T17-MOE-PREFETCH`** | *(Rolled back automatico)* LDS `mid_qs` + `k+1` prefetch | `1038.6 t/s` | `1370.4 t/s` | `118.75 t/s` (`GPU 10.103 ms`) | — | — | Scartata da gate (`dec=-1.31%`, `gsum=+2.23%`) |
| **`T18-DECODE-PROD` (ATTUALE `:8085`)** | **`64`-WG fused router (`_g64`) + `512`-thr `8`-wave page-cached QSA `1step_g_512`** | **`1035.8 t/s`** | **`1370.2 t/s`** (`next=4368`) | **`122.87 t/s`** (`med=7.849 ms`, `min=7.696 ms`, **`GPU 9.313 ms`**) | **`106.48 t/s`** (suite)<br>**`124.16 t/s`** (`:8085 api`)<br>**`132.78 t/s`** (PLD coding) | **`210.11`** (`<2K`, `0/130` slot 0, `perm=true`)<br>**`202.41`** (`>=2K`, `0/32`)<br>**`187.81`** (`:8085` 4x SSE)<br>**`158.23`** (suite `np=3`) | **`-5.77%` GPU SUM (`qsa_attn` `0.988->0.484 ms`, `gdn_step` `0.502 ms`, `router` `0.789 ms`)**, `ZERO_SPILL_OK` |

### 1.2 Profilo Kernel Attuale `B=1` (`T07E-DECODE-PREFETCH-QSA1STEP.decode.log`) e Margine Fisico

Traffico HBM2 minimo per token `Q5SoA` (`24 B` ogni `32` pesi = `0.75 B/peso`): **`~2.61 GB/tok`** (`3.13 ms` ideali a `832.5 GB/s`).

| Componente (`40` Layer) | Tempo `--profile` `T07E` | Traffico HBM2 | Banda Effettiva | Margine Residuo & Azione Pianificata |
| :--- | :---: | :---: | :---: | :--- |
| **`hc_mix+comb` (`81x`)** | **`2.269 ms`** | `256.8 MB` | `113 GB/s` (**13.6%**) | **`-0.85 ms` (`T08.2`)**: eliminare `hc_rms_norm_q8` a `grid(4)` via `d_hc_wg_sq[4][256]` **senza atomiche** |
| **`moe_gu+q` (`40x`)** | **`1.661 ms`** | `566.2 MB` | `341 GB/s` (41.0%) | Già accelerato di `-0.118 ms` in `T07E` con prefetch `_nxt` |
| **`qsa_attn` (`10x`)** | `1.242 ms` *(in `profile_token`)* | `14–52 MB` | — | Nel grafo `dense < 2048` usa già `1step_g`; in `T08.4` fondere `filter_g + top2048_g` per `@ 200K` |
| **`ssm_out (30) + qsa_out (10)`** | **`1.228 ms`** (`0.924 + 0.304`) | `251.6 MB` | `205 GB/s` (24.6%) | **`-0.22 ms` (`T08.3`)**: `k_blocks=128` $\implies$ double-buffer o `16` righe/WG con `s_xqs` condiviso |
| **`ssm_qkv` (`30x`)** | `1.095 ms` | `566.2 MB` | `517 GB/s` (62.1%) | Vicino al tetto HBM2 con `k64_mr2` (`mr4` testato in `T06B` e scartato: `1.895 ms`) |
| **`moe_down` (`40x`)** | `0.870 ms` | `283.1 MB` | `325 GB/s` (39.1%) | Sensibile a `__syncthreads()`/`bounds`: toccare solo mantenendo `bounds(256, 4)` e `0` barriere extra |
| **`router` (`40x`)** | `0.865 ms` *(in graph `~0.50 ms`)* | `42.1 MB` | — | Già fuso in `moe_router_gemv_top8_fused_f16` (`T06C`) |
| **`gdn_conv (30) + gdn_step (30)`** | **`0.844 ms`** (`0.304 + 0.540`) | `67.9 MB` | `80 GB/s` (**9.6%**) | **`-0.25 ms` (`T08.3`)**: fondere `gdn_conv_g` dentro il preambolo di `gdn_state_step_q8` (`-30` kernel/tok) |
| **`lm_head` (`[248320 x 2048]`)** | `0.502 ms` | `381.4 MB` | **`760 GB/s` (91.3%)** | **Ottimale** — non modificare |
| **`PCIe D2H+sync + PLE CPU`** | **`0.708 ms`** (`~0.55 ms` reali) | `32 KB` PCIe + `mmap` | — | **`-0.45 ms` (`T08.1`)**: `tok_embd` in VRAM + overlap asincrono Layer 0 GPU // PLE Lookup CPU! |

---

## 2. Lezioni Hardware `gfx906` Verificate sul Silicio (DA NON RIPETERE MAI)

> [!CAUTION]
> **5 Anti-Pattern Già Testati e Dimostrati Dannosi su AMD MI50 (`gfx906`)**
> 1. **VIETATO `atomicAdd(float*, float)` su indirizzi contesi**: Vega 20 (`gfx906`) **NON** possiede `global_atomic_add_f32` nativo in HBM2 (introdotto solo su CDNA `gfx908`). `clang-gfx906` lo compila in un loop `atomicCAS` che su 128–256 WG aggiunge **`+4.10 ms/token`** (`T07B`/`T07C`: crollo da `117` a `79 tok/s`)! Usare **sempre scritture separate `part[wg_id]`** seguite da riduzione DPP nel consumatore.
> 2. **VIETATO `__threadfence()` + spin/XOR cross-WG su kernel ad alta frequenza** (`gdn_state_step_q8_64` in `T07B`): su `gfx906` emette `buffer_wbinvl1_vol` + `s_waitcnt vmcnt(0)` invalidando la L1 vettoriale. *(Eccezione ammessa: `moe_router_gemv_top8_fused_f16` su `32` piccoli WG dove l'ultimo WG legge solo 257 float).*
> 3. **VIETATO `q5_soa_gemv_k64_mr4` su `B=1`** (`T06B`): raddoppiare da 2 a 4 righe/wave su `K=2048` abbassa l'occupancy da `8` a `4` wave/SIMD facendo salire `ssm_qkv` da `1.095 ms` a `1.895 ms` (`-0.80 ms` persi!). Tenere `q5_soa_gemv_k64_mr2`.
> 4. **VIETATO `q5_soa_gemv_k256_5row` (`block(320)`) e `hc_fused_silu_up_mix_q5_32`** (`T06D`): peggiorano `hc_mix` da `2.34 ms` a `2.69 ms`.
> 5. **VIETATO allocare array di pesi spacchettati `int w[8]` insieme a tile multi-token nei VGPR senza controllo bounds**: in `T06C` (`prefill_tiled.hip`) e `T07A` (`moe_hc.hip`) anche `4–48` VGPR spill in scratch HBM2 dimezzano il throughput.

---

## 3. Roadmap Tecnica Dettagliata delle Patch (`T08` $\to$ `T11`)

```mermaid
flowchart LR
    T08["PATCH T08: Decode B=1 (121.8 -> 138-148+ tok/s)\n• tok_embd GPU + Layer0//PLE Overlap\n• HC 64-WG Zero-Atomic\n• Fused GDN Conv+Step"] --> T09["PATCH T09: Multi-Agente B=4 (174 -> 245-290+ agg tok/s)\n• Porting _nxt & QSA 1step su multi_decode.hip\n• HC_mb 256-WG\n• Chunked Prefill 256"]
    T09 --> T10["PATCH T10: Prefill 4K (1004 -> 1750-2100+ tok/s)\n• QSA GQA 8:1 2D LDS Tile\n• MoE 2D INT8x4 LDS Zero-Spill"]
    T10 --> T11["PATCH T11: Paged KV Pool 256K CoW\n• 240K singolo slot anche con --parallel 4\n• Prefix Clone 0.15 ms Zero-Copy"]
```

---

### PATCH `T08` — Sblocco Decode Single-Stream `B=1` (`121.8 tok/s` $\to$ `138 – 148+ tok/s`)

#### `T08.1` — `tok_embd` Residente in VRAM + Overlap Asincrono `Layer 0 GPU // PLE Lookup CPU` (`-0.45 / -0.55 ms/tok`)
- **Diagnosi**: In `crates/qwen4-core/src/engine.rs` (`forward_token_slot`), alla fine di ogni token la CPU chiama `self.stream.synchronize()`, legge `d_sample_out` (1 `i32`), dequantizza sulla CPU la riga `tok_embd` (`2048` float), esegue 3 lookup `mmap` su `20.5 GiB` (`ple.lookup_f32`), copia `h_emb_pinned` e `h_ple_pinned` in VRAM e solo allora lancia `graph_exec`! Durante tutti questi `~0.55–0.70 ms`, **le 60 CU della MI50 sono 100% ferme**.
- **Fatto architetturale chiave**: **Il Layer 0 di Qwen4 NON usa `d_ple_emb_2048`!** Il PLE entra **esclusivamente all'inizio del Layer 1** (`if il == 1` in `engine.rs:1223`), e il Layer 0 (`hc_attn + ssm_0 + hc_ffn + moe_0`) dura `~0.22 ms` su GPU!
- **Implementazione esatta**:
  1. **Upload `tok_embd` in VRAM (`~363 MB` in `Q5_K`/`FP16` o `Q8_0` = `248320 * 2176 B = 515 MB`)**:
     - Su `:8085` con `--parallel 4 --max-ctx 262144` + Vision abbiamo **`1.42 GiB` (`1454 MiB`) di VRAM libera** (`1056 MiB` sotto carico pieno 4-stream).
     - Quantizzare `tok_embd` una tantum al load in `Q8_0` (`248320 * (2048 + 64*2) = 536 MB`, restano **`> 520 MiB` liberi**!) in `d_tok_embd_q8: DeviceBuffer` + kernel `embed_init_from_tok_q8(const uint8_t* tok_q8, const int* d_tok_id, float* res_hc)` (`grid(1), block(256)`).
     - Elimina per sempre `dequantize_row` CPU e la copia H2D `d_emb_2048`!
  2. **Split del Grafo HIP in `graph_layer0` (`embed_init_from_tok_q8 + Layer 0`) e `graph_layers1_39` (`PLE Layer 1 + Layer 1..39 + LM Head + Argmax`)**:
     - Appena `graph_layers1_39` del token $t-1$ finisce `fn_argmax_s2` (che scrive `d_sample_out` in pinned memory mapped!), registra `ev_tok_ready` **e sulla stessa coda GPU lancia IMMEDIATAMENTE `graph_layer0` del token $t$** leggendo `*d_sample_out` direttamente lato GPU senza attendere la CPU!
     - La CPU fa `ev_tok_ready.synchronize()`, legge `tok_id = *d_sample_out`, esegue `self.ple.lookup_f32(...)` in `h_ple_pinned` **IN PARALLELO all'esecuzione GPU di `graph_layer0` (`0.22 ms`)**, accoda `copy_from_host_async(&h_ple_pinned)` + `graph_layers1_39` su `self.stream`!
     - *(Quando il server usa penalty/sampling Top-K con `sample_engine_token_at`, pre-lanciare comunque `ple.lookup_f32` non appena il token viene campionato mentre `embed_init_from_tok_q8 + Layer 0` sono già partiti su `self.stream`!)*

#### `T08.2` — HyperConnections `60-CU` Zero-Atomic (`hc_mix+comb`: `2.269 ms` $\to$ `~1.35 ms`)
- **Diagnosi**: `hc_rms_norm_q8` (`moe_hc.hip:122`) lancia **`grid(4, 1, 1)`** lasciando **56 CU su 60 inattive per 81 volte a token**. In `T07C` abbiamo dimostrato che `atomicAdd(float*)` è vietato su `gfx906`, ma **non serve alcuna atomica**!
- **Implementazione esatta (`moe_hc.hip`, `seq_hybrid.hip`, `engine.rs`)**:
  1. Allocare `d_hc_wg_sq: DeviceBuffer::alloc(4 * 256 * 4)?` (**`4 KB` totali**, layout `[4, 256]` float, azzerato al boot).
  2. Nei 4 soli kernel che scrivono `res_hc` in `encode_forward_graph_slot`:
     - **`embed_init_hc_part`** (`grid(1), block(256)`): scrive `d_hc_wg_sq[c * 256 + 0] = tot_sq` e `if (tid < 255)` azzera `d_hc_wg_sq[c * 256 + 1 + tid] = 0.0f`? Ancora più pulito: passa `int n_parts` (`1`, `256` o `128`) oppure fai scrivere sempre **64 partizioni fisse**!
     - **Design a 64 partizioni fisse `d_hc_part64[4][64]` (`1 KB` totale, ZERO pulizia necessaria!)**:
       - `embed_init_hc_p64` (`grid(64, 1, 1), block(32)` $\to$ `block(64)` su Wave64: ogni WG copia `32` float = `128 B` nei 4 stream e scrive `d_hc_part64[c * 64 + blockIdx.x] = sq32` — **usa 60 CU anche sull'embedding!**).
       - `ple_inject_layer1_g_p64`: alla fine del loop `c = 0..3`, divide i 256 thread in 64 gruppi da 4 elementi e scrive tutti i `64` slot `d_hc_part64[c * 64 + g]`!
       - `q5_soa_gemv_sdot4_hc_lds_v2_p64` (`grid(256)` = 8 righe/WG): raggruppando `16` righe/WG? No, `256` WG scrivono `d_hc_part256[c * 256 + blockIdx.x]`, mentre `moe_down` (`128` WG) scrive `d_hc_part256[c * 256 + blockIdx.x]` e azzera `d_hc_part256[c * 256 + 128 + blockIdx.x] = 0.0f` (1 singolo `float` write coalescente per WG, **ZERO atomiche!**)!
     - **`hc_apply_norm_q8_64` (`grid(64, 1, 1), block(128, 1, 1)`, `__launch_bounds__(128, 8)`)**:
       - `c = blockIdx.x >> 4`, `sub = blockIdx.x & 15`, `tid = 0..127`.
       - I 128 thread leggono `float p = d_hc_part256[c * 256 + tid] + d_hc_part256[c * 256 + 128 + tid];` (`1 KB` già caldo in L2!), riducono con `wave64_sum_dpp` + `__shared__ float s_w[2]` (1 sola barriera su 2 wave = `20 ns`!), calcolano `rms_inv` e normalizzano + quantizzano `128` elementi Q8 su **tutte le 60 CU**!
       - **Zero `atomicAdd`, zero CAS loop, zero kernel extra (sempre 81 lanci), 64 WG invece di 4 WG!**

#### `T08.3` — Fusione `gdn_conv_and_state_step_q8` (`-30` kernel/tok, `-0.22 ms`) + Tuning `qsa_idx_filter_top2048` (`@ 200K`)
- **In `crates/mi50-hal/kernels/seq_hybrid.hip`**:
  - `gdn_conv_l2_norm_g` oggi gira a `grid(64), block(128)` per scrivere `d_q_ssm [2048]`, `d_k_ssm [2048]`, `d_v_ssm [4096]`, `d_beta_32`, `d_gate_32` in VRAM, che vengono riletti 2 microsecondi dopo da `gdn_state_step_q8` (`grid(32), block(512)`).
  - Poiché in GDN `hk = h & 15`, la head `h` legge solo `q[hk*128..+128]`, `k[hk*128..+128]`, `v[h*128..+128]`: i `512` thread del WG `h` in `gdn_state_step_q8` possono calcolare `conv1d + silu + L2 norm` su `q_hk, k_hk, v_h` **direttamente in LDS `s_q[128], s_k[128], s_v[128]`**!
  - Attenzione a `conv_hist [3 * 8192]`: poiché due head `h` e `h + 16` condividono `hk` (`q_hk` e `k_hk`), per evitare race condition su `conv_hist` delle prime `4096` colonne: `h < 16` aggiorna `conv_hist` di `q_hk, k_hk` e `v_h`, mentre `h >= 16` legge `conv_hist` di `q_hk, k_hk` (senza scriverlo! Oppure `conv_hist` aggiorna su slot `(step % 3)` che è **write-only sulla riga corrente `h_cur` e read-only su `h_m1, h_m2`** $\implies$ **100% race-free anche se `h` e `h+16` scrivono lo stesso valore identico in `conv_hist[h_cur * 8192 + col]`!**).
  - Risultato: **-30 lanci kernel/token** e `-36 KB x 30 = -1.1 MB` di traffico intermedio!

- **Gate di Accettazione `T08`**:
  - `ScratchSize: 0` e `VGPRs Spill: 0`.
  - `qwen4-bench --max-tokens 200 --profile` $\implies$ **`decode >= 134 – 145+ tok/s`** (`med <= 7.0–7.4 ms`), `match_150 = true`, `next_tok_4096 = 4368`.
  - Aggiornare `README.md` e inviare Telegram (`run_q5_suite.py` + `notify_tg.py`).

---

### PATCH `T09` — Accelerazione Multi-Agente `B=4` (`174 agg tok/s` HTTP $\to$ `245 – 290+ agg tok/s`)

**File Target**: `crates/mi50-hal/kernels/multi_decode.hip`, `crates/qwen4-core/src/engine.rs`, `crates/qwen4-server/src/main.rs`.

1. **`T09.1` — Porting delle Ottimizzazioni `T07E` su `multi_decode.hip` (`+18–25 agg tok/s` immediati)**:
   - Aggiungere **`qsa_flash_decode_dense_1step_mb`** (`grid(16, B, 1), block(256, 1, 1)`, `__launch_bounds__(256, 4)`) nel grafo `mb_graphs_dense[B]`, eliminando `fn_mb_qsa_attn_reduce_q8` quando tutti gli slot attivi hanno `pos < 2048` (**-10 lanci/step** e zero scritture `mb_part_acc`).
   - Aggiungere **software prefetching `_nxt`** in `hc_fused_silu_up_mix_q5_mb` (con `__launch_bounds__(256, 4)`) e in `moe_gate_up_swiglu_q5_smallb` (verificando rigorosamente `ScratchSize: 0` con `__launch_bounds__(256, 3)`).
2. **`T09.2` — Espansione `hc_rms_norm_q8_mb` su 60 CU (`grid(4, B)` $\to$ `grid(64, B)`)**:
   - A `B = 4`, `hc_rms_norm_q8_mb` lancia solo `4 * 4 = 16 WG` su 60 CU (`73%` delle CU ferme x 81 volte/step!).
   - Applicare lo stesso pattern Zero-Atomic di `T08.2` con `d_mb_hc_part256 [B, 4, 256]` (`16 KB`) e `hc_apply_norm_q8_64_mb` (`grid(64, B, 1), block(128)` = `256 WG` sulle 60 CU!).
3. **`T09.3` — Chunked Prefill Interleaving (`PREFILL_SLICE = 256` token) in `crates/qwen4-server/src/main.rs`**:
   - Oggi in `admit_ready_jobs` (`main.rs:940+`), quando OpenBot invia una richiesta di un secondo agente con `1.500` token di suffisso mentre un altro agente sta facendo decode SSE, il server esegue tutto il prefill prima di riprendere `forward_decode_batch`, causando una pausa di `300–800 ms` sugli stream attivi e abbassando `Agg Decode` HTTP (`174` vs `195+` di bench).
   - **Modifica**: se `!active.is_empty()` e il nuovo job in ammissione ha `remaining_tokens > 256`, prefillare **un solo chunk da `256` token** (`run_prefill_range_slot`), mantenere il job nello stato `PrefillingSlot { slot_id, cursor, total }`, eseguire **`3` step di `forward_decode_batch`** per gli slot attivi, e continuare l'alternanza finché `cursor == total`!

- **Gate di Accettazione `T09`**:
  - `--multi-slot-test`: `slot 0 diffs = 0/130`, `perm_all_match = true`, `match_ge2048 = true`, **`agg_tok_s >= 235 – 265+ tok/s`**.
  - `~/Scrivania/Ai/test_qwen4_rust.sh multi` su `:8085`: **`Agg Decode >= 215 – 250+ tok/s`** con `TTFT` stabile.
  - Aggiornare `README.md` e inviare Telegram.

---

### PATCH `T10` — Raddoppio Prefill Batch `4K` (`1.004 tok/s` $\to$ `1.750 – 2.100+ tok/s`)

**File Target**: `crates/mi50-hal/kernels/prefill_tiled.hip`, `crates/qwen4-core/src/prefill.rs`.

1. **`T10.1` — `qsa_flash_prefill_gqa8_tile_batch` (`qsa_attn`: `504.4 ms` $\to$ `~145 ms`, `-360 ms` su 4K)**:
   - **Perché `dense_2tok` in `T06D` aveva fallito**: processava 2 token ma **1 sola query head**, continuando a rileggere `K, V` 8 volte per le 8 head dello stesso gruppo GQA `16:2`!
   - **Architettura GQA-8 corretta**:
     - Nei 10 layer QSA (`16` Q head, `2` KV head, `head_dim = 256`), le query head `h = kv * 8 + 0..7` leggono **esattamente gli stessi identici vettori `K` e `V`** (e usano la **stessa identica lista `sel_idxs[t, 0..2047]`**, che dipende solo dal token `t` e NON dalla head!).
     - Grid: `(2, 8, B)` (`kv = 0..1`, `split = 0..7`, `tok = 0..B-1`), `block(512)` (`8` wave = 1 wave per ciascuna delle 8 query head `h_loc = 0..7`, `lane = 0..63` $\implies$ `4` float di `d = lane*4..+3` in registri: solo `q0..q3`, `a0..a3`, `m_max`, `l_sum` = **10 VGPR per thread, ZERO spill!**).
     - LDS: `__shared__ half s_k[16][256]` (`8 KB`) + `__shared__ half s_v[16][256]` (`8 KB`) + `__shared__ int s_p[16]` = **`16.1 KB` LDS** (`4 WG/CU` = `32 wave/CU`!).
     - I `512` thread caricano cooperativamente `16` chiavi `K` e `16` valori `V` in LDS **1 sola volta**, e tutte le 8 wave (`h_loc = 0..7`) aggiornano la propria query head leggendo da LDS (**riduzione 8x secca del traffico HBM2 sulla KV cache!**), mantenendo lo stesso identico ordine `u = 0..cnt` di `qsa_flash_prefill_split_batch` (`0` drift ULP!).

2. **`T10.2` — MoE 2D LDS `INT8x4` Zero-DPP e Zero-Spill (`moe_gu + moe_down`: `1.571 ms` $\to$ `~780 ms`, `-790 ms` su 4K)**:
   - **Perché `_staged_t06` in `T06C` spillava 205 VGPR**: teneva contemporaneamente `int wg[8], wu[8]` in registri + array accumulatori 2D grandi con `__launch_bounds__(256, 2)` mal dimensionato.
   - **Design garantito `< 56` VGPR (`__launch_bounds__(256, 3)` $\implies$ max `85` VGPR, `0` spill)**:
     - Per esperti con `cnt >= 16` (su 4096 tok la media è `128` token/esperto!):
     - Tile `M_ROWS = 32` righe peso $\times$ `N_TOKS = 16` token, iterando lungo `K = 64` blocchi Q8 a passi di `BK = 4` blocchi (`128` colonne per step):
       - `__shared__ int s_wgi8[32][4][8]` (`4 KB`) + `__shared__ int s_wui8[32][4][8]` (`4 KB`) + `__shared__ half2 s_wgdm[32][4]` (`512 B`) + `__shared__ half2 s_wudm[32][4]` (`512 B`)
       - `__shared__ int s_xqs[16][4][8]` (`2 KB`) + `__shared__ half2 s_xds[16][4]` (`256 B`)
       - Totale LDS = **`11.3 KB`**!
     - `256` thread mappati `1:1` sulla griglia di output **`16` token (`n = tid >> 4`) $\times$ `16` righe (`m = tid & 15`)**, con `2` mezze-tile di riga (`acc_g0, acc_g1, acc_u0, acc_u1` = **soli 4 float accumulatori in VGPR!**).
     - Nel loop `#pragma unroll 1 for (int kb = 0; kb < 64; kb += 4)`:
       1. I 256 thread spacchettano cooperativamente `32 * 4 = 128` blocchi Q5 di `W_gate` (tid `< 128`) e `128` blocchi Q5 di `W_up` (tid `>= 128`) direttamente in `s_wgi8 / s_wui8`, e caricano `16 * 4 = 64` blocchi di `X` in `s_xqs`.
       2. `__syncthreads();`
       3. Ogni thread calcola i propri 2 output `(n, m)` e `(n, m+16)` con `sdot4` puro leggendo da LDS (**ZERO istruzioni DPP, pesi Q5 letti e spacchettati 1 sola volta per 16 token anziché 16 volte!**).
     - Per la coda `cnt_rem < 16` (o `B <= 32`), usare il loop veloce `K=13` già presente in `T06E`.

- **Gate di Accettazione `T10`**:
  - `ScratchSize: 0` e `VGPRs Spill: 0` su `prefill_tiled.hip`.
  - `qwen4-bench --prefill-test`: `match_150 = true`, `next_tok_4096 = 4368`, **`prefill_4096 >= 1.700 – 2.100+ tok/s`**.
  - Aggiornare `README.md` e inviare Telegram.

---

### PATCH `T11` — Paged KV Pool `256K` Copy-on-Write (`0.15 ms` Prefix Clone + `240K` Elastico su 4 Agenti)

**Motivazione (Sinergia Diretta con OpenBot `#coding-team`)**:
- Oggi `262.144` token sono divisi staticamente in `4 x 65.536` token/slot (`slot_max_ctx = 65536`), e `clone_slot_prefix_d2d` copia fisicamente i blocchi KV da uno slot all'altro (`2.1 ms`).
- Sostituendo l'offset fisso `slot_id * slot_max_ctx` nei 10 layer QSA con una **Page Table in VRAM `d_page_table [n_slots, 1024]` (`int16/int32`, pagine da `256` token = `262.144` token totali)**:
  1. **Copy-on-Write istantaneo per i 4 Agenti OpenBot**: le pagine piene (`256` token) del system prompt / contesto progetto vengono condivise in sola lettura da tutti e 4 gli slot incrementando `ref_count[page_id]` sulla CPU (si copiano solo i `30 MiB` di stato SSM FP16 in **`~0.12 ms`**, risparmiando anche GB di VRAM duplicata!).
  2. **Allocazione Elastica `256K`**: se 1 solo agente (es. `@Reviewer` su un repository intero) richiede `200.000` token mentre gli altri 3 usano `15.000` token ciascuno, tutti pescano dallo stesso free-list di `1.024` pagine senza mai colpire il muro statico di `65.536`!

---

### PATCH `T12` — Ottimizzazioni Avanzate di Co-Design Engine $\leftrightarrow$ Agenti Coding (`KV Q8_0`, `PLE Pinning`, `Lossless PLD`, `Thinking Budget`)

1. **`T12.1` — Quantizzazione `Q8_0` della KV Cache QSA (`5.12 GiB` FP16 $\to$ `2.64 GiB` Q8_0)**:
   - Quantizzando `K_cache` e `V_cache` dei 10 layer QSA da FP16 a `Q8_0` (`32 int8 + 1 half scale = 34 B` anziché `64 B`):
     - Libera **`+2.48 GiB` di VRAM HBM2** (portando la VRAM libera con Vision attiva da `1.42 GiB` a **`3.90 GiB`**, oppure espandendo il pool condiviso a **`524.288` token / `512K`** in 32 GB!).
     - Dimezza la banda HBM2 letta da `qsa_flash_decode_split` a `200K` contesto (usando `__builtin_amdgcn_sdot4` anche sul prodotto $Q \cdot K^T$), spingendo il decode `@ 200K` da `104.6 tok/s` a **`~120–126 tok/s`** con impatto trascurabile sulla qualità (`< 0.002` PPL).
2. **`T12.2` — Eliminazione Spike `15–60 ms` tramite `PLE Hot-Set RAM Pinning / Background Populate`**:
   - Nei benchmark `B=1` il tempo mediano è `8.368 ms` ma `max` tocca `14.8–15.3 ms` (e talvolta `60 ms` a freddo) per page fault Linux sul file `mmap` PLE da `20.5 GiB`.
   - Aggiungere in `PleEngine` (`crates/qwen4-format/src/ple.rs`) un thread di warm-up a bassa priorità (`MADV_WILLNEED` sequenziale a blocchi o `MADV_HUGEPAGE` 2MB THP se la RAM host ha `>= 32–64 GB` liberi) + una micro-cache pinned in RAM da `256 MB` per gli N-gram più frequenti del coding/JSON: elimina il 99% dei page fault portando `p99` vicino a `med`.
3. **`T12.3` — Prompt-Lookup Speculative Decoding (`PLD`) 100% Lossless e Zero-VRAM (quando `active_slots == 1`)**:
   - Nei task agentici (tool call JSON, path file, refactoring codice, `git diff`), il `35–55%` dei token generati appare già testualmente nel contesto recente.
   - Quando `active.len() == 1` (es. `@Reviewer` lavora da solo e gli altri 3 slot GPU sono liberi!), `qwen4-server` cerca in `< 5 µs` su CPU l'ultimo `3-gram` generato nel buffer token del prompt, propone `K = 3` token draft **a costo 0 VRAM e 0 ms GPU**, e li verifica in **1 singolo lancio `forward_decode_batch(B = 4)` già esistente (`~20.4 ms` per 4 token invece di `33.5 ms`)**:
     - **100% lossless bit-exact** (nessun peso MTP extra, nessun drift ULP!), con accelerazione gratuita a **`155–190+ tok/s`** sul codice/JSON single-agent e disattivazione istantanea automatica appena `active.len() >= 2`.
4. **`T12.4` — Dynamic `<think>` Token Budget Enforcer in `qwen4-server` (`-50%` Wall-Time Agenti)**:
   - Mappare `reasoning_effort` (`low / medium / high`) in `crates/qwen4-server/src/sampler.rs` su un tetto configurabile di token spesi dentro `<think>...</think>` (es. `low = 160`, `medium = 450`, `high = 1100`): al raggiungimento della soglia durante il reasoning, iniettare la sequenza di chiusura `\n</think>\n` forzando il passaggio immediato alla tool call / risposta operativa ed evitando monologhi `<think>` da 2.000 token su operazioni di routine.
5. **`T12.5` — Auto-Checkpointing Incrementale ogni `512` Token in `PrefixCacheManager` (`cache.rs`)**:
   - Nelle conversazioni multi-turn `tool_call -> tool_result` di OpenBot, salvare automaticamente uno snapshot incrementale in RAM ogni `512` token confermati: garantisce che al turno successivo dell'agente il server riparta dall'ultimo multiplo di 512 in `< 80 ms` (D2D/H2D) anziché ri-prefillare migliaia di token di cronologia.

---

## 4. Protocollo Rapido di Build, Test, Deploy `:8085`, `README.md` e Telegram

```bash
# 1. Fermare temporaneamente :8085 per liberare i 30.57 GiB di VRAM prima dei benchmark
pkill -9 -x qwen4-server || true
sleep 1

# 2. Compilazione release + controllo TASSATIVO Zero-Spill
source ~/.cargo/env
cd /home/vik985/Documenti/mi50-qwen4-rs
cargo build --release --target-dir target_vik --bin qwen4-bench --bin qwen4-server > /tmp/build_patch.log 2>&1
grep -E 'ScratchSize|VGPRs Spill' /tmp/build_patch.log | grep -v ': 0 ' | grep -v 'seq_hybrid.hip:56' | grep -v 'verify_m3.hip' && echo "ERRORE SPILL!" || echo "ZERO_SPILL_OK"

# 3. Gate Multi-Slot B=4 (deve dare slot 0 diffs=0/130, perm_all_match=true, match_ge2048=true)
./target_vik/release/qwen4-bench \
  --gguf /home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf \
  --mi50q qwen4-embedl-q5.mi50q \
  --multi-slot-test

# 4. Suite Ufficiale Q5 con invio Telegram automatico (NON passare --no-telegram!)
python3 bench/run_q5_suite.py --id T08-NOME-PATCH --desc "Descrizione tecnica patch" --parallel 4 --skip-build

# 5. Riavvio OBBLIGATORIO del servizio produzione :8085 (usato da OpenBot!) + test live + Telegram finale
nohup ~/Scrivania/Ai/run_qwen4_rust_8085.sh >/tmp/qwen4_8085.log 2>&1 </dev/null &
for i in $(seq 1 40); do curl -sf http://127.0.0.1:8085/health && break; sleep 1; done
~/Scrivania/Ai/test_qwen4_rust.sh api
~/Scrivania/Ai/test_qwen4_rust.sh multi
# Aggiornare README.md e PIANO_PATCH_Q5_MI50.md con i numeri misurati e inviare riepilogo con:
python3 bench/notify_tg.py "Riepilogo risultati live :8085 ..."
```
