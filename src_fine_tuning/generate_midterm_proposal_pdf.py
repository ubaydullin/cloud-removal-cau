import os
import subprocess
import shutil

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Research Project Proposal: Multi-Modal Satellite Image Cloud Removal</title>
<style>
  @page {
    size: A4 portrait;
    margin: 15mm 16mm 15mm 16mm;
    @top-left {
      content: "Computer Vision Research Proposal — Category A";
      font-size: 8pt;
      font-family: 'Times New Roman', Times, serif;
      color: #555555;
    }
    @top-right {
      content: "Central Asian University — Fall 2026";
      font-size: 8pt;
      font-family: 'Times New Roman', Times, serif;
      color: #555555;
    }
    @bottom-center {
      content: "- " counter(page) " -";
      font-size: 8.5pt;
      font-family: 'Times New Roman', Times, serif;
    }
  }

  body {
    font-family: 'Times New Roman', Times, Georgia, serif;
    font-size: 10.7pt;
    line-height: 1.28;
    color: #111111;
    margin: 0;
    padding: 0;
  }

  .header-box {
    border-bottom: 2px solid #0f2d59;
    padding-bottom: 5px;
    margin-bottom: 8px;
  }

  h1.doc-title {
    font-size: 13.8pt;
    font-weight: bold;
    text-align: center;
    color: #0f2d59;
    margin: 0 0 3px 0;
    line-height: 1.20;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }

  .doc-subtitle {
    font-size: 9.2pt;
    text-align: center;
    color: #334155;
    margin: 0 0 6px 0;
    font-style: italic;
  }

  .meta-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5pt;
    margin-bottom: 4px;
  }

  .meta-table td {
    padding: 2px 4px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }

  .meta-table th {
    background-color: #f1f5f9;
    padding: 2.5px 4px;
    border: 1px solid #94a3b8;
    text-align: left;
    font-weight: bold;
    color: #0f2d59;
  }

  h2.sec-heading {
    font-size: 10.8pt;
    font-weight: bold;
    color: #0f2d59;
    border-bottom: 1px solid #94a3b8;
    margin: 8px 0 3px 0;
    padding-bottom: 1.5px;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }

  p {
    margin: 0 0 4px 0;
    text-align: justify;
    text-justify: inter-word;
  }

  ul, ol {
    margin: 2px 0 4px 16px;
    padding: 0;
  }

  li {
    margin-bottom: 2px;
    text-align: justify;
  }

  .abstract-box {
    background-color: #f8fafc;
    border-left: 3.5px solid #0f2d59;
    padding: 5px 9px;
    margin: 5px 0 7px 0;
    font-size: 9.3pt;
    line-height: 1.25;
  }

  .abstract-box strong {
    color: #0f2d59;
  }

  table.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
    margin: 4px 0 6px 0;
    line-height: 1.16;
  }

  table.data-table th {
    background-color: #e2e8f0;
    color: #0f2d59;
    font-weight: bold;
    border: 1px solid #94a3b8;
    padding: 3px 4px;
    text-align: left;
  }

  table.data-table td {
    border: 1px solid #cbd5e1;
    padding: 2.5px 4px;
    vertical-align: top;
  }

  table.data-table tr:nth-child(even) {
    background-color: #f8fafc;
  }

  .pipeline-box {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 3px;
    padding: 4px 7px;
    font-family: 'Courier New', Courier, monospace;
    font-size: 7.4pt;
    line-height: 1.15;
    margin: 4px 0 5px 0;
    color: #0f172a;
    white-space: pre;
    overflow-x: auto;
  }

  .formula-box {
    background-color: #fcfcfd;
    border: 1px solid #e2e8f0;
    padding: 3px 5px;
    margin: 3px 0 4.5px 0;
    font-size: 9pt;
    text-align: center;
    font-family: 'Times New Roman', Georgia, serif;
    font-style: italic;
  }

  .ref-list {
    font-size: 8.1pt;
    line-height: 1.24;
    margin: 4px 0 0 0;
    padding-left: 18px;
  }

  .ref-list li {
    margin-bottom: 3.5px;
    text-align: left;
  }

  .page-break {
    page-break-before: always;
  }
</style>
</head>
<body>

<div class="header-box">
  <h1 class="doc-title">Multi-Modal Satellite Image Cloud Removal via Spatial Attention and Bilinear Resize-Convolution Fusion</h1>
  <div class="doc-subtitle">A Rigorous Research Project Proposal for Midterm Assessment in Computer Vision</div>
  
  <table class="meta-table">
    <tr>
      <td style="width: 15%;"><strong>Course:</strong></td>
      <td style="width: 35%;">Computer Vision / Scientific Research</td>
      <td style="width: 20%;"><strong>Primary Category:</strong></td>
      <td style="width: 30%;"><strong>Category A: Image Restoration &amp; Synthesis</strong></td>
    </tr>
    <tr>
      <td><strong>Institution:</strong></td>
      <td>Central Asian University (CAU), CS Dept.</td>
      <td><strong>Version &amp; Date:</strong></td>
      <td>Version 1.0 — Midterm Plan (October 2026)</td>
    </tr>
    <tr>
      <td><strong>Instructor:</strong></td>
      <td><strong>Ibragim Atadjanov</strong></td>
      <td><strong>Project Lead:</strong></td>
      <td><strong>Voris Ernazarov (Student ID: 230646)</strong></td>
    </tr>
  </table>

  <table class="meta-table">
    <thead>
      <tr>
        <th style="width: 15%;">Researcher</th>
        <th style="width: 15%;">Student ID</th>
        <th style="width: 25%;">Project Role</th>
        <th style="width: 45%;">Individual Technical Ownership</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Voris Ernazarov</strong></td>
        <td><strong>230646</strong></td>
        <td>Lead CV &amp; ML Engineer (Solo Project)</td>
        <td>Full end-to-end technical execution: GEE data pipeline, Attention U-Net architecture design, Resize-Conv decoder implementation, compound loss formulation, training, and benchmarking.</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="abstract-box">
  <strong>Abstract:</strong> Optical Earth observation satellites (e.g., ESA Sentinel-2) are perpetually obstructed by atmospheric cloud cover, which obscures up to 67% of global land surfaces at any given time. While Synthetic Aperture Radar (SAR, Sentinel-1) penetrates clouds unimpeded via active C-band microwaves, translating radar backscatter into multi-spectral optical reflectance is a severely ill-posed inverse problem. Past approaches suffer from severe technical drawbacks: DSen2-CR (ISPRS 2020) produces pronounced checkerboard deconvolution artifacts and spectral blurring; SAR-Opt-cGAN (IGARSS 2018) hallucinates non-existent ground features; and multi-temporal models (IEEE TGRS 2022) fail during persistent overcast conditions due to relying on multi-month clear image stacks. This proposal presents a single-temporal Attention U-Net that explicitly resolves these limitations: (1) we mathematically eliminate checkerboard patterns by replacing transposed convolutions with a Bilinear Resize-Convolution decoder; (2) we prevent spectral distortion and phantom hallucination using a non-adversarial compound loss featuring a Spectral Angle Mapper (SAM) objective; and (3) we train with Modality Dropout (<i>p</i> = 0.40) to guarantee reliable SAR-only ground synthesis when optical data is 100% occluded. Evaluated on 32 regional scenes (3,849 patches of 256&times;256) across Uzbekistan with strict tile-based spatial isolation, this research provides an artifact-free, computationally efficient foundation for operational remote sensing.
</div>

<h2 class="sec-heading">01. Problem and Scope</h2>
<p>
  <strong>Category Alignment:</strong> This investigation belongs to <em>Category A: Image Restoration, Reconstruction, and Cross-Modal Image Synthesis</em>. The core goal in this category is learning an ill-posed mapping from a corrupted, occluded, or non-optical domain back to a high-fidelity, calibrated photographic representation.
</p>
<p>
  <strong>Real-World Limitation:</strong> Spaceborne optical imaging (400&ndash;2200 nm) depends entirely on passive reflected sunlight. According to global remote sensing climatology (King et al. [3]), approximately 67% of the planet is covered by clouds at any moment, creating extensive spatial voids that disrupt time-critical agricultural yield prediction, irrigation monitoring, and flood assessment. Existing operational pipelines rely on temporal compositing (e.g., Fmask), which fails during prolonged seasonal overcast conditions spanning several consecutive weeks.
</p>
<p>
  <strong>Specific Limitations Investigated:</strong> Deep learning methods that fuse optical data with cloud-penetrating Synthetic Aperture Radar (SAR) face three critical bottlenecks: (1) <em>Checkerboard Artifacts:</em> standard transposed convolutions (<code>ConvTranspose2d</code>) produce high-frequency grid-like patterns over agricultural field boundaries due to uneven kernel overlap (Odena et al. [6]); (2) <em>Spectral Distortion &amp; Blurring:</em> generic L1 losses penalize pixel amplitude rather than inter-band ratios, distorting vegetation indices such as NDVI; and (3) <em>Temporal Dependency:</em> recurrent multi-temporal baselines require months of historical clear scenes, failing under persistent overcast skies.
</p>
<p>
  <strong>Task Inputs and Outputs:</strong>
  <ul>
    <li><strong>Input Tensor <i>X</i> &isin; &#8477;<sup>15 &times; <i>H</i> &times; <i>W</i></sup>:</strong> 2 Sentinel-1 SAR channels (VV, VH backscatter in dB, scaled [&minus;35, 5] &rarr; [0, 1]) concatenated with 13 Sentinel-2 Level-2A multi-spectral optical bands (B1&ndash;B12, normalized by 10,000 &rarr; [0, 1]).</li>
    <li><strong>Output Tensor <i>&Ycirc;</i> &isin; &#8477;<sup>13 &times; <i>H</i> &times; <i>W</i></sup>:</strong> 13 calibrated optical surface reflectance channels representing cloud-free ground conditions at native spatial resolution.</li>
  </ul>
</p>
<p>
  <strong>Scope Boundaries:</strong> The initial scope focuses on single-temporal multi-modal pairs (Sentinel-1 and Sentinel-2 acquired within a tight temporal baseline &le; 48 hours) across the diverse biomes of Uzbekistan (irrigated agriculture, semi-arid steppes, and foothills). Multi-year video forecasting and atmospheric optical radiative physics modeling are designated as out-of-scope.
</p>

<h2 class="sec-heading">02. Research Questions and Testable Hypotheses</h2>
<p>
  <strong>Primary Research Question (RQ1):</strong> Can replacing transposed convolutions with a Bilinear Resize-Convolution decoder inside an Attention U-Net eliminate checkerboard artifacts while improving multi-scale structural fidelity (MS-SSIM) and radiometric precision (PSNR)?
</p>
<p>
  <strong>Secondary Questions (RQ2 &amp; RQ3):</strong> (RQ2) What is the quantifiable accuracy gain of Sentinel-1 C-band SAR fusion over optical-only inpainting under heavy (&gt;50%) and complete (&gt;75%) cloud obscuration? (RQ3) Does adding a Spectral Angle Mapper (SAM) objective reduce multi-spectral color distortion across red-edge and infrared bands?
</p>
<p>
  <strong>Falsifiable Hypotheses:</strong>
  <ul>
    <li><strong>H1 (Checkerboard Elimination):</strong> The Bilinear Resize-Convolution Attention U-Net will achieve a statistically significant higher MS-SSIM (&gt; 0.85) and lower gradient error on held-out test scenes compared to an identical backbone using <code>ConvTranspose2d</code> upsampling.</li>
    <li><strong>H2 (SAR Value in Dense Cloud):</strong> Under extreme cloud cover (&gt;75%), multi-modal SAR+optical fusion will outperform optical-only inpainting by at least +3.0 dB in PSNR, demonstrating that radar backscatter conveys indispensable terrain structure.</li>
    <li><strong>H3 (Spectral Angle Preservation):</strong> Incorporating the SAM loss alongside Charbonnier loss will decrease average spectral angle error by &ge; 15% across all 13 multi-spectral bands compared to pure L1 supervision.</li>
  </ul>
</p>

<h2 class="sec-heading">03. Related Work: Critical Analysis of Prior Gaps and Our Concrete Fixes</h2>
<p>
  To address the research gaps rigorously, we analyze four closely related landmark studies in remote sensing cloud removal, identifying their exact technical failures and how our approach directly fixes them:
</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width: 17%;">Prior Work &amp; Venue</th>
      <th style="width: 16%;">Their Approach</th>
      <th style="width: 32%;">Observed Technical Flaw / Failure</th>
      <th style="width: 35%;">How We Fix It in Our Architecture &amp; Training</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>DSen2-CR</strong><br>Meraner et al. [7]<br><em>ISPRS 2020</em></td>
      <td>Deep Residual CNN (ResNet) fusing S1 SAR and S2 optical imagery.</td>
      <td><strong>1. Checkerboard Artifacts:</strong> Relies on transposed convolution (deconvolution), causing uneven stride overlap and severe high-frequency grid artifacts.<br><strong>2. Spectral Blurring:</strong> Pure L1 loss minimizes median error, washing out crop spectral signatures.</td>
      <td><strong>1. Bilinear Resize-Conv Decoder:</strong> We replace deconvolution with <code>nn.Upsample(bilinear) + nn.Conv2d(3x3)</code>, mathematically guaranteeing smooth, artifact-free upsampling.<br><strong>2. Multi-Objective Loss:</strong> We add a Spectral Angle Mapper (SAM) loss and gradient penalty to preserve inter-band reflectance ratios and edge sharpness.</td>
    </tr>
    <tr>
      <td><strong>SAR-Opt-cGAN</strong><br>Grohnfeldt et al. [10]<br><em>IEEE IGARSS 2018</em></td>
      <td>Conditional GAN (cGAN / Pix2Pix) translating SAR+optical to clear scenes.</td>
      <td><strong>Hallucination &amp; Instability:</strong> Adversarial discriminators push the generator to hallucinate plausible-looking artificial textures (fake roads, phantom field borders) that do not exist in reality; training diverges on 13 bands.</td>
      <td><strong>Deterministic Attention U-Net:</strong> We discard adversarial training entirely. By pairing an Attention U-Net with physically grounded MS-SSIM and Charbonnier supervision, we eliminate phantom feature hallucination while ensuring stable convergence.</td>
    </tr>
    <tr>
      <td><strong>SEN12MS-CR-TS</strong><br>Ebel et al. [8]<br><em>IEEE TGRS 2022</em></td>
      <td>Recurrent Multi-Temporal CNN (ConvLSTM) using multi-month image sequences.</td>
      <td><strong>Over-Reliance on Historical Clear Stacks:</strong> When a region experiences persistent overcast skies over weeks (monsoon or spring irrigation), no clear reference exists, causing temporal interpolation to collapse completely.</td>
      <td><strong>Single-Temporal Ingestion + Modality Dropout:</strong> Our model requires only <em>one</em> co-registered S1/S2 pair (&le; 48h). We apply 40% Modality Dropout during training, teaching the model to reconstruct ground truth directly from radar backscatter.</td>
    </tr>
    <tr>
      <td><strong>GLF-CR</strong><br>Xu et al. [9]<br><em>ISPRS 2022</em></td>
      <td>Global-Local Fusion combining CNNs and Vision Transformers (ViT).</td>
      <td><strong>Extreme Compute Latency:</strong> Self-attention exhibits quadratic complexity &Omicron;(<i>N</i><sup>2</sup>) with &gt;150M parameters, leading to multi-second latency and GPU OOM errors on large satellite tiles.</td>
      <td><strong>Parameter-Efficient Attention U-Net:</strong> We employ a compact ~31.2M parameter backbone with lightweight additive 1&times;1 attention gates, achieving ~45ms inference latency per patch on standard GPUs for real-time web deployment.</td>
    </tr>
  </tbody>
</table>

<h2 class="sec-heading">04. Idea and Technical Approach</h2>
<div class="pipeline-box">
[Input: 15-Ch Tensor] ──► [Encoder (E1-E4)] ──► [Bottleneck: 1024-Ch] ──► [Bilinear Upsample (2x)]
         │                        │                                                  │
         │                        └──────► [Spatial Attention Gate] ◄────────────────┘
         │                                         │
         ▼                                         ▼
[Loss: Charbonnier + MS-SSIM + SAM + Grad] ◄── [Decoder (D1-D4)] ◄── Concatenate
</div>

<p>
  <strong>4.1 Spatial Attention Mechanism:</strong>
  Let feature maps from encoder level <i>l</i> be <i>x</i><sub><i>l</i></sub> and gating signals from coarser decoder level be <i>g</i><sub><i>l</i></sub>. The attention coefficient map &alpha;<sub><i>l</i></sub> &isin; [0, 1] is formulated as:
</p>
<div class="formula-box">
  &alpha;<sub><i>l</i></sub> = &sigma;( &psi;<sup><i>T</i></sup> &middot; ReLU(<i>W</i><sub><i>g</i></sub><i>g</i><sub><i>l</i></sub> + <i>W</i><sub><i>x</i></sub><i>x</i><sub><i>l</i></sub> + <i>b</i><sub><i>g</i></sub>) ), &emsp; <i>x̂</i><sub><i>l</i></sub> = <i>x</i><sub><i>l</i></sub> &odot; &alpha;<sub><i>l</i></sub>
</div>
<p>
  where <i>W</i><sub><i>g</i></sub>, <i>W</i><sub><i>x</i></sub>, &psi; denote 1&times;1 convolutions and &sigma; is the sigmoid function. When cloud masks indicate dense occlusion, &alpha;<sub><i>l</i></sub> attenuates corrupted optical features, prompting the decoder to reconstruct land cover from deep bottleneck features guided by SAR channels.
</p>
<p>
  <strong>4.2 Bilinear Resize-Convolution Decoder:</strong>
  Instead of parameterized sub-pixel deconvolution, each upsampling stage executes bilinear interpolation followed by a standard 3&times;3 convolution:
  <i>d</i><sub><i>l</i></sub> = Conv<sub>3&times;3</sub>(BilinearUpsample(<i>d</i><sub><i>l</i>+1</sub>, scale=2)). This drop-in replacement ensures completely smooth spatial gradients with zero periodicity artifacts.
</p>
<p>
  <strong>4.3 Compound Multi-Objective Loss:</strong>
  Training is governed by a convex combination of four specialized objectives:
</p>
<div class="formula-box">
  <i>L</i><sub>total</sub> = 0.60 &middot; <i>L</i><sub>Charbonnier</sub> + 0.40 &middot; (1 &minus; MS-SSIM) + 0.05 &middot; <i>L</i><sub>gradient</sub> + 0.10 &middot; <i>L</i><sub>SAM</sub> + 0.05 &middot; <i>L</i><sub>perceptual</sub>
</div>
<p>
  Here, <i>L</i><sub>Charbonnier</sub> = (1/<i>N</i>)&sum; (1 + 3.0 &middot; <i>M</i><sub>cloud</sub>)&radic;((<i>&Ycirc;</i> &minus; <i>Y</i>)<sup>2</sup> + &epsilon;<sup>2</sup>) heavily weights errors in clouded zones; <i>L</i><sub>SAM</sub> = (1/<i>N</i>)&sum; (1 &minus; (<i>&Ycirc;</i> &middot; <i>Y</i>)/(&parallel;<i>&Ycirc;</i>&parallel;<sub>2</sub> &parallel;<i>Y</i>&parallel;<sub>2</sub> + &epsilon;)) strictly preserves inter-band spectral angles; and <i>L</i><sub>gradient</sub> = &parallel;&nabla;<i>&Ycirc;</i> &minus; &nabla;<i>Y</i>&parallel;<sub>1</sub> preserves field edge sharpness. Modality dropout (<i>p</i> = 0.40) is applied during training to guarantee SAR-only synthesis robustness.
</p>

<h2 class="sec-heading">05. System Pipeline and Software Architecture</h2>
<p>
  The proposed research is embodied in an end-to-end operational software pipeline:
  <ul>
    <li><strong>Data Tier (GEE Pipeline):</strong> Custom Python extraction scripts ingest paired Sentinel-1 GRD (VV/VH in dB) and Sentinel-2 L2A BOA reflectances from Google Earth Engine. Patches of 256&times;256 are extracted with 95% minimum valid pixel ratio and serialized to atomic memory-mapped <code>.npy</code> files.</li>
    <li><strong>Inference Tier (FastAPI Microservice):</strong> Containerized PyTorch serving two REST endpoints: (1) <code>POST /api/search</code> &amp; <code>/api/analyze</code> for coordinate-driven GEE retrieval and inference; (2) <code>POST /api/analyze-upload</code> for direct drag-and-drop ingestion of local GeoTIFF/.npy files with sub-50ms execution latency.</li>
    <li><strong>Presentation Tier (React Geospatial UI):</strong> Interactive Leaflet map supporting coordinate selection, bounding-box queries, and a side-by-side split wipe slider allowing domain analysts to visually inspect cloud removal quality against raw optical and SAR layers.</li>
  </ul>
</p>

<h2 class="sec-heading">06. Resources, Datasets, and Access Status</h2>
<p>
  <strong>Dataset Curation:</strong> We curated 32 regional satellite scenes across Uzbekistan covering over 180,000 km<sup>2</sup>, generating <strong>3,849 paired 256&times;256 image patches</strong>. To prevent spatial data leakage, scenes are divided into a strict tile-based split: 26 scenes (3,391 patches) for training and 6 independent geographic scenes (458 patches) for test evaluation.
</p>
<p>
  <strong>Resource Inventory and Access Verification:</strong>
  <ul>
    <li><strong>Satellite Imagery:</strong> <em>Verified.</em> Copernicus Sentinel-1 and Sentinel-2 datasets authenticated through active Google Earth Engine Service Account.</li>
    <li><strong>Codebase &amp; Repository:</strong> <em>Verified.</em> Custom Git repository containing data loaders (<code>dataset.py</code>), model definitions (<code>model.py</code>), loss functions (<code>loss.py</code>), and evaluation scripts (<code>evaluate.py</code>).</li>
    <li><strong>Hardware Resources:</strong> <em>Verified.</em> Local Apple Silicon (MPS) workstation and cloud NVIDIA GPU instances with 32GB VRAM supporting batch size 32.</li>
  </ul>
</p>

<h2 class="sec-heading">07. Experimental Programme and Evaluation Protocol</h2>
<p>
  <strong>Baseline Comparisons:</strong> (1) Single-modality Optical U-Net (inpainting baseline without SAR); (2) DSen2-CR reimplementation using transposed convolutions; (3) Pix2Pix cGAN; and (4) Proposed Resize-Conv Attention U-Net.
</p>
<p>
  <strong>Ablation Experiments:</strong> (A1) Resize-Conv vs. <code>ConvTranspose2d</code>; (A2) Attention Gates vs. vanilla concatenation; (A3) Compound loss vs. standard L1 loss; (A4) Modality dropout <i>p</i> = 0.40 vs. <i>p</i> = 0.0.
</p>
<p>
  <strong>Stress Testing by Cloud Opacity Bins:</strong> All metrics will be evaluated across four distinct test subsets: (a) Light Cloud (0&ndash;25%), (b) Medium Cloud (25&ndash;50%), (c) Heavy Cloud (50&ndash;75%), and (d) Dense Cloud (75&ndash;100%).
</p>
<p>
  <strong>Evaluation Metrics:</strong> Peak Signal-to-Noise Ratio (PSNR, dB), Multi-Scale Structural Similarity (MS-SSIM), Spectral Angle Mapper (SAM, rad), Mean Absolute Error (MAE), and GPU inference latency (ms).
</p>

<h2 class="sec-heading">08. Principal Risks, Feasibility, and Fallback Strategies</h2>
<table class="data-table">
  <thead>
    <tr>
      <th style="width: 25%;">Identified Risk</th>
      <th style="width: 15%;">Severity</th>
      <th style="width: 60%;">Contingency &amp; Fallback Strategy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>SAR Speckle &amp; Layover Noise</strong></td>
      <td>Medium</td>
      <td>Apply 2D Lee adaptive spatial filtering during preprocessing; clamp backscatter values strictly to [&minus;35, 5] dB; allow attention gates to downweight noisy radar pixels.</td>
    </tr>
    <tr>
      <td><strong>Temporal Baseline Shift (&gt;48h)</strong></td>
      <td>High</td>
      <td>Enforce strict GEE catalog query constraints (&Delta;<i>t</i> &le; 48 hours). If rapid rain alters soil reflectance, fallback to spectral angle loss to anchor optical color distributions.</td>
    </tr>
    <tr>
      <td><strong>Dense Cloud Modality Collapse</strong></td>
      <td>Medium</td>
      <td>Modality dropout (<i>p</i> = 0.40) explicitly prevents reliance on optical channels, training bottleneck representations to synthesize plausible surface geometries from SAR alone.</td>
    </tr>
    <tr>
      <td><strong>Tile-Level Memory Overhead</strong></td>
      <td>Low</td>
      <td>Implement sliding window inference (256&times;256 with 32px overlap and Gaussian blending) to reconstruct full 10,000&times;10,000 tiles on commodity GPUs.</td>
    </tr>
  </tbody>
</table>

<h2 class="sec-heading">09. Feasibility, Technical Ownership, and Governance</h2>
<p>
  <strong>14-Week Milestone Schedule (Individual Technical Execution by Voris Ernazarov):</strong>
  <ul>
    <li><em>Weeks 1&ndash;4:</em> Problem formalization, GEE ingestion pipeline development, curation of 32 regional scenes of Uzbekistan, and radiometric normalization routines.</li>
    <li><em>Weeks 5&ndash;8 (Midterm):</em> 15-channel Attention U-Net construction, Bilinear Resize-Conv decoder implementation, baseline training, FastAPI microservice &amp; React UI prototype.</li>
    <li><em>Weeks 9&ndash;12:</em> Comprehensive ablation experiments (Resize-Conv vs. Deconv, Attention Gates vs. direct skip, SAM loss impact across 4 cloud opacity bins).</li>
    <li><em>Weeks 13&ndash;14:</em> End-to-end user evaluation, metric export, final research paper compilation, and live defense.</li>
  </ul>
</p>
<p>
  <strong>Ethical Compliance &amp; Data Privacy:</strong> All satellite imagery is openly distributed by ESA Copernicus under open-access research terms. No confidential, private, or human identifiable information is involved.
</p>
<p>
  <strong>Assistance Disclosure:</strong> Generative AI was utilized exclusively for formatting, LaTeX code typesetting, and documentation consistency checks. All software architectures, empirical formulations, dataset curation, and scientific hypotheses were designed and verified directly by the student author.
</p>

<div class="page-break"></div>

<h2 class="sec-heading">References</h2>
<ol class="ref-list">
  <li>S. Rogers and M. Girolami, <em>A First Course in Machine Learning</em>, 2nd ed. Boca Raton, FL, USA: CRC Press, 2020.</li>
  <li>I. Goodfellow, Y. Bengio, and A. Courville, <em>Deep Learning</em>. Cambridge, MA, USA: MIT Press, 2016.</li>
  <li>M. D. King, S. Platnick, W. P. Menzel, S. A. Ackerman, and P. A. Hubanks, "Spatial and temporal distribution of clouds observed by MODIS onboard the Terra and Aqua satellites," <em>IEEE Transactions on Geoscience and Remote Sensing</em>, vol. 51, no. 7, pp. 3826–3852, Jul. 2013.</li>
  <li>O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in <em>Medical Image Computing and Computer-Assisted Intervention (MICCAI)</em>, Munich, Germany: Springer, 2015, pp. 234–241.</li>
  <li>O. Oktay, J. Schlemper, L. L. Folgoc, et al., "Attention U-Net: Learning where to look for the pancreas," <em>arXiv preprint arXiv:1804.03999</em>, 2018.</li>
  <li>A. Odena, V. Dumoulin, and C. Olah, "Deconvolution and checkerboard artifacts," <em>Distill</em>, vol. 1, no. 10, p. e3, Oct. 2016.</li>
  <li>C. Meraner, P. Ebel, X. X. Zhu, and M. Schmitt, "Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion," <em>ISPRS Journal of Photogrammetry and Remote Sensing</em>, vol. 166, pp. 333–346, Aug. 2020.</li>
  <li>P. Ebel, Y. Xu, M. Schmitt, and X. X. Zhu, "SEN12MS-CR-TS: A remote sensing data set for multi-modal cloud removal," <em>IEEE Transactions on Geoscience and Remote Sensing</em>, vol. 60, pp. 1–14, 2022.</li>
  <li>F. Xu, Y. Shi, P. Ebel, L. Gao, and X. X. Zhu, "GLF-CR: SAR-enhanced cloud removal with global-local fusion network," <em>ISPRS Journal of Photogrammetry and Remote Sensing</em>, vol. 192, pp. 268–278, Oct. 2022.</li>
  <li>C. Grohnfeldt, M. Schmitt, and X. X. Zhu, "A conditional generative adversarial network to fuse SAR and multispectral optical data for cloud removal from Sentinel-2 images," in <em>IEEE International Geoscience and Remote Sensing Symposium (IGARSS)</em>, Valencia, Spain, 2018, pp. 1726–1729.</li>
  <li>P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-image translation with conditional adversarial networks," in <em>IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</em>, Honolulu, HI, USA, 2017, pp. 1125–1134.</li>
  <li>Z. Wang, E. P. Simoncelli, and A. C. Bovik, "Multiscale structural similarity for image quality assessment," in <em>IEEE Asilomar Conference on Signals, Systems and Computers</em>, Pacific Grove, CA, USA, 2003, pp. 1398–1402.</li>
  <li>F. A. Kruse et al., "The spectral image processing system (SIPS)—interactive visualization and analysis of imaging spectrometer data," <em>Remote Sensing of Environment</em>, vol. 44, no. 2-3, pp. 145–163, 1993.</li>
  <li>I. Sommerville, <em>Software Engineering</em>, 10th ed. Boston, MA, USA: Pearson, 2016.</li>
</ol>

<div style="margin-top: 25px; padding: 8px 12px; background-color: #f1f5f9; border-left: 3px solid #0f2d59; font-size: 8.5pt;">
  <strong>Mandatory Verification Statement:</strong> All cited academic papers, datasets, and benchmark baselines are archived, verified, and accessible for course evaluation (Instructor: <code>Ibragim Atadjanov</code>).
</div>

</body>
</html>
"""

output_dir = os.path.dirname(os.path.abspath(__file__))
html_path = os.path.join(output_dir, "CV_MIDTERM_RESEARCH_PROPOSAL.html")

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Wrote HTML to {html_path}")
