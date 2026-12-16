# ![Team Monster · MICCAI CARE 2026](docs/assets/team-monster-care-2026.jpg)

<p align="center">
  <a href="#official-test-leaderboard">Results</a> &nbsp;·&nbsp;
  <a href="#papers-and-code">Papers &amp; code</a> &nbsp;·&nbsp;
  <a href="#repository-guide">Quick start</a> &nbsp;·&nbsp;
  <a href="#citations">Citations</a> &nbsp;·&nbsp;
  <a href="https://www.zmic.org.cn/care_2026/">Challenge site</a>
</p>

Team Monster’s research for MICCAI CARE 2026 covers left atrial, liver, myocardial, and whole-heart segmentation. This repository brings together the peer-reviewed papers, official test results, and released implementations.

## Challenge honors

- **Best Performance Award** for CT left atrial multi-structure segmentation.
- **Best Paper Runner-up Award** for **AGSW-LAMS**.

[Official awards and team credits](https://www.zmic.org.cn/care_2026/award/)

## Official test leaderboard

| Track | Task | Position | Test metrics |
| --- | --- | ---: | --- |
| [CARE-Left Atrium](https://zmic.org.cn/care_2026/track_leftatrium/#leaderboards) | CT multi-structure segmentation | **1 / 6** | Dice 0.9549 · HD 9.2957 mm |
| CARE-Left Atrium | MRI cavity segmentation | 4 / 4 | Dice 0.8299 · HD 20.3099 mm |
| CARE-Left Atrium | MRI scar quantification | 6 / 9 | ACC 0.6562 · G-DSC 0.3710 · Sensitivity 0.3124 |
| [CARE-Liver](https://www.zmic.org.cn/care_2026/track_liver/#leaderboards) | Contrast-enhanced LiSeg | **2 / 14** | **In-domain** Dice 0.9713, HD 20.1800 mm<br>**Out-of-domain** Dice 0.9797, HD 11.3600 mm |
| [CARE-Whole Heart](https://zmic.org.cn/care_2026/track_wholeheart/#leaderboards) | MRI whole-heart segmentation | **3 / 14** | Dice 0.9005 · HD 21.0346 mm |
| CARE-Whole Heart | CT whole-heart segmentation | 5 / 14 | Dice 0.9394 · HD 12.0265 mm |

Positions follow the organizers’ published table order. Totals count entries shown for each task.

## Papers and code

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Left Atrium</h3>
      <p><strong>AGSW-LAMS</strong> · CT multi-structure segmentation</p>
      <p>Learnable Gaussian intensity windows improve contrast across left atrial structures. The paper combines soft windowing with Mean Teacher training.</p>
      <p><a href="https://papers.miccai.org/miccai-2026-sat/CARE_022.html">Paper</a> · <a href="#agsw-lams">BibTeX</a></p>
      <p><a href="tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/">Single-Gaussian baseline</a> · <a href="tracks/left_atrium/la_multistructure_segmentation_ct/weights/">Five-fold weights</a> · <a href="tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/reports/training/">Training logs</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Liver</h3>
      <p><strong>CIRSeg</strong> · Contrast-enhanced MRI</p>
      <p>Cascaded nnU-Net v2 combines coarse localization, fine segmentation, intensity augmentation, and source-free test-time adaptation.</p>
      <p><a href="https://papers.miccai.org/miccai-2026-sat/CARE_030.html">Paper</a> · <a href="#cirseg">BibTeX</a> · <a href="https://arxiv.org/abs/2610.09784">arXiv</a></p>
      <p><a href="tracks/liver/liseg/">LiSeg inference code and Docker files</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Whole Heart</h3>
      <p><strong>ROI and donor fusion</strong> · MRI paper, CT and MRI code</p>
      <p>The MRI method uses structure-level reliability to guide ROI refinement and donor prediction fusion.</p>
      <p><a href="https://papers.miccai.org/miccai-2026-sat/CARE_029.html">Paper</a> · <a href="#whole-heart-mri">BibTeX</a></p>
      <p><a href="tracks/whole_heart/whole_heart_segmentation/">CT and MRI segmentation pipelines</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Myocardium</h3>
      <p><strong>MyoPS</strong> · Scar and edema segmentation</p>
      <p>The method combines reliability-aware supervision with soft contextual priors. The paper reports results on the official validation set.</p>
      <p><a href="https://papers.miccai.org/miccai-2026-sat/CARE_047.html">Paper</a> · <a href="#myops">BibTeX</a></p>
      <p><a href="tracks/myocardium/myops/">MyoPS code and setup</a> · <a href="tracks/myocardium/myops/docker.md">Docker notes</a></p>
    </td>
  </tr>
</table>

## Repository guide

Clone the source with Git LFS downloads deferred.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/jingkunchen/MICCAI_CARE_2026.git
cd MICCAI_CARE_2026
```

With Git LFS installed, fetch the released left atrium CT checkpoints only.

```bash
git lfs pull --include='tracks/left_atrium/la_multistructure_segmentation_ct/weights/single_gaussian_care/**'
```

Follow the [Left Atrium baseline instructions](tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/) for installation, input format, and five-fold inference. The [LiSeg directory](tracks/liver/liseg/) includes its Dockerfile. The [Whole Heart guide](tracks/whole_heart/whole_heart_segmentation/) documents the CT and MRI pipelines.

[Track directories](tracks/) · [Competition notes](docs/CARE_2026.md) · [Repository and data access guide](docs/REPOSITORY_GUIDE.md)

## Citations

Cite the paper for the method you use. For the repository itself, use GitHub’s **Cite this repository** panel or the [citation metadata](CITATION.cff).

### AGSW-LAMS

[AGSW-LAMS: Adaptive Gaussian Soft Windowing for Left Atrial Multi-Structure Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_022.html)

```bibtex
@inproceedings{Wang2026AGSWLAMS,
  author    = {Wang, Fangchen and Zhang, Xiao and Chen, Xiaoan and Luo, Shengda and Chen, Jingkun},
  title     = {{AGSW-LAMS: Adaptive Gaussian Soft Windowing for Left Atrial Multi-Structure Segmentation}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  url       = {https://papers.miccai.org/miccai-2026-sat/CARE_022.html}
}
```

### CIRSeg

[CIRSeg: Coarse-to-Fine Intensity-Robust Liver Segmentation with Source-Free Continual Test-Time Adaptation](https://papers.miccai.org/miccai-2026-sat/CARE_030.html)

```bibtex
@inproceedings{Xu2026CIRSeg,
  author    = {Xu, Ruoshi and Gao, Mingqi and Luo, Shengda and Chen, Jingkun},
  title     = {{CIRSeg: Coarse-to-Fine Intensity-Robust Liver Segmentation with Source-Free Continual Test-Time Adaptation}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  url       = {https://papers.miccai.org/miccai-2026-sat/CARE_030.html}
}
```

### Whole Heart MRI

[Structure-Reliability-Guided ROI and Donor Fusion for Multi-Center MR Whole-Heart Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_029.html)

```bibtex
@inproceedings{Du2026WholeHeartMRI,
  author    = {Du, Yanhong and Zhang, Xiao and Chen, Xiaoan and Feng, Jun and Chen, Jingkun},
  title     = {{Structure-Reliability-Guided ROI and Donor Fusion for Multi-Center MR Whole-Heart Segmentation}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  url       = {https://papers.miccai.org/miccai-2026-sat/CARE_029.html}
}
```

### MyoPS

[Decoupling Supervision and Recoupling Context: Reliability-Aware Soft-Prior Learning for Myocardial Scar and Edema Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_047.html)

```bibtex
@inproceedings{Wang2026MyoPS,
  author    = {Wang, Chenxu and Zhu, Rongxin and Chen, Xiaoan and Luo, Shengda and Chen, Jingkun},
  title     = {{Decoupling Supervision and Recoupling Context: Reliability-Aware Soft-Prior Learning for Myocardial Scar and Edema Segmentation}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  url       = {https://papers.miccai.org/miccai-2026-sat/CARE_047.html}
}
```
