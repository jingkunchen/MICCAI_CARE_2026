# ![Team Monster · MICCAI CARE 2026](docs/assets/team-monster-care-2026.jpg)

<p align="center">
  <strong>Best Performance Award</strong> · Left atrial multi-structure segmentation (CT)<br>
  <strong>Best Paper Runner-up Award</strong> · AGSW-LAMS
</p>

<p align="center">
  <a href="#papers-and-code">Papers &amp; code</a> &nbsp;·&nbsp;
  <a href="#official-test-leaderboard">Results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="https://www.zmic.org.cn/care_2026/award/">Official awards</a> &nbsp;·&nbsp;
  <a href="https://www.zmic.org.cn/care_2026/">Challenge site</a>
</p>

## Papers and code

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Left Atrium</h3>
      <p>CT multi-structure segmentation<br>
        <a href="https://papers.miccai.org/miccai-2026-sat/CARE_022.html"><strong>AGSW-LAMS</strong></a> · <a href="docs/CITATIONS.md#agsw-lams">BibTeX</a>
      </p>
      <p><a href="tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/">Single-Gaussian baseline</a> · <a href="tracks/left_atrium/la_multistructure_segmentation_ct/weights/">Weights</a> · <a href="tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/reports/training/">Logs</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Liver</h3>
      <p>Contrast-enhanced liver segmentation<br>
        <a href="https://papers.miccai.org/miccai-2026-sat/CARE_030.html"><strong>CIRSeg</strong></a> · <a href="docs/CITATIONS.md#cirseg">BibTeX</a>
      </p>
      <p><a href="tracks/liver/liseg/">LiSeg code</a> · <a href="https://arxiv.org/abs/2610.09784">arXiv</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Whole Heart</h3>
      <p>CT and MRI whole-heart segmentation<br>
        <a href="https://papers.miccai.org/miccai-2026-sat/CARE_029.html"><strong>MRI whole-heart paper</strong></a> · <a href="docs/CITATIONS.md#whole-heart-mri">BibTeX</a>
      </p>
      <p><a href="tracks/whole_heart/whole_heart_segmentation/">CT and MRI code</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Myocardium</h3>
      <p>Myocardial scar and edema segmentation<br>
        <a href="https://papers.miccai.org/miccai-2026-sat/CARE_047.html"><strong>MyoPS paper</strong></a> · <a href="docs/CITATIONS.md#myops">BibTeX</a>
      </p>
      <p>Official validation results in the paper</p>
    </td>
  </tr>
</table>

## Official test leaderboard

| Track | Task | Position |
| --- | --- | ---: |
| [CARE-Left Atrium](https://zmic.org.cn/care_2026/track_leftatrium/#leaderboards) | CT multi-structure<br>MRI cavity<br>MRI scar | **1 / 6**<br>4 / 4<br>6 / 9 |
| [CARE-Liver](https://www.zmic.org.cn/care_2026/track_liver/#leaderboards) | Contrast-enhanced LiSeg | **2 / 14** |
| [CARE-Whole Heart](https://zmic.org.cn/care_2026/track_wholeheart/#leaderboards) | MRI segmentation<br>CT segmentation | **3 / 14**<br>5 / 14 |

Positions follow the published leaderboard order. Totals count the entries shown for each task.

<details>
<summary>Test metrics</summary>

| Task | Reported metrics |
| --- | --- |
| Left atrial multi-structure segmentation · CT | Dice 0.9549 · HD 9.2957 mm |
| Left atrial cavity segmentation · MRI | Dice 0.8299 · HD 20.3099 mm |
| Left atrial scar quantification · MRI | ACC 0.6562 · G-DSC 0.3710 · SEN 0.3124 |
| Contrast-enhanced LiSeg | In-domain: Dice 0.9713, HD 20.1800 mm · Out-of-domain: Dice 0.9797, HD 11.3600 mm |
| Whole-heart segmentation · MRI | Whole-heart Dice 0.9005 · HD 21.0346 mm |
| Whole-heart segmentation · CT | Whole-heart Dice 0.9394 · HD 12.0265 mm |

</details>

## Citation

Cite the paper for the method you use. [Copy BibTeX for the four papers](docs/CITATIONS.md).
For the repository itself, use GitHub’s **Cite this repository** panel or the [citation metadata](CITATION.cff).

## Repository guide

[Track directories](tracks/) · [Competition notes](docs/CARE_2026.md) · [Layout, data access, and contributor checks](docs/REPOSITORY_GUIDE.md)
