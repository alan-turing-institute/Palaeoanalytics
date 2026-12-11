[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Documentation](https://img.shields.io/badge/docs-mkdocs-blue)](https://alan-turing-institute.github.io/Palaeoanalytics/)


<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/splash-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/images/splash-light.svg">
    <img src="docs/assets/images/splash-dark.svg" alt="The PyLithics welcome screen, shown when you type 'pylithics' with no arguments" width="800">
  </picture>
</p>

<p align="center"><a href="https://github.com/alan-turing-institute/Palaeoanalytics/releases/latest"><img src="https://img.shields.io/github/v/release/alan-turing-institute/Palaeoanalytics?label=latest%20release&color=0f6e7a" alt="Latest release"></a></p>

PyLithics changes drawings of stone tools into measurements. Give it a PDF of
plates or a folder of scans. It cuts out each artefact and measures each surface,
scar and flaking arrow, in millimetres.

# From plates to data

![A plate of five drawings, the crops that pylithics-pages cuts from it, and the labelled result of the pylithics analysis for figure 4](docs/assets/images/readme/plates_to_data.png)

1. **A plate.** Five drawings, each with its number, and a 5 cm scale bar. A PDF works too.
2. **`pylithics-pages`** finds each drawing and the scale bar. It reads each number to
   name the image: `figure_1.png` to `figure_5.png`. It hides the page text and writes
   `meta_data.csv`.
3. **`pylithics`** finds the surfaces and the scars, reads the flaking arrows, and measures
   each item in millimetres. The results go to one CSV file, with one labelled image for
   each artefact.

# Example results

Each pair shows a drawing and the labelled image that `pylithics` makes from it:
the surfaces, the scars, the flaking arrows with their angles, and cortex in red.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/images/readme/sample_awbari.png" alt="awbari: the drawing and the labelled result"><br><sub>awbari</sub></td>
    <td width="50%"><img src="docs/assets/images/readme/sample_KL3_5313_1.png" alt="KL3_5313_1: the drawing and the labelled result"><br><sub>KL3_5313_1</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/images/readme/sample_qesem_cave.png" alt="qesem_cave: the drawing and the labelled result"><br><sub>qesem_cave</sub></td>
    <td width="50%"><img src="docs/assets/images/readme/sample_replica_1.png" alt="replica_1: the drawing and the labelled result, with the stippled cortex marked"><br><sub>replica_1, with cortex</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/images/readme/sample_rub_al_khali.png" alt="rub_al_khali: the drawing and the labelled result"><br><sub>rub_al_khali</sub></td>
    <td width="50%"></td>
  </tr>
</table>

These five drawings are in `pylithics/data/images/`. Run `pylithics --data_dir pylithics/data`
to analyse them.

# How it works

```mermaid
flowchart LR
    A["PDF or scans<br/>of plates"] --> B["pylithics-pages"]
    B --> C["images/ and scales/<br/>meta_data.csv"]
    C --> D["pylithics"]
    D --> E["processed_metrics.csv<br/>labelled images<br/>review.csv"]
    E --> F["Dashboard<br/>(--explore)"]
    G["Your own scans<br/>and meta_data.csv"] --> D
```

If you already have one image for each artefact, start at `pylithics`.

# Features

| Feature | What it gives you |
|---|---|
| **Plates and PDFs** | Cuts each artefact and each scale bar from a page. Reads the figure numbers to name the crops. |
| **Clean crops** | Hides captions, page headings and other labels in each crop, so that they are not measured. |
| **Scale calibration** | Measures the scale bar, without its caption. All sizes are in millimetres. |
| **Surfaces** | Finds the dorsal, ventral, platform and lateral views. The face with more scars is the dorsal face. |
| **Scars** | The outline, area, shape and complexity of each scar. |
| **Flaking arrows** | The direction of each removal, in compass degrees. |
| **Cortex** | From stippling, or from a letter C that the illustrator drew. |
| **Symmetry and shape** | Symmetry scores, aspect ratio and lateral convexity. |
| **Voronoi and convex hull** | The spatial layout of the scars, as one image or as two. |
| **Dashboard and review** | Charts of the assemblage, a list of the items to examine, and export to HTML, PDF or CSV. |

# Dashboard

Add `--explore` to a run, or give it a results folder, to open the dashboard in your browser.

<p align="center">
  <img src="docs/assets/images/readme/dash_overview.png" alt="The dashboard Overview page: counts for the run and a status for each check" width="49%">
  <img src="docs/assets/images/readme/dash_review.png" alt="The dashboard Review page: what each check means, what to do, and the items with their reasons" width="49%">
</p>

The **Overview** gives the counts for the run and a status for each check. The **Review**
page tells you what to examine, why, and what to do.

# Quick start

```bash
# Clone, install, run
git clone https://github.com/alan-turing-institute/Palaeoanalytics.git
cd Palaeoanalytics
pip install .
pylithics
```

```bash
# From a PDF of plates
# 1. Put the PDF in my_project/pages/
pylithics-pages --data_dir my_project
# 2. Type the length of each scale bar, in mm, in my_project/meta_data.csv
# 3. Analyse, then open the dashboard
pylithics --data_dir my_project --explore
```

```bash
# Upgrade from version 1.0
# PyLithics 2.0 requires Python 3.10 or later, and its packages differ
# from version 1. Make a new virtual environment, then install.
cd Palaeoanalytics
git pull
python3 -m venv palaeo
source palaeo/bin/activate
pip install .
```


# [Click Here to View Full Documentation and Searchable User Guide](https://alan-turing-institute.github.io/Palaeoanalytics/)


# Software License <a name="license"></a>

This software is licensed under the terms of the [GNU General Public License v3.0 (GNU GPLv3)](https://choosealicense.com/licenses/gpl-3.0/).
