---
title: 'PyLithics 2: A Python package for stone tool analysis'
tags:
  - Python
  - Human evolution
  - Archaeology
  - Lithic analysis
  - Prehistoric technology
  - Computer vision
  - Image analysis
authors:
  - name: Jason J. Gellis
    orcid: 0000-0002-9929-789X
    affiliation: "1, 2, 3"
  - name: Camila Rangel Smith
    orcid: 0000-0002-0227-836X
    affiliation: 1
  - name: Robert A. Foley
    orcid: 0000-0003-0479-3039
    affiliation: "1, 2, 3"
affiliations:
  - name: The Alan Turing Institute, United Kingdom
    index: 1
    ror: 010509911
  - name: University of Cambridge, United Kingdom
    index: 2
    ror: 006751296
  - name: Leverhulme Centre for Human Evolutionary Studies, United Kingdom
    index: 3
    ror: 001281056
date: 12 November 2026
bibliography: paper.bib
---

# Summary

Archaeologists have long used stone tools (lithics) to reconstruct prehistoric behaviour
[@Andrefsky:2012]. Machine learning now enables automated extraction of morphological data from
2D lithic drawings. PyLithics 2 is an open-source Python package that processes such images,
extracting quantitative measurements of artefact size, shape, and flake scar patterns, with an
interactive dashboard for visual validation.

This release introduces substantial architectural changes over the initial version
[@Gellis:2022], including integrated machine learning for detecting scale bars and arrow
indicators, a new page-segmentation workflow, multiple output formats, and an interactive
Streamlit dashboard. A hybrid detection-measurement strategy preserves result repeatability.

# Statement of need

Accurately measuring lithic artefacts is time-consuming, particularly when images must be
digitised. Features such as flake scar size and position inform manufacturing processes, yet
high-quality illustrations often leave information under-utilised [@Daura:2016].

Published archaeological literature contains millions of lithic illustrations that could be
transformed into quantitative datasets, but current tools cannot process them end-to-end.
Existing software requires manual digitisation, works only with 3D scans, or provides limited
automated extraction incompatible with established analytical frameworks.

PyLithics bridges this gap by accepting standard archaeological illustrations and extracting
contour-based measurements, arrow indicators of flaking direction, scale bar calibration,
symmetry metrics, scar complexity, and surface tessellation. The software is designed for
researchers who cannot 3D-scan every artefact.

# State of the field

Stone tool analysis has long relied on manual drawing of morphological data. The transition to
fully automated processing has been uneven across archaeological datasets.

## Established toolkits for 2D outlines

Momocs (R package) performs morphometric analysis of 2D and 3D outlines, including cortex
detection, edge curvature, symmetry, and convexity measures [@Momocs:2019]. While powerful, it
requires individual illustration files and does not support batch plate processing or flake
scar analysis.

ImageJ/Fiji provides general-purpose image analysis with plugins for edge detection, particle
analysis, and skeletonization [@Schindelin:2012]. Users must manually configure each step and
extract measurements individually, making it impractical for processing hundreds of images or
deriving scar networks.

## Three-dimensional analysis

Artifact3-D and AGMT3-D process 3D point clouds or digital photographs to calculate surface
morphometry and volume metrics [@Daura:2016]. These tools represent a significant advance but
assume access to 3D scans—a costly requirement excluding most published archaeology.

## Machine learning approaches

Recent machine learning work addresses automated feature detection. While promising, most
approaches target specific features in isolation rather than implementing full end-to-end
pipelines, require extensive manual labelling, and produce outputs that integrate poorly with
established 2D morphometric frameworks. PyLithics 2 combines state-of-the-art ML detection for
scale bars and arrows with robust geometric measurement, producing outputs compatible with
archaeological practice.

## The gap

The research community needs a unified, fault-tolerant tool that processes entire scanned
plates, detects both scale calibration markers and flake scar indicators, computes measurements
at input resolution, and offers visual validation without programming expertise. PyLithics 2
addresses these requirements through its modular, parallel-processed pipeline and interactive
dashboard.

# Software design

PyLithics 2 follows a hybrid architecture combining machine learning for detection with
geometry-based measurement, preserving result repeatability while overcoming rule-based
brittleness.

## Two-resolution strategy

Images are first analysed at a working resolution (automatically upscaled if lines are thin)
using super-resolution models, then measurements are calculated at the input resolution. This
ensures thin lines remain detectable, prevents measurement inflation, and maintains
comparability with existing 2D datasets. Images are upscaled by 2x, 3x, or 4x using bundled
ESPCN [@Shi:2016] and FSRCNN [@Dong:2016] models.

## Page segmentation

The new `pylithics-pages` command processes scanned plates by detecting individual artefacts
using OCR (optional RapidOCR) and connector rules, then grouping adjacent surface views of the
same lithic.

## Machine learning models

PyLithics 2 uses two random forest classifiers [@Breiman:2001]: scale bar detection
distinguishes calibration marks from annotation bars and plate rulers, recording the
`scale_uncertain` flag for manual review; and arrow detection finds flaking direction indicators
from width profiles along mark axes, scoring direction and confidence.

## Modular pipeline

Analysis stages execute in defined order to prevent error propagation: preprocessing,
thresholding, contour filtering, arrow detection, scar detection, surface classification,
symmetry analysis, lateral convexity, Voronoi tessellation, metric calculation, and export. If
one stage fails, subsequent stages that depend on it adjust gracefully rather than terminating
the entire run.

## Configuration and outputs

A single `config.yaml` contains ~20 commented sections covering every pipeline stage.
Command-line flags override YAML values, which override built-in defaults, enabling rapid
experimentation while preserving sensible defaults.

PyLithics 2 produces `processed_metrics.csv` as primary output (one row per surface and scar),
per-lithic JSON files (optional `--export_json`), visualisations, and a `run_summary.json`
execution log. The software processes plates in parallel and handles failures gracefully.

# Quality evidence

The codebase includes over 636 automated tests across 28 test files, covering unit tests for
core image processing functions, integration tests for the full pipeline, regression tests, and
"archaeological" tests validated against expert-coded benchmark data. Test coverage is
maintained at approximately 80--90% for production modules.

The project uses MkDocs for its documentation, organised into installation, user guide, and API
reference sections. The documentation site is built and deployed via GitHub Actions.

GitHub Actions workflows run the full test suite on each push and pull request. The test matrix
covers Python 3.10, 3.11, and 3.12 on Linux, macOS, and Windows. CI includes import and linting
checks, unit and integration tests with coverage measurement, and documentation build
verification.

# Research impact statement

PyLithics is already being used in active archaeological research and dataset development.
Publications applying PyLithics include Foley & Gellis (2023) on Middle to Late Stone Age
transition analysis [@Foley:2023] and Gellis et al. (2024) on Levallois technology in the
Southern Levant [@Gellis:2024].

The British Academy-funded project "Transitions in early stone tool technologies" uses PyLithics
to convert field documentation into quantitative datasets for large-scale comparative analysis.

The PyLithics repository includes a sample plate for testing, five published illustrations
bundled with the software for reference, and test fixtures for the test suite.

# Conclusions

PyLithics 2 represents a significant advance over the initial release, integrating machine
learning with geometric analysis to provide a comprehensive, fault-tolerant tool for 2D lithic
illustration analysis. The combination of trained classifiers for scale bar and arrow detection,
a modular multi-stage pipeline, multiple output formats, and an interactive dashboard makes it
the most flexible and user-friendly lithic analysis software currently available.

While the software is designed for archaeologists, its modular architecture and open licensing
(GPL-3.0 or later) support a growing research community engaged in computational
paleoanthropology, digital humanities, and cultural heritage documentation.

# AI usage disclosure

No generative AI tools were used in the development of this software, the writing of this
manuscript, or the preparation of supporting materials. The code, documentation, and paper were
produced through human effort.

All outputs were reviewed and revised by human authors. No AI-generated content was included in
this submission.

# Acknowledgements

We thank the archaeological community for feedback and validation, and the beta testers who
helped to improve the software. We are also grateful to the institutions that supported this
research: the Alan Turing Institute, University of Cambridge, Leverhulme Centre for Human
Evolutionary Studies, and The British Academy.

# References
